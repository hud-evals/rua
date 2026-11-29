"""Direct control: an LLM moves a robot with timed keyframes served over MCP.

``DirectControl(embodiment).attach(endpoint)`` serves one motion tool per space the embodiment
supports, beside the ``robot`` capability. A call is parsed against the measured pose, checked
by the embodiment, played tick by tick on the wire, and answered with the measured pose and the
camera frames. Every tick streams to the rollout's trace, which needs ``HUD_API_KEY`` in the
env process.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool
from hud.capabilities import Capability
from hud.telemetry import flush
from hud.telemetry.context import get_mcp_trace_id
from jsonschema import ValidationError, validate
from mcp.types import TextContent

from rua.capabilities import RobotClient
from rua.environment.control.curve import Veto, through, too_fast
from rua.environment.control.frames import FrameHistory
from rua.environment.control.keyframes import Call, Refusal, parse
from rua.environment.control.recording import Recording, Tick
from rua.environment.control.reply import Content, Outcome, render
from rua.environment.control.settings import Settings
from rua.environment.control.settle import Settle, Verdict
from rua.environment.control.spaces import TOOLS
from rua.environment.control.tools import (
    DONE_DESCRIPTION,
    HINDSIGHT_DESCRIPTION,
    describe,
    done_schema,
    hindsight_schema,
    motion_schema,
)
from rua.telemetry.recorder import TraceRecorder

if TYPE_CHECKING:
    from fastmcp.tools import ToolResult
    from numpy.typing import NDArray

    from rua.environment.control.embodiment import Embodiment
    from rua.environment.control.spaces import Space, SpaceName, ToolName
    from rua.environment.endpoint import RobotEndpoint

_DONE_REFUSAL = "you already called done. No more moves are accepted."


class _SchemaTool(Tool):
    """A tool that validates arguments against its advertised ``parameters``, then calls ``fn``."""

    fn: Callable[..., Any]

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            validate(arguments, self.parameters)
        except ValidationError as exc:
            raise ToolError(exc.message) from exc
        return self.convert_result(await self.fn(**arguments))


@dataclass
class CallTiming:
    """Wall time of the last motion call, and the part spent on the wire."""

    wall_s: float = 0.0
    wire_s: float = 0.0

    @property
    def overhead_s(self) -> float:
        return self.wall_s - self.wire_s


@dataclass
class _Episode:
    """What one episode has done so far."""

    grip: float | None = None  # the last commanded grip, which an unnamed grip holds


class DirectControl:
    """Serve an embodiment's spaces as MCP motion tools on a ``robot`` capability."""

    def __init__(
        self,
        embodiment: Embodiment,
        *,
        settings: Settings | None = None,
        robot: str = "robot",
        name: str = "control",
    ) -> None:
        self.embodiment = embodiment
        self.settings = settings or Settings()
        self.robot = robot
        self.name = name
        self.timing = CallTiming()
        self._episode = _Episode()
        self.recording = Recording()  # this episode's ticks, for grading outside the sim
        self._lock = asyncio.Lock()  # a slot takes one wire connection at a time
        self._serving: asyncio.Task[None] | None = None
        self._capability: Capability | None = None
        self._recorder: TraceRecorder | None = None  # this episode's trace telemetry
        self._tick = 0
        self._history: FrameHistory | None = None  # this episode's frames, by tick
        self._recording = asyncio.Lock()  # one tick is recorded (or the recorder closed) at a time

    def attach(self, endpoint: RobotEndpoint) -> DirectControl:
        """Register with a robotics endpoint, which owns serving and episode lifecycle."""
        endpoint.add_direct_control(self)
        return self

    async def start(self, robot: Capability) -> Capability:
        """Serve the tools; return their ``mcp`` capability."""
        if self._capability is not None:
            return self._capability
        self._robot = robot
        features: dict[str, dict[str, Any]] = robot.params["contract"]["features"]
        self._rate = float(robot.params["contract"]["control_rate"])
        self._obs_space = {n: f for n, f in features.items() if f["role"] == "observation"}
        self._state_names = [n for n, f in self._obs_space.items() if f.get("type") != "rgb"]
        self._hidden = [n for n, f in features.items() if f["role"] == "privileged"]
        self._cameras = [n for n, f in self._obs_space.items() if f.get("type") == "rgb"]
        self._spaces = self.embodiment.spaces()
        self._max_ticks = max(1, math.ceil(self.settings.max_call_s * self._rate))
        self._offsets = self._frame_offsets()

        server = FastMCP(name=self.name)
        for tool in self._tools():
            server.add_tool(tool)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        # A reply carries several camera frames. Streamed as SSE, which the server does for any call
        # over 15 s, the client drops it past 1 MiB (mcp 2.3.0), so every reply is one JSON body.
        self._serving = asyncio.create_task(
            server.run_async(
                transport="http",
                host="127.0.0.1",
                port=port,
                show_banner=False,
                json_response=True,
            )
        )
        await _wait_until_listening(self._serving, port)
        self._capability = Capability.mcp(name=self.name, url=f"http://127.0.0.1:{port}/mcp")
        return self._capability

    async def stop(self) -> None:
        await self.end_episode()
        if self._serving is None:
            return
        self._serving.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._serving
        self._serving = None
        self._capability = None

    def begin_episode(self) -> None:
        """Start a new episode: no grip command, no frames, an empty recording."""
        self._episode = _Episode()
        self.recording = Recording()
        self._history = None

    def _frame_offsets(self) -> list[int]:
        """The settings' frame offsets as tick counts. Two offsets must not share a tick."""
        history = self.settings.frame_history
        if self.settings.frame_unit == "steps":
            offsets = [round(offset) for offset in history]
        else:
            offsets = [round(offset * self._rate) for offset in history]
        if len(set(offsets)) < len(offsets):
            raise ValueError(
                f"frame_history {history} in {self.settings.frame_unit} gives the ticks {offsets} "
                f"at {self._rate:g} Hz. Each offset needs its own tick."
            )
        return offsets

    async def end_episode(self) -> None:
        """Close the episode's trace telemetry. A move still playing stops recording."""
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            async with self._recording:
                await asyncio.to_thread(recorder.close)  # flushes the video tails
                await asyncio.to_thread(flush)

    def _tools(self) -> list[Tool]:
        tools: list[Tool] = []
        for tool, (space_name, _) in TOOLS.items():
            if space_name not in self._spaces:
                continue
            space = self._spaces[space_name]
            tools.append(
                _SchemaTool(
                    name=tool,
                    description=describe(tool, space, self.settings),
                    parameters=motion_schema(tool, space, self.settings),
                    fn=self._motion(tool),
                )
            )
        if self.settings.notes:
            tools.append(
                _SchemaTool(
                    name="done",
                    description=DONE_DESCRIPTION,
                    parameters=done_schema(),
                    fn=self._done,
                )
            )
        if self.settings.hindsight:
            tools.append(
                _SchemaTool(
                    name="hindsight",
                    description=HINDSIGHT_DESCRIPTION,
                    parameters=hindsight_schema(),
                    fn=self._hindsight,
                )
            )
        return tools

    def _motion(self, tool: ToolName) -> Callable[..., Any]:
        async def run(waypoints: list[dict[str, float | None]], note: str | None = None) -> Content:
            return await self._move(tool, waypoints, note)

        return run

    async def _done(self, reason: str) -> Content:
        self.recording.done_reason = reason
        return [TextContent(type="text", text="Done. No more moves are accepted.")]

    async def _hindsight(self, difficult: str, did_not_work: str) -> Content:
        self.recording.hindsight = f"difficult: {difficult}\ndid not work: {did_not_work}"
        return [TextContent(type="text", text="Noted.")]

    async def _move(
        self, tool: ToolName, waypoints: list[dict[str, float | None]], note: str | None
    ) -> Content:
        """Observe, measure, parse, check, play, observe, and render."""
        space_name, _ = TOOLS[tool]
        space = self._spaces[space_name]
        began = time.perf_counter()
        wire = 0.0
        played = 0
        verdict: Verdict | None = None
        # One short wire connection per call: the sim is frozen while the model thinks.
        async with self._lock:
            client = await RobotClient.connect(self._robot)
            try:
                mark = time.perf_counter()
                obs = await client.get_observation(privileged=True)
                wire += time.perf_counter() - mark
                await self._open_recording(obs)
                history = self._history
                if history is None:
                    history = self._history = FrameHistory(self._offsets)
                if len(history) == 0:
                    history.push(self._cameras_of(obs))
                measured = self.embodiment.measure(obs["data"])
                outcome, rows, grip_at = self._plan(
                    tool, space, space_name, waypoints, note, obs, measured
                )
                watch = None
                if self.settings.settle and outcome.target is not None:
                    watch = Settle(space, outcome.target, self._rate)
                    watch.observe(measured[space_name])

                async def send(row: NDArray[np.float64]) -> None:
                    nonlocal obs, wire, played
                    mark = time.perf_counter()
                    await client.send_action(row)
                    obs = await client.get_observation(privileged=True)
                    wire += time.perf_counter() - mark
                    await self._record(obs)
                    history.push(self._cameras_of(obs))
                    self._tick_recorded(obs)
                    played += 1

                for row in rows[: self._max_ticks]:
                    await send(row)
                    if watch is not None:
                        watch.observe(self.embodiment.measure(obs["data"])[space_name])
                    if obs["terminated"]:
                        break
                if watch is not None and played == len(rows) and not obs["terminated"]:
                    while played < self._max_ticks and verdict is None:
                        await send(rows[-1])
                        verdict = watch.hold(self.embodiment.measure(obs["data"])[space_name])
                        if obs["terminated"]:
                            break
            finally:
                await client.close()
        ended = obs["terminated"]
        cut = not ended and (len(rows) > played or (watch is not None and verdict is None))
        if played and grip_at is not None:
            self._episode.grip = float(grip_at[min(played, len(grip_at)) - 1])
        if not played and ended and outcome.status == "played":
            outcome = Outcome("ended", 0, 0.0)
        if played:
            outcome = Outcome(
                "ended" if ended else "cut_short" if cut else "played",
                played,
                played / self._rate,
                tool=tool,
                space=space_name,
                target=outcome.target,
                limit_s=self.settings.max_call_s,
                settle=None if cut else verdict,
            )
        reply = render(
            outcome, self.embodiment.measure(obs["data"]), history.pick(self._rate), self._spaces
        )
        self.timing = CallTiming(time.perf_counter() - began, wire)
        return reply

    def _tick_recorded(self, obs: dict[str, Any]) -> None:
        data = obs["data"]
        self.recording.ticks.append(
            Tick(
                (len(self.recording.ticks) + 1) / self._rate,
                {name: np.array(data[name]) for name in self._state_names if name in data},
                {name: np.array(data[name]) for name in self._hidden if name in data},
            )
        )

    def _cameras_of(self, obs: dict[str, Any]) -> dict[str, NDArray[np.uint8]]:
        return {camera.rsplit("/", 1)[-1]: obs["data"][camera] for camera in self._cameras}

    def _plan(
        self,
        tool: ToolName,
        space: Space,
        space_name: SpaceName,
        waypoints: list[dict[str, float | None]],
        note: str | None,
        obs: dict[str, Any],
        measured: Any,
    ) -> tuple[Outcome, NDArray[np.float64], NDArray[np.float64] | None]:
        """The outcome if nothing plays, the rows to play, and the grip at each row."""
        nothing = np.zeros((0, 0))
        idle = Outcome("played", 0, 0.0)
        if self.recording.done_reason is not None:
            return Outcome("refused", 0, 0.0, _DONE_REFUSAL), nothing, None
        if obs["terminated"]:
            return idle, nothing, None
        start = np.array(measured[space_name], dtype=np.float64)
        grip = _grip_index(space)
        if grip is not None and self._episode.grip is not None:
            start[grip] = self._episode.grip
        call = parse(
            tool, waypoints, note, space=space, start=start, settings=self.settings, rate=self._rate
        )
        if isinstance(call, Refusal):
            return Outcome("refused", 0, 0.0, call.reason), nothing, None
        curve = through(call, start, self._rate, self.settings.path_density)
        veto = too_fast(curve, space)
        rows: Any = veto
        if veto is None:
            rows = self.embodiment.realize(space_name, curve, measured)
        if isinstance(rows, Veto):
            return Outcome("vetoed", 0, 0.0, rows.reason), nothing, None
        held = curve.poses[:, grip] if grip is not None else None
        return _planned(call, space_name, tool), np.asarray(rows), held

    async def _open_recording(self, obs: dict[str, Any]) -> None:
        if self._recorder is None and (trace_id := get_mcp_trace_id()) is not None:
            self._tick = 0
            self._recorder = TraceRecorder(
                trace_id=trace_id,
                fps=max(1, round(self._rate)),
                obs_space=self._obs_space,
                sim_clock=True,
                keep_every_video_frame=True,
            )
            await self._record(obs)  # the episode's opening scene

    async def _record(self, obs: dict[str, Any]) -> None:
        """Stream one tick's state and camera frames to the trace."""
        if (recorder := self._recorder) is not None:
            # Shielded: a cancelled move must not release the lock while the thread still writes.
            await asyncio.shield(self._record_tick(recorder, obs))

    async def _record_tick(self, recorder: TraceRecorder, obs: dict[str, Any]) -> None:
        async with self._recording:
            if recorder is self._recorder:  # the episode may have ended while waiting
                # Off the loop: an encoder that keeps every frame blocks while its queue drains.
                await asyncio.to_thread(recorder.record_observation, obs["data"], tick=self._tick)
                self._tick += 1


def _planned(call: Call, space_name: SpaceName, tool: ToolName) -> Outcome:
    return Outcome("played", 0, 0.0, tool=tool, space=space_name, target=call.targets[-1])


def _grip_index(space: Space) -> int | None:
    return next((i for i, dim in enumerate(space.dims) if dim.name == "grip"), None)


async def _wait_until_listening(task: asyncio.Task[None], port: int) -> None:
    """Wait for FastMCP's loopback listener, surfacing startup failure."""
    while True:
        if task.done():
            await task
            raise RuntimeError("direct-control MCP server stopped during startup")
        try:
            _, writer = await asyncio.open_connection("127.0.0.1", port)
        except OSError:
            await asyncio.sleep(0.01)
            continue
        writer.close()
        await writer.wait_closed()
        return
