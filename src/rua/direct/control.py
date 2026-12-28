"""Direct control: an LLM moves a robot with timed keyframes served over MCP.

``DirectControl(embodiment).attach(endpoint)`` serves the one ``move`` tool, whose keyframes name
the parts of the embodiment's spec, beside the ``robot`` capability. A call is parsed against the
measured state, checked by the embodiment, played tick by tick on the wire, and answered with
every part's measured state and the camera frames. The rollout's trace gets the camera video at
``VIDEO_FPS`` with one state step per frame and one action step per request, which the env uploads
itself: its capability declares ``telemetry``, so the rollout grants it the trace.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import math
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool, ToolResult
from hud.capabilities import Capability
from hud.eval.run import export_step
from hud.telemetry import flush
from hud.telemetry.context import get_current_trace_id, get_mcp_trace_id
from hud.types import VideoSegmentStep
from jsonschema import ValidationError, validate
from mcp.types import BlobResourceContents, EmbeddedResource, TextContent

from rua.capabilities import RobotClient
from rua.direct import rotation
from rua.direct.cameras import describe_cameras
from rua.direct.curve import Veto, through, too_fast
from rua.direct.frames import Frame, FrameHistory
from rua.direct.keyframes import Refusal, parse
from rua.direct.recording import Recording, Task, Tick, grade
from rua.direct.reply import Content, Outcome, ends_short, render, veto_reason
from rua.direct.settings import read_settings
from rua.direct.settle import Settle, Verdict, at_rest
from rua.direct.tools import (
    DONE_DESCRIPTION,
    describe,
    done_schema,
    move_schema,
    object_schema,
    reset_description,
)
from rua.telemetry.recorder import TraceRecorder
from rua.telemetry.steps import StateFeature
from rua.telemetry.video import Tape

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud.types import Step
    from numpy.typing import NDArray

    from rua.direct.embodiment import Embodiment
    from rua.sim.endpoint import RobotEndpoint
    from rua.telemetry.steps import RequestStatus

VIDEO_FPS = 30
CLIP_WAIT_S = 3.0

logger = logging.getLogger(__name__)


def video_clip(camera: str, mp4: bytes, played: Mapping[str, int]) -> EmbeddedResource:
    """``camera``'s clip of the video ``played`` spans; MCP has no video block, so a resource."""
    return EmbeddedResource(
        type="resource",
        resource=BlobResourceContents(
            uri=f"rua://clip/{camera}",
            mimeType="video/mp4",
            blob=base64.b64encode(mp4).decode("ascii"),
        ),
        _meta={"hud/video": {**played, "camera": camera}},
    )


def sim_tick(obs: Mapping[str, Any]) -> int | None:
    """The bridge's tick of ``obs`` when the bridge keeps time running, else ``None``."""
    return (obs.get("meta") or {}).get("tick")


_DONE_REFUSAL = "you already called done. No more moves are accepted."
_TRIES_OVER = "that was your last try. No more moves are accepted."


class _SchemaTool(Tool):
    """A tool that validates arguments against its advertised ``parameters``, then calls ``fn``.

    With ``refuse``, a call the schema rejects is answered by ``refuse(reason)``, not an error.
    """

    fn: Callable[..., Any]
    refuse: Callable[[str], Any] | None = None

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            validate(arguments, self.parameters)
        except ValidationError as exc:
            where = "/".join(str(step) for step in exc.absolute_path)
            reason = f"{where}: {exc.message}" if where else exc.message
            if self.refuse is None:
                raise ToolError(reason) from exc
            return self.convert_result(await self.refuse(reason))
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

    # Each part's last setpoint. A call holds what it leaves out here, not at the measured state.
    commands: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    # Each rotating part's roll, pitch and yaw the first time the episode measured it.
    origins: dict[str, NDArray[np.float64]] = field(default_factory=dict)


@dataclass
class Tries:
    """An episode's tries: how many it gets and the grade of each one that has ended. The try in
    progress counts as left."""

    total: int
    grades: list[dict[str, Any]] = field(default_factory=list)

    @property
    def left(self) -> int:
        return self.total - len(self.grades)


class DirectControl:
    """Serve an embodiment's ``move`` tool over MCP on a ``robot`` capability.

    With the setting ``max_tries`` above 1 it also serves ``reset``. A try is graded the
    way the episode is: by ``task`` on the control's recording when it is set, else by the
    endpoint's sim. An env whose task changes per episode sets ``control.task`` in its template.
    """

    def __init__(
        self,
        embodiment: Embodiment,
        *,
        settings: Mapping[str, Any] | None = None,
        robot: str = "robot",
        name: str = "control",
        task: Task | None = None,
    ) -> None:
        self.embodiment = embodiment
        self.settings = read_settings(settings)
        self.robot = robot
        self.name = name
        self.task = task
        self.timing = CallTiming()
        self._endpoint: RobotEndpoint | None = None
        self._episode = _Episode()
        self.tries = Tries(self.settings["max_tries"])
        self.recording = Recording()  # this try's ticks, for grading outside the sim
        self._lock = asyncio.Lock()  # a slot takes one wire connection at a time
        self._serving: asyncio.Task[None] | None = None
        self._capability: Capability | None = None
        self.tape = Tape()
        self._recorder: TraceRecorder | None = None  # this episode's trace telemetry
        self._trace_id: str | None = None  # this episode's trace, once known
        self._played: dict[str, Any] | None = None
        self._tick = 0
        self._first_sim_tick = 0  # real time: the bridge's tick at the trace's opening scene
        self.real_time = False  # the robot's contract says time runs while the agent thinks
        self._history: FrameHistory | None = None  # this episode's frames, by tick
        self._recording = asyncio.Lock()  # one tick is recorded (or the recorder closed) at a time

    def attach(self, endpoint: RobotEndpoint) -> DirectControl:
        """Register with a robotics endpoint, which owns serving and episode lifecycle."""
        self._endpoint = endpoint
        endpoint.add_direct_control(self)
        return self

    async def capabilities(self, robot: Capability) -> list[Capability]:
        """Serve the tools; return what the env publishes beside the robot: their ``mcp``
        capability."""
        return [await self.start(robot)]

    async def start(self, robot: Capability) -> Capability:
        """Serve the tools; return their ``mcp`` capability."""
        if self._capability is not None:
            return self._capability
        self._robot = robot
        features: dict[str, dict[str, Any]] = robot.params["contract"]["features"]
        self._rate = float(robot.params["contract"]["control_rate"])
        self.real_time = bool(robot.params["contract"].get("real_time"))
        self._obs_space = {n: f for n, f in features.items() if f["role"] == "observation"}
        self._recorded_space = {
            n: f for n, f in features.items() if f["role"] in ("observation", "privileged")
        }
        self._state_names = [n for n, f in self._obs_space.items() if f.get("type") != "rgb"]
        self._hidden = [n for n, f in features.items() if f["role"] == "privileged"]
        self._action_names = next(
            (list(f.get("names") or []) for f in features.values() if f["role"] == "action"), []
        )
        self._cameras = [n for n, f in self._obs_space.items() if f.get("type") == "rgb"]
        self._streams = {camera.rsplit("/", 1)[-1]: camera for camera in self._cameras}
        self.camera_text = describe_cameras(self._obs_space)
        self._spec = self.embodiment.spec()
        rotation.check(self._spec, self.settings["rotation"])
        self._max_ticks = max(1, math.ceil(self.settings["max_call_s"] * self._rate))
        self._offsets = self._frame_offsets()

        server = FastMCP(name=self.name)
        for tool in self._tools():
            server.add_tool(tool)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        # A reply carries several camera frames. Streamed as SSE, which the server does for any call
        # over 15 s, the client drops it past 1 MiB (mcp 2.3.0), so every reply is one JSON body.
        # hud's MCP client drops an idle connection after 5 s, uvicorn's default keep-alive. The
        # server must outlast it, or a call ~5 s after the last meets a closed connection and the
        # session dies with it.
        self._serving = asyncio.create_task(
            server.run_async(
                transport="http",
                host="127.0.0.1",
                port=port,
                show_banner=False,
                json_response=True,
                uvicorn_config={"timeout_keep_alive": 3600},
            )
        )
        await _wait_until_listening(self._serving, port)
        tools = Capability.mcp(name=self.name, url=f"http://127.0.0.1:{port}/mcp")
        self._capability = replace(tools, params={**tools.params, "telemetry": True})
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

    def origins(
        self, measured: Mapping[str, NDArray[np.float64]]
    ) -> dict[str, NDArray[np.float64]]:
        """Each rotating part's roll, pitch and yaw at the episode's start, taken from
        ``measured`` the first time the episode asks."""
        for part in self._spec.parts:
            if rotation.rotates(part) and part.name not in self._episode.origins:
                rows = part.rotation
                assert rows is not None
                self._episode.origins[part.name] = np.array(measured[part.name])[list(rows)]
        return self._episode.origins

    async def reset(self) -> None:
        """Start a new episode at the endpoint's reset, with its recording open on the scene."""
        self.begin_episode()
        await self.open_recording()

    def begin_episode(self) -> None:
        """Start a new episode: no tries graded, its first try, an empty tape, and the trace of the
        rollout that reset it, when the env runs in the rollout's process."""
        self.tries = Tries(self.settings["max_tries"])
        self._trace_id = get_current_trace_id()
        self.tape = Tape()
        self.begin_try()

    def begin_try(self) -> None:
        """Start a try: no commands, no frames, an empty recording. The trace stays open."""
        self._episode = _Episode()
        self.recording = Recording()
        self._history = None

    def closed(self) -> str | None:
        """Why no move is accepted any more, or ``None`` while moves are."""
        if self.recording.done_reason is not None:
            return _DONE_REFUSAL
        if self.tries.left == 0:
            return _TRIES_OVER
        return None

    def result_extra(self) -> dict[str, Any]:
        """What an episode result records about its tries: the score of each one graded by
        ``reset``. Nothing when the episode has one try."""
        if self.tries.total == 1:
            return {}
        return {
            "tries": self.tries.total,
            "try_scores": [graded.get("score") for graded in self.tries.grades],
        }

    def _frame_offsets(self) -> list[int]:
        """The settings' frame offsets as tick counts. Two offsets must not share a tick."""
        history = self.settings["frame_history"]
        if self.settings["frame_unit"] == "steps":
            offsets = [round(offset) for offset in history]
        else:
            offsets = [round(offset * self._rate) for offset in history]
        if len(set(offsets)) < len(offsets):
            raise ValueError(
                f"frame_history {history} in {self.settings['frame_unit']} gives the ticks "
                f"{offsets} at {self._rate:g} Hz. Each offset needs its own tick."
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
        tools: list[Tool] = [
            _SchemaTool(
                name="move",
                description=describe(
                    self._spec, self.settings, cameras=self.camera_text, real_time=self.real_time
                ),
                parameters=move_schema(self._spec, self.settings),
                fn=self._stamped(self._move),
                refuse=self._refuse,
            )
        ]
        if self.settings["notes"]:
            tools.append(
                _SchemaTool(
                    name="done",
                    description=DONE_DESCRIPTION,
                    parameters=done_schema(),
                    fn=self._done,
                )
            )
        if self.tries.total > 1:
            tools.append(
                _SchemaTool(
                    name="reset",
                    description=reset_description(self.tries.total),
                    parameters=object_schema({}),
                    fn=self._stamped(self._reset),
                )
            )
        return tools

    async def _reset(self) -> Content:
        """Grade the try in progress, then reset the sim for the next try unless it was the last."""
        started_at = datetime.now(UTC)
        await self.open_recording()
        if (reason := self.closed()) is not None:
            refusal = {"status": "refused", "reason": reason}
            return [TextContent(type="text", text=json.dumps(refusal))]
        if self._endpoint is None:
            raise ToolError("reset needs the control attached to a robot endpoint")
        async with self._lock:
            graded = (
                grade(self.task, self.recording)
                if self.task is not None
                else await self._endpoint.grade()
            )
            self.tries.grades.append(graded)
            body: dict[str, Any] = {"try": len(self.tries.grades), "score": graded.get("score")}
            if "success" in graded:
                body["success"] = graded["success"]
            body["tries_left"] = self.tries.left
            if self.tries.left == 0:
                body["reason"] = _TRIES_OVER
                return [TextContent(type="text", text=json.dumps(body))]
            await self._endpoint.retry()
            self.begin_try()
            client = await RobotClient.connect(self._robot)
            try:
                obs = await client.get_observation(privileged=True)
            finally:
                await client.close()
            await self._record(obs)
            self._played = self.record_request(0, [], "completed", None, started_at, name="reset")
        measured = self.embodiment.measure(obs["data"])
        when = self._recorder.time(self._tick - 1) if self._recorder else 0
        frames = [
            Frame(camera, 0.0, pixels, t=when) for camera, pixels in self._cameras_of(obs).items()
        ]
        reply = render(
            Outcome("completed", 0, 0.0),
            measured,
            self.embodiment.report(obs["data"]),
            frames,
            self._spec,
            rotation=self.settings["rotation"],
            origins=self.origins(measured),
            streams=self._streams,
        )
        scene = json.loads(reply[0].text)  # type: ignore[union-attr]
        body.update({name: scene[name] for name in ("parts", "state") if name in scene})
        return [TextContent(type="text", text=json.dumps(body)), *reply[1:]]

    async def cut_clips(self, t0: int, t1: int) -> dict[str, bytes]:
        """Each camera's clip of the video from ``t0`` to ``t1``, cut from the tape. Ends the open
        fragments first, and waits up to ``CLIP_WAIT_S`` for them to be encoded."""
        if self._recorder is None or t1 <= t0:
            return {}
        await asyncio.to_thread(self._recorder.flush)
        deadline = time.monotonic() + CLIP_WAIT_S
        while not all(self.tape.reached(camera, t1) for camera in self._cameras):
            if time.monotonic() > deadline:
                logger.warning("video up to %d us was not encoded in %g s", t1, CLIP_WAIT_S)
                break
            await asyncio.sleep(0.02)
        clips = {camera: self.tape.clip(camera, t0, t1) for camera in self._cameras}
        return {camera: clip for camera, clip in clips.items() if clip is not None}

    async def _done(self, reason: str) -> Content:
        await self.open_recording()
        self.recording.done_reason = reason
        return [TextContent(type="text", text="Done. No more moves are accepted.")]

    async def open_recording(self) -> None:
        """Open the episode's trace telemetry at the scene as it is now, if it is not open.

        The endpoint opens it at reset, and every tool opens it on its first call, so a trace
        records the scene the agent first acted on even when no move ever plays.
        """
        if self._recorder is not None:
            return
        async with self._lock:
            client = await RobotClient.connect(self._robot)
            try:
                await self._open_recording(await client.get_observation(privileged=True))
            finally:
                await client.close()

    async def _refuse(self, reason: str) -> Content:
        """A call the schema rejects: nothing moves, and the reply is a refusal like any other."""
        return await self._move([], None, invalid=reason)

    def _stamped(
        self, call: Callable[..., Awaitable[Content]]
    ) -> Callable[..., Awaitable[ToolResult]]:
        """``call`` with its result stamped with the video time it played. With ``video_native``
        the result also carries each camera's clip of that video, as an MCP video resource."""

        async def run(**arguments: Any) -> ToolResult:
            self._trace()
            self._played = None
            content = await call(**arguments)
            if (clip := self._played) is None:
                return ToolResult(content=content)
            if self.settings["video_native"]:
                clips = await self.cut_clips(clip["t0"], clip["t1"])
                content = [*content, *(video_clip(c, mp4, clip) for c, mp4 in clips.items())]
            return ToolResult(
                content=content, meta={"hud/video": {**clip, "cameras": self._cameras}}
            )

        return run

    async def _move(
        self,
        keyframes: list[dict[str, Any]],
        note: str | None = None,
        *,
        invalid: str | None = None,
    ) -> Content:
        """Observe, measure, parse, check, play, observe, and render."""
        began = time.perf_counter()
        started_at = datetime.now(UTC)
        wire = 0.0
        played = 0
        sent: list[NDArray[np.float64]] = []
        verdict: Verdict | None = None
        # One short wire connection per call: the sim is frozen while the model thinks.
        async with self._lock:
            client = await RobotClient.connect(self._robot)
            try:
                mark = time.perf_counter()
                obs = await client.get_observation(privileged=True)
                wire += time.perf_counter() - mark
                await self._open_recording(obs)
                first_tick = self.trace_tick_of(obs)
                history = self._history
                if history is None:
                    history = self._history = FrameHistory(self._offsets)
                if len(history) == 0:
                    history.push(self._cameras_of(obs))
                measured = self.embodiment.measure(obs["data"])
                self.origins(measured)
                outcome, rows, poses, wanted = self._plan(keyframes, note, obs, measured, invalid)
                observed: dict[int, dict[str, NDArray[np.uint8]]] = {}
                watch = None
                if self.settings["settle"] and outcome.target is not None:
                    watch = Settle(self._spec, outcome.target, self._rate)
                    watch.observe(self._spec.flatten(measured))

                # Past frames and real time need every view.
                sparse = (
                    self.settings["render_on_reply"] and self._offsets == [0] and not self.real_time
                )
                views = {name: obs["data"][name] for name in self._cameras}

                async def send(row: NDArray[np.float64], *, render: bool = True) -> None:
                    nonlocal obs, wire, played, views
                    mark = time.perf_counter()
                    await client.send_action(row, render=render)
                    sent.append(row)
                    obs = await client.get_observation(privileged=True)
                    wire += time.perf_counter() - mark
                    shown = obs
                    if not render and not obs["terminated"]:
                        # The bridge may leave these views out: the trace holds the last ones.
                        shown = {**obs, "data": views | obs["data"]}
                    views = {name: shown["data"][name] for name in self._cameras}
                    await self._record(shown)
                    cameras = self._cameras_of(shown)
                    history.push(cameras)
                    self._tick_recorded(obs)
                    played += 1
                    if played in wanted:
                        observed[played] = cameras

                def flat() -> NDArray[np.float64]:
                    return self._spec.flatten(self.embodiment.measure(obs["data"]))

                planned = rows[: self._max_ticks]
                replied = {len(planned), *wanted}  # the ticks whose views the reply shows
                lead = self.settings["render_lead"]
                for index, row in enumerate(planned, 1):
                    due = any(0 <= tick - index <= lead for tick in replied)
                    await send(row, render=due or not sparse)
                    if watch is not None:
                        watch.observe(flat())
                    if obs["terminated"]:
                        break
                if watch is not None and played == len(rows) and not obs["terminated"]:
                    while played < self._max_ticks and verdict is None:
                        await send(rows[-1])
                        verdict = watch.hold(flat())
                        if obs["terminated"]:
                            break
            finally:
                await client.close()
        ended = obs["terminated"]
        cut = not ended and (len(rows) > played or (watch is not None and verdict is None))
        if played and poses is not None:
            last = self._spec.split(poses[min(played, len(poses)) - 1])
            self._episode.commands.update({name: values.copy() for name, values in last.items()})
        if not played and ended and outcome.status == "completed":
            outcome = Outcome("ended", 0, 0.0)
        final = self.embodiment.measure(obs["data"])
        if played:
            outcome = Outcome(
                "ended" if ended else "cut_short" if cut else "completed",
                played,
                played / self._rate,
                named=outcome.named,
                target=outcome.target,
                settle=None if cut else verdict,
            )
            if outcome.status == "completed" and ends_short(outcome, final, self._spec):
                outcome = replace(outcome, status="stopped_short")
        frames, snapshots = self._frames(observed, first_tick, played, history)
        self._played = self.record_request(
            first_tick, sent, outcome.status, outcome.reason, started_at
        )
        reply = render(
            outcome,
            final,
            self.embodiment.report(obs["data"]),
            frames,
            self._spec,
            snapshots,
            rotation=self.settings["rotation"],
            origins=self._episode.origins,
            streams=self._streams,
        )
        self.timing = CallTiming(time.perf_counter() - began, wire)
        return reply

    def _frames(
        self,
        observed: Mapping[int, Mapping[str, NDArray[np.uint8]]],
        first_tick: int,
        played: int,
        history: FrameHistory,
    ) -> tuple[list[Frame], list[list[Frame]]]:
        """The history frames and the observed snapshots, each tick once, stamped with the video
        time they show. A history frame of an observed tick carries the snapshot's call time."""
        rate, recorder = self._rate, self._recorder
        assert recorder is not None

        def when(tick: int) -> int:
            return recorder.time(first_tick + tick)

        frames = []
        for frame in history.pick(rate):
            tick = played - round(-frame.offset_s * rate)
            call_s = tick / rate if tick in observed else frame.call_s
            frames.append(replace(frame, t=when(tick), call_s=call_s))
        shown = {played - age for age in history.ages()}
        snapshots = [
            [
                Frame(camera, (tick - played) / rate, pixels, call_s=tick / rate, t=when(tick))
                for camera, pixels in cameras.items()
            ]
            for tick, cameras in sorted(observed.items())
            if tick not in shown
        ]
        return frames, snapshots

    def record_request(
        self,
        tick: int,
        rows: list[NDArray[np.float64]],
        status: RequestStatus,
        reason: str | None,
        started_at: datetime,
        name: str = "move",
        ended: tuple[int, datetime] | None = None,
    ) -> dict[str, int] | None:
        """Record one request to the trace. Returns the video it played, if any."""
        if self._recorder is None:
            return None
        self._recorder.flush_observation()
        clip = self._recorder.record_action(
            name,
            rows=rows,
            names=self._action_names,
            status=status,
            reason=reason,
            started_at=started_at,
            ended=ended,
        )
        return clip if clip["t1"] > clip["t0"] else None

    def trace_tick_of(self, obs: dict[str, Any]) -> int:
        """The trace tick a request observed at its start: the latest one recorded, or the
        bridge's when time ran on since."""
        tick = sim_tick(obs)
        return self._tick - 1 if tick is None else tick - self._first_sim_tick

    def _tick_recorded(self, obs: dict[str, Any]) -> None:
        data = obs["data"]
        tick = sim_tick(obs)
        self.recording.ticks.append(
            Tick(
                (len(self.recording.ticks) + 1 if tick is None else tick) / self._rate,
                {name: np.array(data[name]) for name in self._state_names if name in data},
                {name: np.array(data[name]) for name in self._hidden if name in data},
            )
        )

    def _cameras_of(self, obs: dict[str, Any]) -> dict[str, NDArray[np.uint8]]:
        return {camera.rsplit("/", 1)[-1]: obs["data"][camera] for camera in self._cameras}

    def _plan(
        self,
        keyframes: list[dict[str, Any]],
        note: str | None,
        obs: dict[str, Any],
        measured: Mapping[str, NDArray[np.float64]],
        invalid: str | None = None,
    ) -> tuple[Outcome, NDArray[np.float64], NDArray[np.float64] | None, frozenset[int]]:
        """The outcome if nothing plays, the rows to play, the setpoint at each row, and the
        ticks (counted from 1) nearest the observed keyframes' times."""
        nothing = np.zeros((0, 0))
        idle = Outcome("completed", 0, 0.0)
        if (closed := self.closed()) is not None:
            return Outcome("refused", 0, 0.0, closed), nothing, None, frozenset()
        if invalid is not None:
            return Outcome("refused", 0, 0.0, invalid), nothing, None, frozenset()
        if obs["terminated"]:
            return idle, nothing, None, frozenset()
        spec = self._spec
        start = spec.flatten(measured)
        start[at_rest(spec, start)] = 0.0
        held = start.copy()
        for name, command in self._episode.commands.items():
            held[spec.slices[name]] = command
        call = parse(
            keyframes,
            note,
            spec=spec,
            start=start,
            held=held,
            settings=self.settings,
            rate=self._rate,
            origins=self._episode.origins,
        )
        if isinstance(call, Refusal):
            return Outcome("refused", 0, 0.0, call.reason), nothing, None, frozenset()
        curve = through(call, call.start, spec, self._rate, self.settings["path_density"])
        veto = too_fast(curve, spec)
        rows: Any = veto
        if veto is None:
            rows = self.embodiment.realize(curve, measured)
        if isinstance(rows, Veto):
            reason = veto_reason(rows, spec, self.settings["rotation"], self._episode.origins)
            outcome = Outcome("vetoed", 0, 0.0, reason, blocked=rows.blocked)
            return outcome, nothing, None, frozenset()
        planned = Outcome("completed", 0, 0.0, named=call.named, target=curve.poses[-1])
        wanted = frozenset(
            max(1, round(t * self._rate))
            for t, watched in zip(call.times, call.observe, strict=True)
            if watched
        )
        return planned, np.asarray(rows), curve.poses, wanted

    def _trace(self) -> str | None:
        """The episode's trace: the one reset saw, else the first one a tool call carries. Steps
        recorded before it is known stay in the env."""
        if self._trace_id is None:
            self._trace_id = get_mcp_trace_id()
        return self._trace_id

    def _keep(self, step: Step[Any]) -> None:
        """Export ``step`` to the episode's trace, and keep a video fragment on the tape."""
        if isinstance(step, VideoSegmentStep) and self.settings["video_native"]:
            self.tape.keep(step)
        if self._trace_id is not None:
            export_step(self._trace_id, step)

    def task_prompt(self, prompt: str) -> str:
        """The prompt the endpoint's ``reset`` returns. The overview states the agent's turn cap,
        which the env does not know, so the prompt is unchanged."""
        return prompt

    async def record_images(self, images: Mapping[str, bytes]) -> None:
        """Put PNG images the agent was shown in the trace, by name, at the latest tick."""
        if (recorder := self._recorder) is None or not images:
            return
        async with self._recording:
            if recorder is self._recorder:
                tick = max(0, self._tick - 1)
                await asyncio.to_thread(recorder.record_images, images, tick=tick)

    async def _open_recording(self, obs: dict[str, Any]) -> None:
        if self._recorder is None:
            self._tick = 0
            self._first_sim_tick = sim_tick(obs) or 0
            self._recorder = TraceRecorder(
                sink=self._keep,
                fps=max(1, round(self._rate)),
                obs_space=self._recorded_space,
                keep_every_video_frame=True,
                video_fps=VIDEO_FPS,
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
                if (tick := sim_tick(obs)) is not None:
                    # Real time: ticks played while no one observed still pass on the trace.
                    self._tick = tick - self._first_sim_tick
                measured = self._measured_state(obs)
                # Off the loop: an encoder that keeps every frame blocks while its queue drains.
                await asyncio.to_thread(
                    recorder.record_observation, obs["data"], tick=self._tick, measured=measured
                )
                self._tick += 1

    def _measured_state(self, obs: dict[str, Any]) -> dict[str, StateFeature]:
        """Each part as the embodiment measures it, on its dims: what a move starts from."""
        measured = self.embodiment.measure(obs["data"])
        return {
            f"measured/{part.name}": StateFeature(
                names=[dim.name for dim in part.dims],
                values=np.asarray(measured[part.name], dtype=np.float64).ravel().tolist(),
                role="measured",
            )
            for part in self._spec.parts
        }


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
