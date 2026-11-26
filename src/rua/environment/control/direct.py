"""``DirectControl``: serve a robot's action space as MCP motion tools (standard v0.2).

``DirectControl(...).attach(sim)`` serves the sim's action space as an ``mcp``
capability beside ``robot``. The action's mode (``modes``) picks the one motion
tool; its ``names`` become the tool's dimensions (``dimensions``) and its ``limits``
(else ``stats``) bound them. Each call plans a path at the designer speed
(``motion``), plays it on the wire, ends by the end rule (``ending``) and answers
with the camera frames and a ``MoveReport`` (``report``). Single-env sims only.
Every tick streams to the rollout's trace, which needs ``HUD_API_KEY`` in the env
process.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import socket
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import Tool
from hud.capabilities import Capability
from hud.capabilities.mcp import get_mcp_trace_id
from hud.telemetry import flush
from jsonschema import ValidationError, validate

from rua.capabilities import RobotClient
from rua.environment.control.dimensions import (
    DEFAULT_TOLERANCE_M,
    LEVER_M,
    Dimensions,
    strict_object,
)
from rua.environment.control.ending import Arrival, EndRule, Motion
from rua.environment.control.modes import resolve_mode
from rua.environment.control.motion import Pacing, displacement, path
from rua.environment.control.report import Content, MoveReport, content
from rua.environment.orientation import euler_columns, wrap_angle
from rua.telemetry.recorder import TraceRecorder

if TYPE_CHECKING:
    from collections.abc import Iterable

    from fastmcp.tools import ToolResult
    from numpy.typing import NDArray

    from rua.environment.control.modes import Mode
    from rua.environment.endpoint import RobotEndpoint

# Observation ``type`` tags that mark an image rather than a state vector.
IMAGE_TYPES = frozenset({"rgb", "bgr", "gray", "depth"})

# Safety cap on one call. A full-range move at the default speed lasts 10 s, then
# settles for at most 3 s.
DEFAULT_TIMEOUT_S = 30.0

# Longest ``wait``, in sim seconds.
MAX_WAIT_S = 100.0

# Asked of the model on every call (unless ``use_annotation`` is off) so the
# transcript records what the model saw and why.
_NOTE = (
    "What you observe right now in the frames and state, and why you chose this. "
    "One or two plain sentences."
)

_WAIT = (
    f"Let `duration` sim seconds pass (at most {MAX_WAIT_S:g}) while the robot holds its pose, "
    "then return the camera frames and state. Pass null or 0 to just observe: "
    "one control tick passes while the robot holds its pose."
)
_DURATION = {"type": ["number", "null"], "description": "Sim seconds; null is 0."}


class _SchemaTool(Tool):
    """A tool that validates arguments against its advertised ``parameters``, then calls ``fn``."""

    fn: Callable[..., Any]

    async def run(self, arguments: dict[str, Any]) -> ToolResult:
        try:
            validate(arguments, self.parameters)
        except ValidationError as exc:
            raise ToolError(exc.message) from exc
        return self.convert_result(await self.fn(**arguments))


class _Plan(NamedTuple):
    """One call's action rows, where they start, the goal (``None``: nothing to reach) and
    the dimensions named."""

    rows: NDArray[np.float64]
    start: NDArray[np.float64]
    goal: NDArray[np.float64] | None
    named: set[str]


class DirectControl:
    """Serve a ``robot`` capability's action space as MCP motion tools.

    - ``dims`` - the dimensions a call may address, by tool or action name
      (default: all). The rest hold their commanded value. Orientation is
      addressed as ``roll`` / ``pitch`` / ``yaw``, not as quaternion components.
    - ``speed`` - absolute scalar moves travel this fraction of each dimension's
      range per second. Orientation travels this fraction of a full turn per second.
    - ``max_step`` - per-dimension step override by action name (e.g. a binary
      gripper that should switch in one step).
    - ``tolerance`` - how close counts as at the target, by quantity: ``position`` (m),
      ``rotation`` and ``joint`` (rad, default scaled from ``position``). Picks the verdict only.
    - ``timeout`` - safety cap, in seconds, on one call's motion. ``end`` says whether a
      longer one is cut there or refused.
    - ``end`` - when a targeting call returns and where the next move starts:
      ``Arrival()`` (default) or ``Playout()``; see ``rua.environment.control.ending``.
    - ``reference`` - maps observation data to the current action-space vector,
      where an absolute move starts on an episode's first call (later moves
      start from the last commanded target, or under ``Playout`` from it for the
      dimensions they name). Default: the one observation vector as wide as the
      action, which reads the gripper. A custom reference is taken not to read it,
      so gripper offsets are left out of ``off:`` and the verdict.
    - ``notes`` - embodiment facts the model needs (frames, units, gripper
      polarity), appended to the motion tool's description.
    - ``pre_check`` - vets each absolute move's action rows before they play; a
      returned reason refuses the move with it.
    - ``report_hook`` - extra reply lines for a call, from its ``MoveReport``.
    - ``use_annotation`` - ask the model for a ``note`` on every call (default).
    - ``use_wait`` - serve the ``wait`` tool (default).
    """

    def __init__(
        self,
        *,
        robot: str = "robot",
        name: str = "control",
        dims: list[str] | None = None,
        speed: float = 0.1,
        max_step: dict[str, float] | None = None,
        tolerance: dict[str, float] | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        end: EndRule | None = None,
        reference: Callable[[dict[str, NDArray[Any]]], NDArray[Any]] | None = None,
        notes: str = "",
        pre_check: Callable[[NDArray[np.float64]], str | None] | None = None,
        report_hook: Callable[[MoveReport], Iterable[str]] | None = None,
        use_annotation: bool = True,
        use_wait: bool = True,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(f"timeout must be positive seconds, got {timeout}")
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError(f"speed must be a positive fraction per second, got {speed}")
        unknown = sorted(set(tolerance or {}) - set(LEVER_M))
        if unknown:
            raise ValueError(f"tolerance keys {unknown} are not quantities {sorted(LEVER_M)}")
        self.robot = robot
        self.name = name
        self.dims = dims
        self.speed = speed
        self.max_step = max_step or {}
        position = (tolerance or {}).get("position", DEFAULT_TOLERANCE_M)
        self._tolerances = {
            quantity: (tolerance or {}).get(quantity, position / lever)
            for quantity, lever in LEVER_M.items()
        }
        # A gripper has no tolerance: it never decides the verdict.
        self._tolerances["grip"] = math.inf
        self.timeout = timeout
        self.end: EndRule = end if end is not None else Arrival()
        self.reference = reference
        self._reads_grip = reference is None
        self.notes = notes
        self.pre_check = pre_check
        self.report_hook = report_hook
        self.use_annotation = use_annotation
        self.use_wait = use_wait
        self._limit_ticks: int | None = None  # this episode's budget; None is unbounded
        self._described: list[tuple[Tool, str]] = []  # each served tool, less its budget text
        self._lock = asyncio.Lock()  # a slot takes one wire connection at a time
        self._command: NDArray[np.float64] | None = None  # this episode's last absolute target
        self._elapsed = 0  # ticks this episode has played
        self._serving: asyncio.Task[None] | None = None
        self._capability: Capability | None = None
        self._recorder: TraceRecorder | None = None  # this episode's trace telemetry
        self._tick = 0
        self._recording = asyncio.Lock()  # one tick is recorded (or the recorder closed) at a time

    @property
    def mode(self) -> Mode:
        """The served mode; known once ``start`` has read the contract."""
        if not hasattr(self, "_mode"):
            raise RuntimeError("the mode is known once start() has read the robot's contract")
        return self._mode

    def attach(self, endpoint: RobotEndpoint) -> DirectControl:
        """Register with a robotics endpoint, which owns serving and episode lifecycle."""
        endpoint.add_direct_control(self)
        return self

    async def start(self, robot: Capability) -> Capability:
        """Serve the tools derived from ``robot``'s contract; return their ``mcp`` capability."""
        if self._capability is not None:
            return self._capability
        # 1. Read the contract: the action's mode picks the tool, its names are the dimensions.
        self._robot = robot
        contract = robot.params["contract"]
        features: dict[str, dict[str, Any]] = contract["features"]
        action = next(f for f in features.values() if f["role"] == "action")
        self._mode = resolve_mode(action)
        bounds = action.get("limits") or action["stats"]
        self._dimensions = Dimensions(
            list(action["names"]),
            self._mode,
            np.asarray(bounds["min"], dtype=np.float64),
            np.asarray(bounds["max"], dtype=np.float64),
            self.dims,
        )
        # 2. Pacing: how far each dimension may go per tick, and how many ticks one call gets.
        self._rate = float(contract["control_rate"])
        self._pacing = Pacing(
            self._dimensions,
            speed=self.speed,
            rate=self._rate,
            absolute=self._mode.absolute,
            max_step=self.max_step,
        )
        self._max_ticks = max(1, math.ceil(self.timeout * self._rate))
        # 3. Observations: cameras become returned frames, the rest become labeled state text.
        observations = {n: f for n, f in features.items() if f["role"] == "observation"}
        self._obs_space = observations
        self._cameras = [n for n, f in observations.items() if f.get("type") == "rgb"]
        self._states = {
            n: f.get("names") for n, f in observations.items() if f.get("type") not in IMAGE_TYPES
        }
        self._fingers = [
            (name, key, column)
            for key, names in self._states.items()
            for column, name in enumerate(names or [])
            if "grip" in name
        ]
        self._euler_columns = {
            key: euler_columns(names or []) for key, names in self._states.items()
        }
        # Absolute moves need a start pose: default to the state vector as wide as the action.
        width = len(self._dimensions)
        self._reference = self.reference
        if self._mode.absolute and self._reference is None:
            wide = [n for n, names in self._states.items() if len(names or ()) == width]
            if len(wide) != 1:
                raise ValueError(
                    f"absolute control needs a reference: no single observation is as wide as "
                    f"the action ({width}); pass reference=..."
                )
            self._reference = lambda data: data[wide[0]]
        # A measured start only covers what the reference reads.
        self._measured_columns = {
            i
            for i, name in enumerate(self._dimensions.names)
            if self._reads_grip or "grip" not in name
        }

        # 4. Serve the tools over loopback HTTP on a free port; publish them as an mcp capability.
        server = FastMCP(name=self.name)
        server.add_tool(
            self._make_tool(
                self.move, self._mode.tool, self._describe(), {"targets": self._dimensions.schema()}
            )
        )
        if self.use_wait:
            server.add_tool(self._make_tool(self.wait, "wait", _WAIT, {"duration": _DURATION}))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self._serving = asyncio.create_task(
            server.run_async(
                transport="http",
                host="127.0.0.1",
                port=port,
                show_banner=False,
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

    def begin_episode(self, max_ticks: int | None) -> None:
        """Start an episode capped at ``max_ticks`` ticks (``None``: no limit).

        The bridge enforces the cap; this only tells the model its budget, in the served
        tools' descriptions and the time remaining on each reply. The previous episode's
        time is cleared.
        """
        self._limit_ticks = max_ticks
        self._elapsed = 0
        for tool, description in self._described:
            tool.description = description + self._budget

    @property
    def _budget(self) -> str:
        """Appended to the motion and wait tool descriptions while the episode is limited."""
        if self._limit_ticks is None:
            return ""
        return (
            f" You have {self._limit_ticks / self._rate:g} seconds of simulated time. Time "
            f"passes only while the robot {'moves or waits' if self.use_wait else 'moves'}; "
            "thinking is free. When it runs out the episode ends and is graded as it stands."
        )

    async def end_episode(self) -> None:
        """Clear the last absolute target and time spent, and close the episode's trace telemetry.

        A move still playing stops recording; the tick being recorded finishes first.
        """
        self._command = None
        self._elapsed = 0
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            async with self._recording:
                await asyncio.to_thread(recorder.close)  # flushes the video tails
                await asyncio.to_thread(flush)

    def _make_tool(
        self,
        fn: Callable[..., Any],
        name: str,
        description: str,
        properties: dict[str, Any],
    ) -> Tool:
        """A tool whose strict-mode schema requires every property; ``note`` joins if annotating."""
        if self.use_annotation:
            properties = {**properties, "note": {"type": "string", "description": _NOTE}}
        tool = _SchemaTool(
            name=name,
            description=description + self._budget,
            parameters=strict_object(properties),
            fn=fn,
        )
        self._described.append((tool, description))
        return tool

    # The one motion tool body; registered under the mode's tool name (move_to, ...).
    async def move(
        self, targets: dict[str, float | dict[str, float | None] | None], note: str = ""
    ) -> Content:
        # A group's dimensions are named ``group.leaf``, as in the contract; null ones hold.
        flat: dict[str, float | None] = {}
        for key, value in targets.items():
            if isinstance(value, dict):
                flat.update({f"{key}.{leaf}": number for leaf, number in value.items()})
            else:
                flat[key] = value
        values = {name: value for name, value in flat.items() if value is not None}
        bad = sorted(name for name, value in values.items() if not math.isfinite(value))
        if bad:
            raise ToolError(f"{', '.join(bad)} must be finite numbers")
        return await self._play(lambda obs: self._plan(values, obs), note)

    async def wait(self, duration: float | None, note: str = "") -> Content:
        seconds = duration or 0.0
        if not 0 <= seconds <= MAX_WAIT_S:
            raise ToolError(f"duration must be within [0, {MAX_WAIT_S:g}] s, got {seconds:g}")
        # At least one tick: the trace viewer needs every step to span one.
        ticks = max(1, round(seconds * self._rate))

        def hold(obs: dict[str, Any]) -> _Plan:
            start = self._start(obs)
            return _Plan(np.repeat(start[None], ticks, axis=0), start, None, set())

        return await self._play(hold, note)

    def _describe(self) -> str:
        hold = "Set a dimension (or a whole group) to null to leave it as it is."
        if self._mode.absolute:
            motion = (
                "Move to absolute targets. Null dimensions hold their commanded value. "
                f"The motion is interpolated at a safe speed: {self.speed * 100:g}% of each "
                f"range per second, so a full-range move takes about {1 / self.speed:g} s."
            )
            ending = self.end.describe(self.timeout)
        else:
            motion = (
                "Move by a displacement, in the action's own components (a rotation is not "
                "euler angles). Null dimensions do not move. The motion is split into steps "
                f"within the per-step bounds, played at {self._rate:g} steps per second."
            )
            cap = (
                f"A displacement that takes longer than {self.timeout:g} s is refused; split "
                "it into shorter moves."
                if self.end.refuse_over_cap
                else f"It stops at {self.timeout:g} s if the motion has not finished."
            )
            ending = (
                f"The call returns once the displacement has played, with the camera frames "
                f"and the pose. {cap}"
            )
        rotation = ""
        if self._dimensions.orientations:
            rotation = (
                " Orientation is intrinsic XYZ euler in radians (roll, pitch, yaw), "
                "converted to the arm's rotation and interpolated on the shortest arc, "
                f"at {self.speed * 360:g} degrees per second. Angles are periodic: "
                "pi and -pi are the same orientation, and the pose reports them in [-pi, pi)."
            )
        annotation = (
            " Include a note saying what you see and why you chose the motion."
            if self.use_annotation
            else ""
        )
        return f"{motion} {hold}{rotation} {ending}{annotation} {self.notes}".strip()

    def _start(self, obs: dict[str, Any]) -> NDArray[np.float64]:
        """The commanded target for absolute control, else zero.

        On an episode's first absolute move the commanded target is the reference.
        """
        if not self._mode.absolute:
            return np.zeros(len(self._dimensions), dtype=np.float64)
        return self._command.copy() if self._command is not None else self._proprio(obs)

    def _plan(self, values: dict[str, float], obs: dict[str, Any]) -> _Plan:
        """Action rows (cut at, or refused over, the safety cap), their start, goal, named dims."""
        if not values:
            look = " (`wait` to just look)" if self.use_wait else ""
            raise ToolError(f"set at least one action dimension{look}")
        named = set(values)
        commanded = self._start(obs)
        if not self._mode.absolute:
            span = self._dimensions.target(commanded, values, check_range=False)
            rows, ticks = displacement(span, self._pacing, limit=self._max_ticks)
            self._check_cap(ticks)
            return _Plan(rows, commanded, None, named)
        try:
            goal = self._dimensions.target(commanded, values, check_range=True)
        except ValueError as exc:
            raise ToolError(str(exc)) from exc
        start = commanded
        measured = self._proprio(obs)
        if (
            not self.end.continue_from_command
            and self._command is not None
            and measured.size == len(self._dimensions)
        ):
            # Named dimensions continue from where the arm is; unnamed ones hold their target.
            start = commanded.copy()
            columns = [c for c in self._dimensions.columns(named) if c in self._measured_columns]
            start[columns] = measured[columns]
        rows, ticks = path(start, [goal], self._dimensions, self._pacing, limit=self._max_ticks)
        self._check_cap(ticks)
        if self.pre_check is not None:
            proposal = rows.copy()
            proposal.flags.writeable = False
            if reason := self.pre_check(proposal):
                raise ToolError(f"pre-check rejected this motion: {reason}")
        return _Plan(rows, start, goal, named)

    def _check_cap(self, ticks: int) -> None:
        if ticks > self._max_ticks and self.end.refuse_over_cap:
            raise ToolError(
                f"this motion takes {ticks / self._rate:.1f} s at the safe speed, past the "
                f"{self.timeout:g} s cap; split it into shorter moves"
            )

    async def _play(self, plan: Callable[[dict[str, Any]], _Plan], note: str) -> Content:
        """Plan against the live observation, play until the end rule says done, and report."""
        # The note stays on the tool call; an empty one is a correctable miss, not a move.
        if self.use_annotation and not note.strip():
            raise ToolError("note must say what you see and why you chose this")
        # One short wire connection per call: the sim is frozen while the model thinks.
        async with self._lock:
            client = await RobotClient.connect(self._robot)
            try:
                obs = await client.get_observation()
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
                width = len(self._dimensions)
                planned = (
                    _Plan(np.zeros((0, width)), np.zeros(width), None, set())
                    if obs["terminated"]
                    else plan(obs)
                )
                goal, named = planned.goal, planned.named
                proprio = self._proprio(obs)
                quantities = (
                    []
                    if goal is None
                    else [g.quantity for g in self._dimensions.gaps(proprio, goal, named)]
                )

                async def send(row: NDArray[np.float64]) -> dict[str, Any]:
                    await client.send_action(row)
                    observed = await client.get_observation()
                    await self._record(observed)
                    if self._mode.absolute:
                        # Remember the target so the next call continues from it, not the sim pose.
                        self._command = row.copy()
                    return observed

                motion = Motion(
                    send,
                    obs,
                    pose=self._proprio,
                    fingers=self._finger_positions,
                    measure=lambda a, b: np.array(
                        [g.distance for g in self._dimensions.gaps(a, b, named)]
                    ),
                    goal=goal,
                    start_command=planned.start,
                    quantities=quantities,
                    tolerance=np.array([self._tolerances[q] for q in quantities]),
                )
                for row in planned.rows:
                    await motion.step(row)
                    if motion.terminated:
                        break
                rested = (
                    None
                    if goal is None
                    else await self.end.settle(motion, rate=self._rate, max_ticks=self._max_ticks)
                )
            finally:
                await client.close()
        self._elapsed += motion.played
        report = self._report(motion, rested, named)
        extra = list(self.report_hook(report)) if self.report_hook is not None else []
        return content(report, self._cameras, extra)

    def _report(self, motion: Motion, rested: bool | None, named: set[str]) -> MoveReport:
        data = motion.obs["data"]
        goal, proprio = motion.goal, motion.pose
        states: dict[str, dict[str, float]] = {}
        for key, names in self._states.items():
            vector = np.array(data[key], dtype=np.float64).reshape(-1)
            angles = self._euler_columns[key]
            vector[angles] = wrap_angle(vector[angles])
            labels = names or [str(i) for i in range(vector.size)]
            states[key] = {label: float(v) for label, v in zip(labels, vector, strict=True)}
        dims = self._dimensions
        command = goal if goal is not None else self._command
        gaps = [] if goal is None else self._dimensions.gaps(proprio, goal, named)
        arm = [gap for gap in gaps if gap.quantity != "grip"]
        verdict = None
        ranked = []
        if arm:
            shown = [gap for gap in gaps if self._reads_grip or gap.quantity != "grip"]
            # Largest first, measured against each dimension's tolerance so mm and rad compare.
            ranked = sorted(
                shown, key=lambda gap: gap.distance / self._tolerances[gap.quantity], reverse=True
            )
            arrived = not any(gap.distance > self._tolerances[gap.quantity] for gap in arm)
            verdict = self.end.verdict(arrived=arrived, rested=rested, terminated=motion.terminated)
        fingers = None
        if goal is not None and not arm and self._fingers:
            # A gripper call has no verdict: a jam on an object must not read as success.
            fingers = {
                name: float(value)
                for (name, _, _), value in zip(
                    self._fingers, self._finger_positions(motion.obs), strict=True
                )
            }
        ticks_left = None if self._limit_ticks is None else self._limit_ticks - self._elapsed
        return MoveReport(
            tool=self._mode.tool,
            data=data,
            played=motion.played,
            rate=self._rate,
            terminated=motion.terminated,
            seconds_left=None if ticks_left is None else ticks_left / self._rate,
            states=states,
            pose=dict(dims.reading(proprio)) if proprio.size == len(dims) else None,
            commanded=None if command is None else dict(dims.reading(command)),
            offsets=None
            if goal is None
            else dims.offsets(proprio, goal, reads_grip=self._reads_grip),
            fingers=fingers,
            verdict=verdict,
            gaps=ranked,
        )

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

    def _finger_positions(self, obs: dict[str, Any]) -> NDArray[np.float64]:
        return np.array(
            [np.asarray(obs["data"][key]).reshape(-1)[column] for _, key, column in self._fingers],
            dtype=np.float64,
        )

    def _proprio(self, obs: dict[str, Any]) -> NDArray[np.float64]:
        if self._reference is not None:
            return np.asarray(self._reference(obs["data"]), dtype=np.float64).reshape(-1)
        if self._states:
            key = next(iter(self._states))
            return np.asarray(obs["data"][key], dtype=np.float64).reshape(-1)
        return np.zeros(0, dtype=np.float64)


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
