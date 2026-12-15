"""``robot.step(targets)``: one control tick toward a target, checked, for code that reads state
between ticks.

A step is direct control's own per-tick call, built from its public functions: ``parse`` in
per-tick mode, ``through``, ``too_fast`` and the embodiment's ``realize``, then the first row
played. Three things differ from a call of the ``move`` tool.

* The speed check compares with the previous command, not with the measured value, so a robot
  that lags its command does not hide a jump. The first step of an episode has no previous
  command and starts from the measured value.
* A position part also gets an acceleration check, against the change of the previous step.
* A part the step leaves out keeps its last command, and that includes a velocity part's
  velocity, which also holds after the cell ends until a step or move changes it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from jsonschema import ValidationError, validate

from rua.capabilities import RobotClient
from rua.code import wire
from rua.direct.control import sim_tick
from rua.direct.curve import through, too_fast
from rua.direct.frames import FrameHistory
from rua.direct.keyframes import Refusal, parse
from rua.direct.reply import veto_reason
from rua.direct.settle import at_rest
from rua.direct.tools import move_schema
from rua.orientation import (
    euler_to_xyzw,
    matrix_to_xyzw,
    xyzw_to_matrix,
    xyzw_to_rotvec,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rua.code.control import CodeControl
    from rua.direct.recording import Recording
    from rua.direct.spaces import Part
    from rua.telemetry.steps import RequestStatus

_STATUS: dict[str, RequestStatus] = {
    "Refused": "refused",
    "Vetoed": "vetoed",
    "EpisodeOver": "ended",
}
_ACCEL_SLACK = 1e-9
_UNITS = {"m": "m", "rad": "deg", "1": "grip"}
_SPEED = re.compile(
    r"^(?P<part>[^,:]+), keyframe \d+: (?P<what>.+?) (?:moves too fast|accelerates too hard) "
    r"between t=\S+ s and t=\S+ s, peak (?P<peak>[0-9.e+-]+) against a limit of "
    r"(?P<limit>[0-9.e+-]+) (?P<unit>\S+?)\. Give that segment.*$"
)


async def serve_step(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    return await control.stepper.step(args["targets"])


@dataclass
class _Run:
    """Steps played one after another, recorded on the trace as one request named ``step``."""

    started_at: datetime
    rows: list[NDArray[np.float64]] = field(default_factory=list)
    ticks: int = 0  # the recording's ticks after the run's last step
    ended: tuple[int, datetime] | None = None
    status: RequestStatus = "completed"


class Stepper:
    """The steps of one control: the check and the play.

    ``before`` is the command ahead of the previous one, kept so the next step can read the
    previous step's velocity. It counts only while no other tick has been played since.

    Steps that follow each other with nothing played between them make one request on the trace,
    recorded when anything else is recorded, the cell ends or the episode ends.
    """

    def __init__(self, control: CodeControl) -> None:
        self.control = control
        self._recording: Recording | None = None
        self._before: NDArray[np.float64] | None = None
        self._ticks = 0
        self._run: _Run | None = None

    def record_run(self) -> None:
        """Record the run of steps still open, if there is one."""
        run, self._run = self._run, None
        if run is not None and run.ended is not None:
            self.control.record_request(
                0, run.rows, run.status, None, run.started_at, "step", run.ended
            )

    def _extend_run(
        self, action: NDArray[np.float64], started_at: datetime, status: RequestStatus
    ) -> None:
        control = self.control
        recorder = control._recorder  # noqa: SLF001
        ticks = len(control.recording.ticks)
        if self._run is not None and self._run.ticks != ticks - 1:
            self.record_run()
        if recorder is None:
            return
        if self._run is None:
            self._run = _Run(started_at)
        self._run.rows.append(action)
        self._run.ticks = ticks
        self._run.ended = (recorder.video_end(), datetime.now(UTC))
        self._run.status = status
        if status != "completed":
            self.record_run()

    async def step(self, targets: Any) -> dict[str, Any]:
        """Play one tick toward ``targets``. Raises ``RequestError`` and plays nothing when the
        tick is refused or vetoed."""
        control = self.control
        started_at = datetime.now(UTC)
        async with control._lock:  # noqa: SLF001
            client = await RobotClient.connect(control._robot)  # noqa: SLF001
            try:
                obs = await client.get_observation(privileged=True)
                await self._begin(obs)
                tick = control.trace_tick_of(obs)
                try:
                    self._schema(targets)
                    if (closed := control.closed()) is not None:
                        raise wire.RequestError("Refused", closed)
                    if obs["terminated"]:
                        raise wire.RequestError("EpisodeOver", "the episode has ended")
                    measured = control.embodiment.measure(obs["data"])
                    previous = self._previous(measured)
                    pose, action = self._plan(targets, previous, measured)
                except wire.RequestError as exc:
                    status = _STATUS[exc.kind]
                    control.record_request(tick, [], status, exc.reason, started_at, "step")
                    raise
                obs = await self._play(client, action)
                status = "ended" if obs["terminated"] else "completed"
                self._extend_run(action, started_at, status)
                self._commit(previous, pose)
            finally:
                await client.close()
        ticks = len(control.recording.ticks)
        played = sim_tick(obs)
        return {
            "state": control.state_of(obs),
            "step": ticks,
            "t": (ticks if played is None else played) / control.rate,
            "ended": bool(obs["terminated"]),
        }

    def _schema(self, targets: Any) -> None:
        control = self.control
        if isinstance(targets, dict) and "t" in targets:
            raise wire.RequestError(
                "Refused",
                "a step takes no t. It plays one control tick, "
                f"{1 / control.rate:.4g} s, toward the targets.",
            )
        per_tick = {**control.settings, "path_density": "per_tick"}
        schema = move_schema(control._spec, per_tick)["properties"]["keyframes"]["items"]  # noqa: SLF001
        try:
            validate(targets, schema)
        except ValidationError as exc:
            where = "/".join(str(step) for step in exc.absolute_path)
            raise wire.RequestError(
                "Refused", f"{where}: {exc.message}" if where else exc.message
            ) from exc

    async def _begin(self, obs: dict[str, Any]) -> None:
        control = self.control
        if self._recording is not control.recording:
            self._recording, self._before, self._ticks = control.recording, None, 0
        await control._open_recording(obs)  # noqa: SLF001
        if control._history is None:  # noqa: SLF001
            control._history = FrameHistory(control._offsets)  # noqa: SLF001
        if len(control._history) == 0:  # noqa: SLF001
            control._history.push(control._cameras_of(obs))  # noqa: SLF001

    def _previous(self, measured: Any) -> NDArray[np.float64]:
        """Each column's last command, or its measured value before the episode has one."""
        spec = self.control._spec  # noqa: SLF001
        start = spec.flatten(measured)
        start[at_rest(spec, start)] = 0.0
        return self._held(start)

    def _held(self, start: NDArray[np.float64]) -> NDArray[np.float64]:
        spec = self.control._spec  # noqa: SLF001
        held = np.array(start)
        for name, command in self.control._episode.commands.items():  # noqa: SLF001
            held[spec.slices[name]] = command
        return held

    def _plan(
        self,
        targets: dict[str, Any],
        previous: NDArray[np.float64],
        measured: Any,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """The setpoint row and the controller row for this tick, or a ``RequestError``."""
        control = self.control
        spec, rate = control._spec, control.rate  # noqa: SLF001
        per_tick = {**control.settings, "path_density": "per_tick"}
        call = parse(
            [targets],
            None,
            spec=spec,
            start=previous,
            held=previous,
            settings=per_tick,
            rate=rate,
            origins=control.origins(measured),
        )
        if isinstance(call, Refusal):
            raise wire.RequestError("Refused", re.sub(r"^keyframe 1: ", "", call.reason))
        curve = through(call, call.start, spec, rate, "per_tick")
        row = np.array(curve.poses[:1])
        curve = replace(curve, times=curve.times[:1], poses=row)
        if (veto := too_fast(curve, spec)) is not None:
            raise wire.RequestError("Vetoed", _stepwise(veto.reason, rate))
        if (reason := self._too_sharp(row[0], previous)) is not None:
            raise wire.RequestError("Vetoed", reason)
        rows = control.embodiment.realize(curve, measured)
        if not isinstance(rows, np.ndarray):
            reason = veto_reason(
                rows, spec, control.settings["rotation"], control.origins(measured)
            )
            raise wire.RequestError("Vetoed", _stepwise(reason, rate))
        return row[0], rows[0]

    def _too_sharp(self, new: NDArray[np.float64], previous: NDArray[np.float64]) -> str | None:
        """The acceleration check on position parts: this step's change against the previous
        step's, group by group, in the units of the spec per second squared."""
        control = self.control
        spec, rate = control._spec, control.rate  # noqa: SLF001
        before = self._before if self._counts() else None
        now = _rates(spec, previous, new, rate)
        then = np.zeros_like(now) if before is None else _rates(spec, before, previous, rate)
        accel = (now - then) * rate
        worst, ratio = None, 1.0 + _ACCEL_SLACK
        for part in spec.parts:
            if spec.velocity[spec.slices[part.name]].any():
                continue
            for cols, limit, label in _limits(part, spec.slices[part.name].start):
                if math.isinf(limit):
                    continue
                size = float(np.linalg.norm(accel[cols]))
                if size / limit > ratio:
                    worst, ratio = (part, cols, limit, label, size), size / limit
        if worst is None:
            return None
        part, cols, limit, label, size = worst
        dim = spec.columns[cols[0]].dim
        scale, unit = (math.degrees(1.0), "deg") if dim.is_angle else (1.0, _UNITS[dim.unit])
        return (
            f"{part.name}: {label} accelerates too hard. Its speed would change by "
            f"{size * scale / rate:.4g} {unit}/s in one step, past the limit of "
            f"{limit * scale:.3g} {unit}/s\u00b2. The largest change of speed one step allows is "
            f"{limit * scale / rate:.4g} {unit}/s, from the previous step's speed."
        )

    def _counts(self) -> bool:
        return self._recording is self.control.recording and self._ticks == len(
            self.control.recording.ticks
        )

    async def _play(self, client: RobotClient, action: NDArray[np.float64]) -> dict[str, Any]:
        """Send the planned row and record the tick, as one tick of a ``move`` is."""
        control = self.control
        await client.send_action(action)
        obs = await client.get_observation(privileged=True)
        await control._record(obs)  # noqa: SLF001
        assert control._history is not None  # noqa: SLF001
        control._history.push(control._cameras_of(obs))  # noqa: SLF001
        control._tick_recorded(obs)  # noqa: SLF001
        return obs

    def _commit(self, previous: NDArray[np.float64], pose: NDArray[np.float64]) -> None:
        control = self.control
        spec = control._spec  # noqa: SLF001
        control._episode.commands.update(  # noqa: SLF001
            {name: values.copy() for name, values in spec.split(pose).items()}
        )
        self._before = previous
        self._ticks = len(control.recording.ticks)


def _limits(part: Part, first: int) -> list[tuple[list[int], float, str]]:
    """The position part's accelerations that are limited as one: (columns, limit, name)."""
    grouped: set[int] = set()
    found: list[tuple[list[int], float, str]] = []
    for group, index in part.groups:
        cols = [first + i for i in index]
        grouped.update(cols)
        found.append((cols, part.dims[index[0]].max_accel, group))
    found += [
        ([first + i], dim.max_accel, dim.name)
        for i, dim in enumerate(part.dims)
        if first + i not in grouped
    ]
    return found


def _rates(
    spec: Any, start: NDArray[np.float64], end: NDArray[np.float64], rate: float
) -> NDArray[np.float64]:
    """How fast each column moves from ``start`` to ``end`` in one tick. A rotation group's
    columns hold the angular velocity of the turn, as a vector, so a reversal shows."""
    out = (end - start) * rate
    for column, wraps in zip(range(len(out)), (c.dim.wraps for c in spec.columns), strict=True):
        if wraps:
            out[column] = ((end[column] - start[column] + math.pi) % (2 * math.pi) - math.pi) * rate
    for part in spec.parts:
        if (group := part.rotation) is None:
            continue
        cols = [spec.slices[part.name].start + i for i in group]
        turn = _matrix(end[cols]) @ _matrix(start[cols]).T
        out[cols] = xyzw_to_rotvec(matrix_to_xyzw(turn)) * rate
    return out


def _matrix(rpy: NDArray[np.float64]) -> NDArray[np.float64]:
    return xyzw_to_matrix(euler_to_xyzw(float(rpy[0]), float(rpy[1]), float(rpy[2])))


def _stepwise(reason: str, rate: float) -> str:
    """A veto's text reworded for one step: the change one step allows, in place of the time a
    segment would need, and no keyframe or time that means nothing for a single tick."""
    found = _SPEED.match(reason)
    if found is not None:
        peak, limit, unit = (float(found["peak"]), float(found["limit"]), found["unit"])
        per_step = unit[:-2] if unit.endswith("/s") else unit[:-1]
        return (
            f"{found['part']}: {found['what']} changes by {peak / rate:.4g} {per_step} in one "
            f"step, past the limit of {limit:.4g} {unit}. The largest change one step allows is "
            f"{limit / rate:.4g} {per_step}."
        )
    reason = re.sub(r" Give that segment.*$", "", reason)
    reason = re.sub(r", keyframe \d+:", ":", reason)
    return re.sub(r" at t=\S+ s", "", reason)
