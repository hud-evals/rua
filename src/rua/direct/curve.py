"""The curve through keyframes and the speed and acceleration vetoes. Pure numpy functions."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from rua.orientation import (
    angular_distance,
    euler_to_xyzw,
    slerp,
    wrap_angle,
    xyzw_to_euler,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rua.direct.keyframes import Call
    from rua.direct.spaces import Column, RobotSpec

SPEED_MARGIN = 1.01
_UNIT_NAMES = {"m": "m", "rad": "deg", "1": "grip", "m/s": "m/s", "rad/s": "deg/s"}


@dataclass(frozen=True)
class Curve:
    """Setpoints at ticks ``k / rate`` for ``k = 1..N``, on the spec's flat columns.

    ``peak_speeds`` are the largest speeds per column along the whole curve, so a veto sees the
    true peak and not the smaller average over a tick. ``duration`` is the call's last keyframe
    time. ``knots`` (starting at 0) and ``segment_peaks`` (one row per segment between knots)
    let a veto name the keyframe and lengthen only the segments that are too fast. Without them
    the veto stretches the whole call.
    """

    times: NDArray[np.float64]
    poses: NDArray[np.float64]
    peak_speeds: NDArray[np.float64]
    duration: float
    knots: NDArray[np.float64] | None = None
    segment_peaks: NDArray[np.float64] | None = None

    def keyframes_at(self, times: NDArray[np.float64]) -> NDArray[np.int_]:
        """The keyframe number each time is heading for. A tick past the last keyframe, from
        rounding the duration up to a whole tick, counts for the last one."""
        assert self.knots is not None
        last = len(self.knots) - 1
        return np.minimum(np.searchsorted(self.knots[1:], times - 1e-9) + 1, last)

    def keyframe_end(self, tick: int) -> tuple[int, int]:
        """The keyframe number heading the tick at index ``tick`` and that keyframe's last tick."""
        numbers = self.keyframes_at(self.times)
        number = int(numbers[tick])
        return number, int(np.flatnonzero(numbers == number)[-1])


@dataclass(frozen=True)
class BlockingJoint:
    """A joint held at its limit. ``unit`` is ``rad`` or ``m``."""

    name: str
    value: float
    limit: float
    unit: Literal["rad", "m"]


@dataclass(frozen=True)
class Blocked:
    """Where a hand path stopped being followable, on one part's dimensions.

    ``path_blocked`` means the pose at ``t`` is reachable in another configuration but not
    continuously from the current one. ``unreachable`` means no configuration was found.
    ``target`` is the setpoint at ``t`` and ``reached`` the closest the part got to it. ``note``
    is an embodiment's own explanation, said after the standard sentence.
    """

    kind: Literal["path_blocked", "unreachable"]
    part: str
    keyframe: int
    t: float
    target: NDArray[np.float64]
    reached: NDArray[np.float64]
    joint: BlockingJoint | None = None
    note: str = ""

    def reason(self, reached: str | None = None) -> str:
        """The refusal text. ``reached`` is the pose reached and the miss in words, left out when
        the reader's rotation format is not known."""
        where = (
            f"the hand only gets to {reached}"
            if reached is not None
            else "the hand stops short of the target"
        )
        posture = (
            "The arm could hold the target in another posture, but not by moving straight from "
            "this one."
            if self.kind == "path_blocked"
            else "No arm posture reaches the target."
        )
        text = (
            f"{self.part}, keyframe {self.keyframe} at t={self.t:.2f} s: refused. On this move "
            f"{where}. {posture}"
        )
        return f"{text} {self.note}" if self.note else text


@dataclass(frozen=True)
class Veto:
    """An unsafe call. Nothing plays and the agent replans.

    ``reason`` of a blocked veto does not know the agent's rotation format and so leaves the pose
    out; ``veto_reason`` words it with the pose.
    """

    reason: str
    min_duration_s: float | None = None
    blocked: Blocked | None = None


def through(
    call: Call, start: NDArray[np.float64], spec: RobotSpec, rate: float, density: str
) -> Curve:
    """Setpoints for ``call`` from ``start``. Position columns end exactly at the last keyframe.

    Every column moves in a straight line at a constant rate from one keyframe to the next, so
    a position part passes each keyframe and stops at the last, and a velocity column ramps
    linearly and holds the last keyframe's value after it. An end-effector part's rotation
    turns along the shortest arc between keyframes at a constant angular rate.
    """
    targets = np.array(call.targets, dtype=np.float64)
    if density == "per_tick":
        knots = np.concatenate([[0.0], np.arange(1, len(targets) + 1) / rate])
        steps = _group_rates(spec, np.vstack([start, targets]), np.diff(knots))
        return Curve(knots[1:], targets, steps.max(axis=0), float(knots[-1]), knots, steps)
    knots = np.concatenate([[0.0], call.times])
    values = np.vstack([start, targets])
    segments = _group_rates(spec, values, np.diff(knots))
    count = math.ceil(knots[-1] * rate - 1e-9)
    planned = np.arange(1, count + 1) / rate
    poses = np.column_stack([np.interp(planned, knots, v) for v in values.T])
    _turn_on_arcs(spec, knots, values, planned, poses)
    return Curve(planned, poses, segments.max(axis=0), float(knots[-1]), knots, segments)


def _turn_on_arcs(
    spec: RobotSpec,
    knots: NDArray[np.float64],
    values: NDArray[np.float64],
    at: NDArray[np.float64],
    poses: NDArray[np.float64],
) -> None:
    """Set each end-effector rotation on the shortest arc between its keyframes, in place.

    Interpolated one Euler angle at a time, a rotation can swing through orientations far from
    both ends and out of reach. The last tick stays exactly on the last keyframe."""
    segment = np.clip(np.searchsorted(knots, at, side="right") - 1, 0, len(knots) - 2)
    fractions = np.minimum((at - knots[segment]) / np.diff(knots)[segment], 1.0)
    for part in spec.parts:
        if part.rotation is None:
            continue
        cols = [spec.slices[part.name].start + i for i in part.rotation]
        turns, angles = _turns(values[:, cols])
        if angles.sum() < 1e-9:
            continue
        for tick in range(len(at) - 1):
            k = segment[tick]
            roll, pitch, yaw = xyzw_to_euler(slerp(turns[k], turns[k + 1], fractions[tick]))
            eased = poses[tick, cols]
            options = [
                np.array([roll, pitch, yaw]),
                np.array([roll + np.pi, np.pi - pitch, yaw + np.pi]),
            ]
            near = [eased + wrap_angle(option - eased) for option in options]
            poses[tick, cols] = min(near, key=lambda option: float(np.abs(option - eased).sum()))


def _turns(rows: NDArray[np.float64]) -> tuple[list[NDArray[np.float64]], NDArray[np.float64]]:
    """Quaternions of roll, pitch, yaw rows and the angle between neighbours."""
    turns = [euler_to_xyzw(*row) for row in rows]
    return turns, np.array([angular_distance(a, b) for a, b in itertools.pairwise(turns)])


def _group_rates(
    spec: RobotSpec, rows: NDArray[np.float64], lengths: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Each column's rate on each segment between rows. A group's rate is the norm of its step
    and a rotation group's the turn angle, over the segment's length."""
    lengths = lengths[:, None]
    rates = np.abs(np.diff(rows, axis=0)) / lengths
    for part in spec.parts:
        first = spec.slices[part.name].start
        for group, index in part.groups:
            cols = [first + i for i in index]
            if group == "rotation":
                rates[:, cols] = _turns(rows[:, cols])[1][:, None] / lengths
            else:
                step = np.linalg.norm(np.diff(rows[:, cols], axis=0), axis=1, keepdims=True)
                rates[:, cols] = step / lengths
    return rates


def too_fast(curve: Curve, spec: RobotSpec) -> Veto | None:
    """Veto the curve when a column's speed passes its limit. A velocity column's speed is how
    fast it ramps, against its ``max_accel``. A grip column is never vetoed for speed.

    The minimum duration lengthens only the segments that are over, each by its own ratio, and
    keeps the rest of the call as it is.
    """
    columns, ramp = spec.columns, spec.velocity
    accels = np.array([column.dim.max_accel for column in columns])
    jaws = np.array([column.part.space == "grip" for column in columns])
    rates = np.where(jaws, np.inf, np.where(ramp, accels, [c.dim.max_speed for c in columns]))
    return _veto(curve, columns, rates, curve.peak_speeds, curve.segment_peaks)


def _veto(
    curve: Curve,
    columns: tuple[Column, ...],
    limits: NDArray[np.float64],
    peaks: NDArray[np.float64],
    segments: NDArray[np.float64] | None,
) -> Veto | None:
    ratios = peaks / limits
    worst = int(ratios.argmax())
    if ratios[worst] <= 1.0:
        return None
    column = columns[worst]
    dim = column.dim
    name = _label(column)
    verb = "accelerates too hard" if dim.unit.endswith("/s") else "moves too fast"
    scale = math.degrees(1.0) if dim.is_angle else 1.0
    peak = f"peak {_over(peaks[worst] * scale, limits[worst] * scale)} against a limit of "
    peak += f"{limits[worst] * scale:.3g} {_per_second(dim.unit)}"
    minimum = _up(curve.duration * float(ratios[worst]) * SPEED_MARGIN)
    call = f"the whole call lasts at least {minimum:.2f} s instead of {curve.duration:.2f} s"
    reason = f"{column.part.name}: {name} {verb}, {peak}. Slowed down, {call}."
    if curve.knots is not None and segments is not None:
        over = (segments / limits).max(axis=1)
        lengths = np.diff(curve.knots)
        stretch = float((lengths * np.maximum(over * SPEED_MARGIN - 1, 0)).sum())
        minimum = _up(curve.duration + stretch)
        call = f"the whole call lasts at least {minimum:.2f} s instead of {curve.duration:.2f} s"
        slow = int((segments[:, worst] / limits[worst]).argmax())
        start, end = float(curve.knots[slow]), float(curve.knots[slow + 1])
        needed = _up((end - start) * float(over[slow]) * SPEED_MARGIN)
        reason = (
            f"{column.part.name}, keyframe {slow + 1}: {name} {verb} between "
            f"t={start:g} s and t={end:g} s, {peak}. Give that segment at least {needed:.2f} s "
            f"instead of {end - start:.2f} s. With every segment that is too fast stretched "
            f"the same way, {call}."
        )
    return Veto(reason, minimum)


def _over(peak: float, limit: float) -> str:
    """``peak`` with enough digits to read above ``limit``."""
    digits = 3
    while digits < 9 and float(f"{peak:.{digits}g}") <= float(f"{limit:.3g}"):
        digits += 1
    return f"{peak:.{digits}g}"


def _up(seconds: float) -> float:
    """``seconds`` rounded up to the hundredth shown, so replaying it clears the limit."""
    return math.ceil(seconds * 100 - 1e-9) / 100


def _label(column: Column) -> str:
    """The dimension's name, or its group's when its limit caps the group's norm."""
    index = column.part.dims.index(column.dim)
    group = next((name for name, members in column.part.groups if index in members), None)
    return group or column.dim.name


def _per_second(unit: str) -> str:
    name = _UNIT_NAMES[unit]
    return f"{name[:-2]}/s\u00b2" if name.endswith("/s") else f"{name}/s"
