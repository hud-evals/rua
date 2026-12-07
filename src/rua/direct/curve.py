"""The curve through keyframes and the speed and acceleration vetoes. Pure numpy functions."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from rua.direct.spaces import SPACES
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
    time. ``knots`` (starting at 0), ``segment_peaks`` and ``segment_accels`` (one row per
    segment between knots) let a veto name the keyframe and lengthen only the segments that are
    too fast. Without them the veto stretches the whole call and leaves acceleration unchecked.
    """

    times: NDArray[np.float64]
    poses: NDArray[np.float64]
    peak_speeds: NDArray[np.float64]
    duration: float
    knots: NDArray[np.float64] | None = None
    segment_peaks: NDArray[np.float64] | None = None
    segment_accels: NDArray[np.float64] | None = None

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

    A position column follows a monotone Hermite curve that rests at the last keyframe. A
    velocity column ramps linearly between keyframes from its start value and holds the last
    keyframe's value after it, so it ends the call at that velocity. An end-effector part's
    rotation turns along the shortest arc between keyframes, with the timing of the Hermite
    curves.
    """
    ramp = spec.velocity
    targets = np.array(call.targets, dtype=np.float64)
    if density == "per_tick":
        knots = np.concatenate([[0.0], np.arange(1, len(targets) + 1) / rate])
        steps = np.abs(np.diff(np.vstack([start, targets]), axis=0)) * rate
        _group_steps(spec, np.vstack([start, targets]), rate, steps)
        return Curve(knots[1:], targets, steps.max(axis=0), float(knots[-1]), knots, steps)
    knots = np.concatenate([[0.0], call.times])
    values = np.vstack([start, targets])
    slopes = _slopes(knots, values)
    segments = _segment_peaks(knots, values, slopes)
    accels = _segment_accels(knots, values, slopes)
    count = math.ceil(knots[-1] * rate - 1e-9)
    planned = np.arange(1, count + 1) / rate
    poses = _hermite(knots, values, slopes, planned)
    if ramp.any():
        poses[:, ramp] = np.column_stack([np.interp(planned, knots, v) for v in values[:, ramp].T])
        segments[:, ramp] = np.abs(np.diff(values[:, ramp], axis=0)) / np.diff(knots)[:, None]
        accels[:, ramp] = 0.0
    _group_rates(spec, knots, values, slopes, segments, accels)
    poses[-1] = targets[-1]
    _turn_on_arcs(spec, knots, values, planned, poses)
    return Curve(planned, poses, segments.max(axis=0), float(knots[-1]), knots, segments, accels)


def _turn_on_arcs(
    spec: RobotSpec,
    knots: NDArray[np.float64],
    values: NDArray[np.float64],
    at: NDArray[np.float64],
    poses: NDArray[np.float64],
) -> None:
    """Set each end-effector rotation on the shortest arc between its keyframes, in place.

    Eased one Euler angle at a time, a rotation can swing through orientations far from both
    ends and out of reach. The arc advances as a monotone Hermite curve through the summed
    turn angles, so it keeps the curve's timing and passes every keyframe. The last tick stays
    exactly on the last keyframe."""
    for part in spec.parts:
        if part.rotation is None:
            continue
        cols = [spec.slices[part.name].start + i for i in part.rotation]
        turns, angles, summed = _turns(values[:, cols])
        if angles.sum() < 1e-9:
            continue
        along = _hermite(knots, summed, _slopes(knots, summed), at)[:, 0]
        segment = np.clip(np.searchsorted(knots, at, side="right") - 1, 0, len(knots) - 2)
        for tick in range(len(at) - 1):
            k = segment[tick]
            fraction = 1.0 if angles[k] < 1e-12 else (along[tick] - summed[k, 0]) / angles[k]
            roll, pitch, yaw = xyzw_to_euler(
                slerp(turns[k], turns[k + 1], min(max(fraction, 0), 1))
            )
            eased = poses[tick, cols]
            options = [
                np.array([roll, pitch, yaw]),
                np.array([roll + np.pi, np.pi - pitch, yaw + np.pi]),
            ]
            near = [eased + wrap_angle(option - eased) for option in options]
            poses[tick, cols] = min(near, key=lambda option: float(np.abs(option - eased).sum()))


def _turns(
    rows: NDArray[np.float64],
) -> tuple[list[NDArray[np.float64]], NDArray[np.float64], NDArray[np.float64]]:
    """Quaternions of roll, pitch, yaw rows, the angle between neighbours, and the running sum
    of those angles as a column starting at 0."""
    turns = [euler_to_xyzw(*row) for row in rows]
    angles = np.array([angular_distance(a, b) for a, b in itertools.pairwise(turns)])
    return turns, angles, np.concatenate([[0.0], np.cumsum(angles)])[:, None]


def _group_rates(
    spec: RobotSpec,
    knots: NDArray[np.float64],
    values: NDArray[np.float64],
    slopes: NDArray[np.float64],
    segments: NDArray[np.float64],
    accels: NDArray[np.float64],
) -> None:
    """Replace each group's per-column peaks with the peak of its norm, in place.

    A position group's speed is the norm of its rate vector, sampled along each segment, and
    its acceleration peaks at a segment end. A rotation group's rate is how fast the shortest
    arc turns. A velocity group's rate is the norm of its linear ramps."""
    lengths = np.diff(knots)[:, None]
    for part in spec.parts:
        first = spec.slices[part.name].start
        velocity = SPACES[part.space].velocity
        for group, index in part.groups:
            cols = [first + i for i in index]
            if group == "rotation":
                _, _, summed = _turns(values[:, cols])
                turned = _slopes(knots, summed)
                segments[:, cols] = _segment_peaks(knots, summed, turned)
                accels[:, cols] = _segment_accels(knots, summed, turned)
            elif velocity:
                step = np.linalg.norm(np.diff(values[:, cols], axis=0), axis=1, keepdims=True)
                segments[:, cols] = step / lengths
            else:
                a, b, c, h = _rate_terms(knots, values[:, cols], slopes[:, cols])
                u = np.linspace(0.0, 1.0, 33)[:, None, None]
                rates = np.linalg.norm((a * u**2 + b * u + c) / h, axis=2)
                segments[:, cols] = rates.max(axis=0)[:, None]
                start, end = _accel_ends(knots, values[:, cols], slopes[:, cols])
                ends = np.maximum(np.linalg.norm(start, axis=1), np.linalg.norm(end, axis=1))
                accels[:, cols] = ends[:, None]


def _group_steps(
    spec: RobotSpec, rows: NDArray[np.float64], rate: float, steps: NDArray[np.float64]
) -> None:
    """Per-tick rates of each group as the norm of its step, or the turn angle, in place."""
    for part in spec.parts:
        first = spec.slices[part.name].start
        for group, index in part.groups:
            cols = [first + i for i in index]
            if group == "rotation":
                steps[:, cols] = (_turns(rows[:, cols])[1] * rate)[:, None]
            else:
                norm = np.linalg.norm(np.diff(rows[:, cols], axis=0), axis=1, keepdims=True)
                steps[:, cols] = norm * rate


def too_fast(curve: Curve, spec: RobotSpec) -> Veto | None:
    """Veto the curve when a column's peak speed, then its peak acceleration, passes its limit.

    A grip column is never vetoed for speed.

    The minimum duration lengthens only the segments that are over, each by its own ratio, and
    keeps the rest of the call as it is. A segment's acceleration falls with the square of its
    length, so an acceleration ratio lengthens it by the square root.
    """
    columns, ramp = spec.columns, spec.velocity
    accels = np.array([column.dim.max_accel for column in columns])
    jaws = np.array([column.part.space == "grip" for column in columns])
    rates = np.where(jaws, np.inf, np.where(ramp, accels, [c.dim.max_speed for c in columns]))
    veto = _veto(curve, columns, rates, curve.peak_speeds, curve.segment_peaks, accel=False)
    if veto is not None or curve.segment_accels is None:
        return veto
    limits = np.where(ramp, np.inf, accels)
    peaks = curve.segment_accels.max(axis=0)
    return _veto(curve, columns, limits, peaks, curve.segment_accels, accel=True)


def _veto(
    curve: Curve,
    columns: tuple[Column, ...],
    limits: NDArray[np.float64],
    peaks: NDArray[np.float64],
    segments: NDArray[np.float64] | None,
    *,
    accel: bool,
) -> Veto | None:
    root = 0.5 if accel else 1.0
    ratios = peaks / limits
    worst = int(ratios.argmax())
    if ratios[worst] <= 1.0:
        return None
    column = columns[worst]
    dim = column.dim
    name = _label(column)
    verb = "accelerates too hard" if accel or dim.unit.endswith("/s") else "moves too fast"
    scale = math.degrees(1.0) if dim.is_angle else 1.0
    unit = _per_second(dim.unit, 2 if accel else 1)
    peak = f"peak {_over(peaks[worst] * scale, limits[worst] * scale)} against a limit of "
    peak += f"{limits[worst] * scale:.3g} {unit}"
    minimum = _up(curve.duration * float(ratios[worst]) ** root * SPEED_MARGIN)
    call = f"the whole call lasts at least {minimum:.2f} s instead of {curve.duration:.2f} s"
    reason = f"{column.part.name}: {name} {verb}, {peak}. Slowed down, {call}."
    if curve.knots is not None and segments is not None:
        over = ((segments / limits) ** root).max(axis=1)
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


def _per_second(unit: str, order: int) -> str:
    name = _UNIT_NAMES[unit]
    if name.endswith("/s"):
        name, order = name[:-2], order + 1
    return f"{name}/s" if order == 1 else f"{name}/s\u00b2"


def _slopes(knots: NDArray[np.float64], values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Fritsch-Carlson slopes with zero slope at both ends, so the path rests only at the end."""
    h = np.diff(knots)[:, None]
    delta = np.diff(values, axis=0) / h
    slopes = np.zeros_like(values)
    if len(knots) < 3:
        return slopes
    a, b = delta[:-1], delta[1:]
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    monotone = a * b > 0
    safe_a = np.where(monotone, a, 1.0)
    safe_b = np.where(monotone, b, 1.0)
    mean = (w1 + w2) / (w1 / safe_a + w2 / safe_b)
    slopes[1:-1] = np.where(monotone, mean, 0.0)
    return slopes


def _hermite(
    knots: NDArray[np.float64],
    values: NDArray[np.float64],
    slopes: NDArray[np.float64],
    at: NDArray[np.float64],
) -> NDArray[np.float64]:
    k = np.clip(np.searchsorted(knots, at, side="right") - 1, 0, len(knots) - 2)
    h = (knots[k + 1] - knots[k])[:, None]
    u = ((at - knots[k]) / h[:, 0])[:, None]
    u2, u3 = u * u, u * u * u
    y0, y1, m0, m1 = values[k], values[k + 1], slopes[:-1][k], slopes[1:][k]
    poses = (
        (2 * u3 - 3 * u2 + 1) * y0
        + (u3 - 2 * u2 + u) * h * m0
        + (-2 * u3 + 3 * u2) * y1
        + (u3 - u2) * h * m1
    )
    return np.where(y0 == y1, y0, poses)


def _segment_peaks(
    knots: NDArray[np.float64], values: NDArray[np.float64], slopes: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Largest ``|dy/dt|`` per segment and dimension. A segment's speed is a quadratic in ``u``."""
    a, b, c, h = _rate_terms(knots, values, slopes)
    ends = np.maximum(np.abs(c), np.abs(a + b + c)) / h
    with np.errstate(divide="ignore", invalid="ignore"):
        peak_at = np.where(a != 0, -b / (2 * a), 0.0)
    inside = (peak_at > 0) & (peak_at < 1)
    middle = np.where(inside, np.abs(a * peak_at**2 + b * peak_at + c) / h, 0.0)
    return np.maximum(ends, middle)


def _segment_accels(
    knots: NDArray[np.float64], values: NDArray[np.float64], slopes: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Largest ``|d2y/dt2|`` per segment and dimension. It is linear in ``u``: peaks at an end."""
    first, last = _accel_ends(knots, values, slopes)
    return np.maximum(np.abs(first), np.abs(last))


def _rate_terms(
    knots: NDArray[np.float64], values: NDArray[np.float64], slopes: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``a``, ``b``, ``c`` and ``h`` per segment: ``dy/dt = (a u^2 + b u + c) / h``."""
    h = np.diff(knots)[:, None]
    y0, y1, m0, m1 = values[:-1], values[1:], slopes[:-1], slopes[1:]
    a = 6 * (y0 - y1) + 3 * h * (m0 + m1)
    b = -6 * (y0 - y1) - h * (4 * m0 + 2 * m1)
    return a, b, h * m0, h


def _accel_ends(
    knots: NDArray[np.float64], values: NDArray[np.float64], slopes: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Signed ``d2y/dt2`` at the start and the end of each segment."""
    h = np.diff(knots)[:, None]
    y0, y1, m0, m1 = values[:-1], values[1:], slopes[:-1], slopes[1:]
    first = 6 * (y1 - y0) - h * (4 * m0 + 2 * m1)
    last = 6 * (y0 - y1) + h * (2 * m0 + 4 * m1)
    return first / h**2, last / h**2
