"""The curve through keyframes and the speed and acceleration vetoes. Pure numpy functions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rua.environment.control.keyframes import Call
    from rua.environment.control.spaces import Column, RobotSpec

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


@dataclass(frozen=True)
class Veto:
    """An unsafe call. Nothing plays and the agent replans."""

    reason: str
    min_duration_s: float | None = None


def through(
    call: Call, start: NDArray[np.float64], spec: RobotSpec, rate: float, density: str
) -> Curve:
    """Setpoints for ``call`` from ``start``. The last one equals the last keyframe exactly.

    A position column follows a monotone Hermite curve that rests at the last keyframe. A
    velocity column ramps linearly between keyframes from its start value.
    """
    if density == "per_tick":
        ticks = np.arange(1, len(call.times) + 1) / rate
        poses = np.array(call.targets, dtype=np.float64)
        steps = np.abs(np.diff(np.vstack([start, poses]), axis=0)) * rate
        knots = np.concatenate([[0.0], ticks])
        return Curve(ticks, poses, steps.max(axis=0), float(ticks[-1]), knots, steps)
    knots = np.concatenate([[0.0], call.times])
    values = np.vstack([start, call.targets])
    count = math.ceil(call.times[-1] * rate - 1e-9)
    ticks = np.arange(1, count + 1) / rate
    at = np.minimum(ticks, knots[-1])
    slopes = _slopes(knots, values)
    poses = _hermite(knots, values, slopes, at)
    segments = _segment_peaks(knots, values, slopes)
    accels = _segment_accels(knots, values, slopes)
    if (ramp := spec.velocity).any():
        poses[:, ramp] = np.column_stack([np.interp(at, knots, v) for v in values[:, ramp].T])
        segments[:, ramp] = np.abs(np.diff(values[:, ramp], axis=0)) / np.diff(knots)[:, None]
        accels[:, ramp] = 0.0
    poses[-1] = call.targets[-1]
    return Curve(ticks, poses, segments.max(axis=0), float(knots[-1]), knots, segments, accels)


def too_fast(curve: Curve, spec: RobotSpec) -> Veto | None:
    """Veto the curve when a column's peak speed, then its peak acceleration, passes its limit.

    The minimum duration lengthens only the segments that are over, each by its own ratio, and
    keeps the rest of the call as it is. A segment's acceleration falls with the square of its
    length, so an acceleration ratio lengthens it by the square root.
    """
    columns, ramp = spec.columns, spec.velocity
    accels = np.array([column.dim.max_accel for column in columns])
    rates = np.where(ramp, accels, [column.dim.max_speed for column in columns])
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
    verb = "accelerates too hard" if accel or dim.unit.endswith("/s") else "moves too fast"
    scale = math.degrees(1.0) if dim.is_angle else 1.0
    unit = _per_second(dim.unit, 2 if accel else 1)
    peak = f"peak {peaks[worst] * scale:.3g} against a limit of {limits[worst] * scale:.3g} {unit}"
    minimum = curve.duration * float(ratios[worst]) ** root * SPEED_MARGIN
    call = f"the whole call lasts at least {minimum:.2f} s instead of {curve.duration:.2f} s"
    reason = f"{column.part.name}: {dim.name} {verb}, {peak}. Slowed down, {call}."
    if curve.knots is not None and segments is not None:
        over = ((segments / limits) ** root).max(axis=1)
        lengths = np.diff(curve.knots)
        minimum = curve.duration + float((lengths * np.maximum(over * SPEED_MARGIN - 1, 0)).sum())
        call = f"the whole call lasts at least {minimum:.2f} s instead of {curve.duration:.2f} s"
        slow = int((segments[:, worst] / limits[worst]).argmax())
        start, end = float(curve.knots[slow]), float(curve.knots[slow + 1])
        needed = (end - start) * float(over[slow]) * SPEED_MARGIN
        reason = (
            f"{column.part.name}, keyframe {slow + 1}: {dim.name} {verb} between "
            f"t={start:g} s and t={end:g} s, {peak}. Give that segment at least {needed:.2f} s "
            f"instead of {end - start:.2f} s. With every segment that is too fast stretched "
            f"the same way, {call}."
        )
    return Veto(reason, minimum)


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
    h = np.diff(knots)[:, None]
    y0, y1, m0, m1 = values[:-1], values[1:], slopes[:-1], slopes[1:]
    a = 6 * (y0 - y1) + 3 * h * (m0 + m1)
    b = -6 * (y0 - y1) - h * (4 * m0 + 2 * m1)
    c = h * m0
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
    h = np.diff(knots)[:, None]
    y0, y1, m0, m1 = values[:-1], values[1:], slopes[:-1], slopes[1:]
    first = 6 * (y1 - y0) - h * (4 * m0 + 2 * m1)
    last = 6 * (y0 - y1) + h * (2 * m0 + 4 * m1)
    return np.maximum(np.abs(first), np.abs(last)) / h**2
