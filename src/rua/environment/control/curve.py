"""The curve through keyframes and the speed veto. Pure functions over numpy arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rua.environment.control.keyframes import Call
    from rua.environment.control.spaces import Space

SPEED_MARGIN = 1.01


@dataclass(frozen=True)
class Curve:
    """Setpoints at ticks ``k / rate`` for ``k = 1..N``, in the tool's own space.

    ``peak_speeds`` are the largest speeds per dimension along the whole curve, so a veto sees
    the true peak and not the smaller average over a tick. ``duration`` is the call's last
    keyframe time. ``knots`` (starting at 0) and ``segment_peaks`` (one row per segment between
    knots) let a veto lengthen only the segments that are too fast. Without them the veto
    stretches the whole call.
    """

    times: NDArray[np.float64]
    poses: NDArray[np.float64]
    peak_speeds: NDArray[np.float64]
    duration: float
    knots: NDArray[np.float64] | None = None
    segment_peaks: NDArray[np.float64] | None = None


@dataclass(frozen=True)
class Veto:
    """An unsafe call. Nothing plays and the agent replans."""

    reason: str
    min_duration_s: float | None = None


def through(call: Call, start: NDArray[np.float64], rate: float, density: str) -> Curve:
    """Setpoints for ``call`` from ``start``. The last one equals the last keyframe exactly."""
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
    slopes = _slopes(knots, values)
    poses = _hermite(knots, values, slopes, np.minimum(ticks, knots[-1]))
    poses[-1] = call.targets[-1]
    segments = _segment_peaks(knots, values, slopes)
    return Curve(ticks, poses, segments.max(axis=0), float(knots[-1]), knots, segments)


def too_fast(curve: Curve, space: Space) -> Veto | None:
    """Veto the curve when any dimension's peak per-tick speed passes its limit.

    The minimum duration lengthens only the segments that are too fast, each by its own ratio,
    and keeps the rest of the call as it is.
    """
    limits = np.array([dim.max_speed for dim in space.dims])
    speeds = np.broadcast_to(curve.peak_speeds, (1, len(curve.peak_speeds)))
    ratios = speeds.max(axis=0) / limits
    worst = int(ratios.argmax())
    if ratios[worst] <= 1.0:
        return None
    dim = space.dims[worst]
    where = ""
    minimum = curve.duration * float(ratios[worst]) * SPEED_MARGIN
    if curve.knots is not None and curve.segment_peaks is not None:
        over = (curve.segment_peaks / limits).max(axis=1)
        lengths = np.diff(curve.knots)
        minimum = curve.duration + float((lengths * np.maximum(over * SPEED_MARGIN - 1, 0)).sum())
        slow = int((curve.segment_peaks[:, worst] / limits[worst]).argmax())
        start, end = float(curve.knots[slow]), float(curve.knots[slow + 1])
        needed = (end - start) * float(over[slow]) * SPEED_MARGIN
        where = f" between t={start:g} s and t={end:g} s, which needs at least {needed:.2f} s"
    return Veto(
        f"{dim.name} moves too fast{where}, peak {speeds[:, worst].max():.3g} against a limit "
        f"of {dim.max_speed:.3g} per second. Allow at least {minimum:.2f} s in total.",
        minimum,
    )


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
