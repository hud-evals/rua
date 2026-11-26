"""Path and timing: how a target becomes one action row per control tick.

The harness owns both in v0.2. The path is a straight line from the start through
each waypoint, scalars lerped and rotations slerped on the shortest arc. Timing is a
fixed designer speed: absolute scalars travel ``speed`` of their range per second,
rotations ``speed`` of a full turn per second, and the slowest dimension of a
segment sets its tick count. A displacement is split into equal steps that fit
the contract's per-step box.

Tools serve one waypoint per call today; ``path`` already takes a list so that
agent-given waypoints only need a schema.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from rua.environment.orientation import angular_distance, slerp

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from rua.environment.control.dimensions import Dimensions

# One full turn in radians; an absolute orientation travels ``speed`` of it per second.
FULL_TURN = 2.0 * math.pi
# Rotations closer than this (rad) are the same orientation.
_SAME_ROTATION = 1e-8


class Pacing:
    """How far each contract column may move in one tick.

    Absolute modes: ``speed`` of each column's range per second, and ``speed`` of a full
    turn per second for rotations. Displacement modes: the per-step box, ``min(high, -low)``.
    ``max_step`` overrides one column's per-tick step (e.g. a binary gripper that should
    switch in one tick).
    """

    def __init__(
        self,
        dimensions: Dimensions,
        *,
        speed: float,
        rate: float,
        absolute: bool,
        max_step: dict[str, float] | None = None,
    ) -> None:
        low, high = dimensions.low, dimensions.high
        self.rate = rate
        self.step = speed * (high - low) / rate if absolute else np.minimum(high, -low)
        for name, step in (max_step or {}).items():
            self.step[dimensions.names.index(name)] = step
        if np.any(self.step <= 0):
            raise ValueError(f"every action dimension needs a positive step, got {self.step}")
        self.turn = speed * FULL_TURN / rate

    def ticks(self, start: NDArray[np.float64], end: NDArray[np.float64], dims: Dimensions) -> int:
        """Ticks the slowest dimension needs from ``start`` to ``end``, at least one."""
        span = np.abs(end - start)
        scalar = dims.scalar_columns
        ticks = 1
        if scalar:
            ticks = max(ticks, math.ceil(float(np.max(span[scalar] / self.step[scalar]))))
        for block in dims.orientations:
            angle = angular_distance(block.read(start), block.read(end))
            if angle > _SAME_ROTATION:
                ticks = max(ticks, math.ceil(angle / self.turn))
        return ticks


def segment(
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    ticks: int,
    dims: Dimensions,
    *,
    play: int | None = None,
) -> NDArray[np.float64]:
    """The first ``play`` (default all) of ``ticks`` rows on the line from ``start`` to ``end``.

    A whole segment lands exactly on ``end``, free of round-trip rotation error.
    """
    play = ticks if play is None else play
    fractions = np.linspace(1 / ticks, play / ticks, play)  # progress 0→1 per tick
    span = end - start
    turning = [
        (block, block.read(start), block.read(end))
        for block in dims.orientations
        if angular_distance(block.read(start), block.read(end)) > _SAME_ROTATION
    ]
    if not dims.orientations:
        rows = start + span * fractions[:, None]
    else:
        rows = np.repeat(start[None], play, axis=0)
        for index in dims.scalar_columns:
            rows[:, index] = start[index] + span[index] * fractions
        # Rotations are slerped (shortest arc), never lerped component-wise.
        for block, start_q, end_q in turning:
            for row, fraction in zip(rows, fractions, strict=True):
                block.write(row, slerp(start_q, end_q, float(fraction)))
        if play == ticks:
            rows[-1] = end
    return rows


def path(
    start: NDArray[np.float64],
    waypoints: Sequence[NDArray[np.float64]],
    dims: Dimensions,
    pacing: Pacing,
    *,
    limit: int,
) -> tuple[NDArray[np.float64], int]:
    """The first ``limit`` rows through every waypoint at the designer speed, and the full count.

    The full count says how long the whole path takes, so a caller can refuse or cut it.
    """
    pieces: list[NDArray[np.float64]] = []
    total = 0
    for waypoint in waypoints:
        ticks = pacing.ticks(start, waypoint, dims)
        room = limit - total
        if room > 0:
            pieces.append(segment(start, waypoint, ticks, dims, play=min(ticks, room)))
        total += ticks
        start = waypoint
    return (np.concatenate(pieces) if pieces else np.zeros((0, len(dims)))), total


def displacement(
    span: NDArray[np.float64], pacing: Pacing, *, limit: int
) -> tuple[NDArray[np.float64], int]:
    """The first ``limit`` equal per-tick steps of ``span`` that each fit the per-step box,
    and how many the whole displacement takes."""
    ticks = max(1, math.ceil(float(np.max(np.abs(span) / pacing.step))))
    return np.repeat((span / ticks)[None], min(ticks, limit), axis=0), ticks
