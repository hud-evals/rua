"""The optional hold after a call's last setpoint, until the robot has stopped.

With ``settings["settle"]`` on, the call keeps sending its final row until every judged column is
within tolerance, until the robot has rested short of it for a grace period, or until the hold
cap. The tolerances are v0.1's: 1 mm, which is 0.4 degrees for a wrist and 0.023 degrees for a
joint at the lever lengths below. Velocity and grip columns are not judged.

A velocity column is never settled: a call ends with it at its last commanded value. A velocity
measured within ``STOP_FRACTION`` of its range of zero counts as zero before the first command.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from rua.orientation import angular_distance, euler_to_xyzw

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rua.direct.spaces import Column, RobotSpec

Verdict = Literal["arrived", "short", "timeout"]

POSITION_TOLERANCE_M = 1e-3
# Fingertip metres per radian: a 0.15 m gripper at the wrist, a 2.5 m summed arm lever.
ROTATION_LEVER_M = 0.15
JOINT_LEVER_M = 2.5
# A tenth of each tolerance per tick is at rest. Grip has no tolerance and rests under a
# fingertip speed of 0.5 mm per tick on a 37.5 mm stroke.
REST_FRACTION = 0.1
GRIP_REST_PER_TICK = 5e-4 / 0.0375
WINDOW_TICKS = 3
WINDOW_S = 0.25
GRACE_S = 1.5
HOLD_S = 3.0
STOP_FRACTION = 0.05


def at_rest(spec: RobotSpec, values: NDArray[np.float64]) -> NDArray[np.bool_]:
    """The velocity columns whose value is within ``STOP_FRACTION`` of their range of zero."""
    reach = np.array([max(abs(c.dim.low), abs(c.dim.high)) for c in spec.columns])
    return spec.velocity & (np.abs(values) <= STOP_FRACTION * reach)


@dataclass
class Settle:
    """Watches a call's measured values, flat on the spec's columns, and says when the hold
    may stop."""

    spec: RobotSpec
    target: NDArray[np.float64]
    rate: float

    def __post_init__(self) -> None:
        columns = self.spec.columns
        self._tolerance = np.array([_tolerance(column) for column in columns])
        self._floor = np.array(
            [
                GRIP_REST_PER_TICK if column.dim.unit == "1" else REST_FRACTION * tol
                for column, tol in zip(columns, self._tolerance, strict=True)
            ]
        )
        self._wraps = np.array([column.dim.wraps for column in columns])
        self._rotations = [
            [self.spec.slices[part.name].start + i for i in part.rotation]
            for part in self.spec.parts
            if part.rotation is not None
        ]
        self._window = max(WINDOW_TICKS, math.ceil(WINDOW_S * self.rate))
        self._grace = max(1, math.ceil(GRACE_S * self.rate))
        # The hold must outlast rest detection, which at low rates takes longer than HOLD_S.
        self.hold_ticks = max(math.ceil(HOLD_S * self.rate), 2 * self._window + self._grace)
        self._steps: deque[NDArray[np.float64]] = deque(maxlen=2 * self._window)
        self._previous: NDArray[np.float64] | None = None
        self._rested = 0
        self._held = 0

    def observe(self, measured: NDArray[np.float64]) -> None:
        """Record a tick of the call's motion."""
        if self._previous is not None:
            self._steps.append(np.abs(self._delta(measured, self._previous)))
        self._previous = measured

    def hold(self, measured: NDArray[np.float64]) -> Verdict | None:
        """Record a held tick. Returns a verdict once the hold may stop."""
        self.observe(measured)
        self._held += 1
        rested = len(self._steps) == self._steps.maxlen and bool(
            np.all(np.mean(np.reshape(self._steps, (2, self._window, -1)), axis=1) < self._floor)
        )
        self._rested = self._rested + 1 if rested else 0
        gap = np.abs(self._delta(self.target, measured))
        judged = np.isfinite(self._tolerance)
        arrived = bool(np.all(gap[judged] <= self._tolerance[judged]))
        if rested and arrived:
            return "arrived"
        if rested and self._rested > self._grace:
            return "short"
        if self._held >= self.hold_ticks:
            return "timeout"
        return None

    def _delta(self, a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
        out = np.array(a - b, dtype=np.float64)
        out[self._wraps] = (out[self._wraps] + math.pi) % (2 * math.pi) - math.pi
        for cols in self._rotations:
            out[cols] = angular_distance(
                euler_to_xyzw(*(float(a[i]) for i in cols)),
                euler_to_xyzw(*(float(b[i]) for i in cols)),
            )
        return out


def _tolerance(column: Column) -> float:
    unit = column.dim.unit
    if unit == "m":
        return POSITION_TOLERANCE_M
    if unit in ("1", "m/s", "rad/s"):
        return math.inf
    lever = JOINT_LEVER_M if column.part.space == "joint_abs" else ROTATION_LEVER_M
    return POSITION_TOLERANCE_M / lever
