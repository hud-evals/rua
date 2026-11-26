"""When a move ends: hold the target until the arm rests.

After the motion plays, ``settle`` holds the target until the arm rests within
tolerance, or rests short of it for ``GRACE_S``, for at most ``SETTLE_S``.
``verdict`` is the reply's judgement of the result.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from rua.environment.control.dimensions import DEFAULT_TOLERANCE_M, LEVER_M

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from typing import Any

    from numpy.typing import NDArray

# Longest hold after the motion plays, and the rest an arm outside tolerance gets within it (s).
SETTLE_S = 3.0
GRACE_S = 1.5
# At rest: over each of the last two windows of max(3 ticks, 0.25 s), every named arm
# dimension's mean change per tick is under a tenth of its default tolerance.
_WINDOW_TICKS = 3
_WINDOW_S = 0.25
_FLOORS = {quantity: 0.1 * DEFAULT_TOLERANCE_M / lever for quantity, lever in LEVER_M.items()}
# Rest only counts once every arm dimension has closed half its commanded travel.
_RESPONDED = 0.5
# A gripper change also waits for a finger to move faster than this (m/tick), then for all
# fingers to stay slower for this many ticks.
_FINGER_REST_M = 5e-4
_FINGER_REST_TICKS = 3


class Motion:
    """One call as it plays on the wire: the ticks sent, and what the arm did meanwhile.

    ``send`` plays one action row and returns the next observation. With a ``goal``,
    each tick records every named dimension's change (``measure`` between two poses),
    which is what rest detection reads.
    """

    def __init__(
        self,
        send: Callable[[NDArray[np.float64]], Awaitable[dict[str, Any]]],
        obs: dict[str, Any],
        *,
        pose: Callable[[dict[str, Any]], NDArray[np.float64]],
        fingers: Callable[[dict[str, Any]], NDArray[np.float64]],
        measure: Callable[[NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]],
        goal: NDArray[np.float64] | None,
        start_command: NDArray[np.float64],
        quantities: list[str],
        tolerance: NDArray[np.float64],
    ) -> None:
        self._send = send
        self._pose_of = pose
        self._fingers_of = fingers
        self.measure = measure
        self.obs = obs
        self.goal = goal
        self.start_command = start_command
        self.quantities = quantities  # what each named dimension's gap measures, in order
        self.tolerance = tolerance  # each named dimension's tolerance, in that order
        self.played = 0
        self.pose = pose(obs)
        self.start_pose = self.pose
        self.fingers = [fingers(obs)]
        self.speeds: list[NDArray[np.float64]] = []  # each tick: every named dimension's change

    @property
    def terminated(self) -> bool:
        return bool(self.obs["terminated"])

    @property
    def has_fingers(self) -> bool:
        return self.fingers[0].size > 0

    def remaining(self) -> NDArray[np.float64]:
        assert self.goal is not None
        return self.measure(self.pose, self.goal)

    async def step(self, row: NDArray[np.float64]) -> None:
        self.obs = await self._send(row)
        self.played += 1
        previous, self.pose = self.pose, self._pose_of(self.obs)
        self.fingers.append(self._fingers_of(self.obs))
        if self.goal is not None:
            self.speeds.append(self.measure(self.pose, previous))


async def settle(motion: Motion, *, rate: float, max_ticks: int) -> bool:
    """Hold the goal after the motion plays; whether the arm came to rest."""
    goal = motion.goal
    assert goal is not None
    window = max(_WINDOW_TICKS, math.ceil(_WINDOW_S * rate))
    grace_ticks = max(1, math.ceil(GRACE_S * rate))
    # The hold must outlast rest detection, which at low rates takes longer than SETTLE_S.
    settle_ticks = max(math.ceil(SETTLE_S * rate), 2 * window + grace_ticks)
    # A gripper is never held for here: its fingers are waited for instead.
    floor = np.array([_FLOORS.get(quantity, np.inf) for quantity in motion.quantities])
    travel = motion.measure(motion.start_command, goal)
    gap_at_start = motion.measure(motion.start_pose, goal)
    wait_fingers = motion.has_fingers and any(
        quantity == "grip" and distance > 0
        for quantity, distance in zip(motion.quantities, travel, strict=True)
    )
    held = 0
    rest_ticks = 0
    while True:
        remaining = motion.remaining()
        finger_speed = np.abs(np.diff(motion.fingers, axis=0))
        recent = motion.speeds[-2 * window :]
        rested = (
            len(recent) == 2 * window
            and bool(np.all(np.reshape(recent, (2, window, -1)).mean(1) < floor))
            and (
                not wait_fingers
                or bool(np.all(finger_speed[-_FINGER_REST_TICKS:] < _FINGER_REST_M))
            )
        )
        # Slow to start looks like rest, so returning early waits for a response.
        responded = bool(
            np.all((travel <= floor) | (gap_at_start - remaining >= _RESPONDED * travel))
        ) and (not wait_fingers or bool(np.any(finger_speed > _FINGER_REST_M)))
        rest_ticks = rest_ticks + 1 if rested else 0
        arrived = bool(np.all(remaining <= motion.tolerance))
        if (
            (rested and responded and (arrived or rest_ticks > grace_ticks))
            or motion.terminated
            or held >= settle_ticks
            or motion.played >= max_ticks
        ):
            return rested
        await motion.step(goal)
        held += 1


def verdict(*, arrived: bool, rested: bool, terminated: bool) -> str:
    """The reply's one-line judgement of a targeting call."""
    if not rested:
        if terminated:
            return "The episode ended before the arm settled."
        return "Ran out of time before settling; the arm was still moving."
    if not arrived:
        return "Stopped short of the target; the arm is at rest."
    return "At the target."
