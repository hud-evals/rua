"""Checks one member of a ``Composite`` against another, on the planned path before it plays.

A member checks itself (its reach, joint limits and self-collision). A ``ClashCheck`` sees every
member's planned path at once, so it can veto one arm hitting the other. It runs after every
member has realized its rows, on the same ticks. ``rua.embodiments.mujoco_clash.ModelClash``
checks the arms' full collision geometry; ``HandClearance`` needs no model.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from rua.environment.control import RobotSpec


@dataclass(frozen=True)
class Planned:
    """One member's planned path: its spec, its parts' setpoints and its controller rows.

    ``poses`` and ``rows`` have one row per tick of the call. ``poses`` are in the robot's shared
    base frame, with an ``ee_delta`` part as its absolute pose.
    """

    spec: RobotSpec
    poses: Mapping[str, NDArray[np.float64]]
    rows: NDArray[np.float64]


@dataclass(frozen=True)
class Clash:
    """The first tick at which two members would collide, and what would touch."""

    tick: int
    members: tuple[str, str]
    what: str


class ClashCheck(Protocol):
    def __call__(self, members: Mapping[str, Planned]) -> Clash | None:
        """The first clash between two members along the planned path, or ``None``."""
        ...


class HandClearance:
    """Keep every two hands at least ``min_distance_m`` apart, from the planned hand poses.

    It needs no model of the arms, so it suits arms known only by their contracts. It sees only
    the hand points (the ``x``, ``y`` and ``z`` of each member's ``arm`` part), so elbows and
    forearms can still meet. Members whose arm is not in a hand space are skipped.
    """

    def __init__(self, min_distance_m: float) -> None:
        if not min_distance_m > 0:
            raise ValueError(f"min_distance_m must be above 0, got {min_distance_m}")
        self.min_distance_m = float(min_distance_m)

    def __call__(self, members: Mapping[str, Planned]) -> Clash | None:
        hands = {name: hand for name, plan in members.items() if (hand := _hand(plan)) is not None}
        first: Clash | None = None
        for (a, pa), (b, pb) in combinations(hands.items(), 2):
            distance = np.linalg.norm(pa - pb, axis=1)
            close = np.flatnonzero(distance < self.min_distance_m)
            if close.size and (first is None or close[0] < first.tick):
                tick = int(close[0])
                first = Clash(
                    tick,
                    (a, b),
                    f"the {a} and {b} hands would come {distance[tick] * 100:.1f} cm apart, "
                    f"closer than the {self.min_distance_m * 100:.1f} cm they must keep",
                )
        return first


def _hand(plan: Planned) -> NDArray[np.float64] | None:
    part = next((p for p in plan.spec.parts if p.name == "arm"), None)
    if part is None or part.space not in ("ee_abs", "ee_delta"):
        return None
    names = [dim.name for dim in part.dims]
    if not {"x", "y", "z"} <= set(names):
        raise ValueError(f"hand clearance needs the arm's x, y and z, the arm has {names}")
    return plan.poses["arm"][:, [names.index(axis) for axis in "xyz"]]
