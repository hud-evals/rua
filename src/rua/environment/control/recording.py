"""What an episode did, kept for grading outside the sim."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Tick:
    """One played tick. ``state`` is the observation without images and ``privileged`` is the
    env's hidden state, which an agent never sees."""

    time_s: float
    state: Mapping[str, NDArray[Any]]
    privileged: Mapping[str, NDArray[Any]]


@dataclass
class Recording:
    """One episode's ticks, in order, and what the agent said when it stopped."""

    ticks: list[Tick] = field(default_factory=list)
    done_reason: str | None = None
    hindsight: str | None = None


@dataclass(frozen=True)
class Task:
    """What the agent is asked and how a recording is judged."""

    instruction: str
    success: Callable[[Recording], bool]


def grade(task: Task, recording: Recording) -> dict[str, Any]:
    """The score dict an env template yields: 1.0 when ``task.success`` holds, else 0.0."""
    success = bool(task.success(recording))
    return {"score": 1.0 if success else 0.0, "success": success}


def last_above_first(feature: str, index: int, rise: float) -> Callable[[Recording], bool]:
    """A success rule: ``privileged[feature][index]`` ends ``rise`` above where it began."""

    def success(recording: Recording) -> bool:
        if not recording.ticks:
            return False
        first, last = recording.ticks[0], recording.ticks[-1]
        height: np.float64 = (
            last.privileged[feature][..., index] - first.privileged[feature][..., index]
        )
        return bool(height >= rise)

    return success
