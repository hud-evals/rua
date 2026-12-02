"""What an episode did, kept for grading outside the sim."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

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
class Measure:
    """What a success rule measured on a recording: dimension ``index`` of state ``feature``
    gave ``value``, against ``bar``."""

    feature: str
    index: int
    value: float
    bar: float
    unit: str

    @property
    def success(self) -> bool:
        return self.value >= self.bar


@dataclass(frozen=True)
class Task:
    """What the agent is asked and how a recording is measured. ``measure`` returns ``None``
    when the recording holds nothing to measure."""

    instruction: str
    measure: Callable[[Recording], Measure | None]


def grade(task: Task, recording: Recording) -> dict[str, Any]:
    """The score dict an env template yields: 1.0 when the measure reaches its bar, else 0.0.

    Beside the score it keeps the measure and what the agent said: ``done_reason`` and
    ``hindsight`` are the agent's claims, not evidence.
    """
    measure = task.measure(recording)
    success = measure is not None and measure.success
    return {
        "score": 1.0 if success else 0.0,
        "success": success,
        "measure": asdict(measure) if measure is not None else None,
        "done_reason": recording.done_reason,
        "hindsight": recording.hindsight,
    }


def last_above_first(
    feature: str, index: int, rise: float, *, unit: str = "m"
) -> Callable[[Recording], Measure | None]:
    """A success rule: ``privileged[feature][index]`` ends ``rise`` above where it began."""

    def measure(recording: Recording) -> Measure | None:
        if not recording.ticks:
            return None
        first, last = recording.ticks[0], recording.ticks[-1]
        height = float(last.privileged[feature][..., index] - first.privileged[feature][..., index])
        return Measure(feature=feature, index=index, value=height, bar=rise, unit=unit)

    return measure
