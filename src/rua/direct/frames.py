"""Camera frames a reply carries, and the history they are picked from."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import repeat
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Frame:
    """One camera image. ``offset_s`` is 0.0 for now and negative for the past. ``call_s`` is
    the time from the call start of an observed keyframe's snapshot, else None."""

    camera: str
    offset_s: float
    pixels: NDArray[np.uint8]
    call_s: float | None = None


class FrameHistory:
    """Each camera's recent views. Missing real-time ticks have no image to show."""

    def __init__(self, offsets_ticks: Sequence[int]) -> None:
        self._offsets = tuple(offsets_ticks)
        self._max_age = -min(self._offsets)
        self._ticks: deque[dict[str, NDArray[np.uint8]] | None] = deque(maxlen=1 + self._max_age)
        self.last_tick: int | None = None

    def __len__(self) -> int:
        return len(self._ticks)

    def push(self, cameras: Mapping[str, NDArray[np.uint8]], tick: int | None = None) -> None:
        """Keep one entry per tick. A real-time bridge sends no frames for idle ticks."""
        if tick is None or self.last_tick is None:
            if tick != self.last_tick:  # A different clock starts a new history.
                self._ticks.clear()
        elif tick < self.last_tick:
            self._ticks.clear()
        elif tick == self.last_tick:
            self._ticks.pop()
        elif tick > self.last_tick + 1:
            missing = min(tick - self.last_tick - 1, self._max_age)
            self._ticks.extend(repeat(None, missing))
        self.last_tick = tick
        self._ticks.append(dict(cameras))

    def ages(self) -> list[int]:
        """The distinct ages in ticks that ``pick`` shows, oldest first. A young episode has
        fewer distinct ticks than offsets."""
        if not self._ticks:
            return []
        ages = dict.fromkeys(min(-offset, len(self._ticks) - 1) for offset in self._offsets)
        return [age for age in ages if self._ticks[-1 - age] is not None]

    def pick(self, rate: float) -> list[Frame]:
        """Every camera at every offset, oldest first, each tick shown once and labelled with
        the age it really has."""
        return [
            Frame(camera, -age / rate, pixels)
            for age in self.ages()
            for camera, pixels in (self._ticks[-1 - age] or {}).items()
        ]
