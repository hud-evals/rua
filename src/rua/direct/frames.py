"""Camera frames a reply carries, and the history they are picked from."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Frame:
    """One camera image. ``offset_s`` is 0.0 for now and negative for the past."""

    camera: str
    offset_s: float
    pixels: NDArray[np.uint8]


class FrameHistory:
    """The last frames of each camera, one entry per played tick, for one episode."""

    def __init__(self, offsets_ticks: Sequence[int]) -> None:
        self._offsets = tuple(offsets_ticks)
        self._ticks: deque[dict[str, NDArray[np.uint8]]] = deque(maxlen=1 - min(self._offsets))

    def __len__(self) -> int:
        return len(self._ticks)

    def push(self, cameras: Mapping[str, NDArray[np.uint8]]) -> None:
        self._ticks.append(dict(cameras))

    def pick(self, rate: float) -> list[Frame]:
        """Every camera at every offset, oldest first. A young episode has fewer distinct ticks
        than offsets: each tick is shown once, labelled with the age it really has."""
        frames = []
        seen: set[int] = set()
        for offset in self._offsets:
            age = min(-offset, len(self._ticks) - 1)
            if age in seen:
                continue
            seen.add(age)
            for camera, pixels in self._ticks[-1 - age].items():
                frames.append(Frame(camera, -age / rate, pixels))
        return frames
