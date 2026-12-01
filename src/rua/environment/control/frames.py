"""Camera frames a reply carries, and the history they are picked from."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Frame:
    """One camera image. ``offset_s`` is 0.0 for now and negative for the past. ``call_s`` is
    the time from the call start of a frame an observed keyframe asked for, else None."""

    camera: str
    offset_s: float
    pixels: NDArray[np.uint8]
    call_s: float | None = None


class FrameHistory:
    """The last frames of each camera, one entry per played tick, for one episode."""

    def __init__(self, offsets_ticks: Sequence[int]) -> None:
        self._offsets = tuple(offsets_ticks)
        self._ticks: deque[dict[str, NDArray[np.uint8]]] = deque(maxlen=1 - min(self._offsets))

    def __len__(self) -> int:
        return len(self._ticks)

    def push(self, cameras: Mapping[str, NDArray[np.uint8]]) -> None:
        self._ticks.append(dict(cameras))

    def ages(self) -> list[int]:
        """The distinct ages in ticks that ``pick`` shows, oldest first. A young episode has
        fewer distinct ticks than offsets."""
        return list(dict.fromkeys(min(-offset, len(self._ticks) - 1) for offset in self._offsets))

    def pick(self, rate: float) -> list[Frame]:
        """Every camera at every offset, oldest first, each tick shown once and labelled with
        the age it really has."""
        return [
            Frame(camera, -age / rate, pixels)
            for age in self.ages()
            for camera, pixels in self._ticks[-1 - age].items()
        ]


def observed_ticks(
    times: Sequence[float], observe: Sequence[bool], rate: float, count: int, last: int
) -> list[int]:
    """Up to ``count`` ticks of a call to show, evenly spread over the observed keyframes.

    A keyframe's ticks run from the one after the previous keyframe's to the one that reaches
    it. Tick ``last`` and later are left out, since the reply shows the end of the call anyway.
    The picks are evenly spaced and end with the last observed tick.
    """
    ends = [math.ceil(t * rate - 1e-9) for t in times]
    ticks = [
        tick
        for (begin, end), watched in zip(pairwise([0, *ends]), observe, strict=True)
        if watched
        for tick in range(begin + 1, min(end, last - 1) + 1)
    ]
    return spread(ticks, count)


def spread(items: Sequence[int], count: int) -> list[int]:
    """Up to ``count`` of ``items``, evenly spaced and ending with the last."""
    if count >= len(items):
        return list(items)
    return [items[math.ceil((i + 1) * len(items) / count) - 1] for i in range(count)]
