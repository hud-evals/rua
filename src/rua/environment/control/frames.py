"""Camera frames a reply carries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class Frame:
    """One camera image. ``offset_s`` is 0.0 for now and negative for the past."""

    camera: str
    offset_s: float
    pixels: NDArray[np.uint8]
