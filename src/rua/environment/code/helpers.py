"""Names every cell starts with besides ``robot``. Core has ``show``.

The kernel loads this file as a top-level module, so it names only the standard library, numpy
and Pillow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from pathlib import Path


class Shower:
    """``show(img)``: save an image to ``images/NNN.png`` and put it in the cell's reply."""

    def __init__(self, workspace: Path, limit: int) -> None:
        self.folder = workspace / "images"
        self.folder.mkdir(exist_ok=True)
        self.limit = limit
        self.saved = max(
            (int(p.stem) for p in self.folder.glob("[0-9]*.png") if p.stem.isdigit()), default=0
        )
        self.shown: list[dict[str, str]] = []
        self.unshown: list[str] = []

    def begin(self) -> None:
        self.shown, self.unshown = [], []

    def __call__(self, image: Any, caption: str | None = None) -> str:
        """Save ``image`` and return its path. It is attached to the reply unless the cell has
        already shown ``max_images_per_cell`` images.

        ``image`` is an array of height x width (grey) or height x width x 3 or 4, a PIL image,
        or a ``robot.Camera``. Floats are read as 0 to 1, booleans as a mask.
        """
        pixels = _pixels(image)
        self.saved += 1
        name = f"images/{self.saved:03d}.png"
        Image.fromarray(pixels).save(self.folder.parent / name)
        if len(self.shown) < self.limit:
            self.shown.append({"path": name, "caption": caption or ""})
        else:
            self.unshown.append(name)
        return name

    def __repr__(self) -> str:
        return "<show(image, caption=None)>"


def _pixels(image: Any) -> np.ndarray:
    image = getattr(image, "rgb", image)
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    array = np.asarray(image)
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    elif array.dtype.kind == "f":
        array = (np.clip(array, 0.0, 1.0) * 255).round().astype(np.uint8)
    elif array.dtype != np.uint8:
        raise ValueError(f"an image is uint8, float or bool, not {array.dtype}")
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] not in (1, 3, 4)):
        raise ValueError(
            f"an image is height x width x 3, height x width or x 4, not {array.shape}"
        )
    return array[:, :, 0] if array.ndim == 3 and array.shape[2] == 1 else array
