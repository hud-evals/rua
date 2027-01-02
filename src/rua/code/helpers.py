"""Names every cell starts with besides ``robot``, which a script gets from ``import rua``:
``show``, and ``segment`` and ``track`` when their model service is configured.

The kernel loads this file as a top-level module, so it names only the standard library, numpy
and Pillow. A service helper opens no connection: it sends a request to the control through the
``call`` it is given, which is ``robot``'s own channel.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path


class Shower:
    """``show(img)``: save an image to ``images/NNN.png`` and put it in the cell's reply, or in a
    script print its path as the reply would."""

    def __init__(self, workspace: Path, limit: int, *, script: bool = False) -> None:
        self.folder = workspace / "images"
        self.folder.mkdir(exist_ok=True)
        self.limit = limit
        self.script = script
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
        name = self._claim()
        Image.fromarray(pixels).save(self.folder.parent / name)
        if self.script:
            sys.stdout.write(f"image {name}" + (f": {caption}" if caption else "") + "\n")
        elif len(self.shown) < self.limit:
            self.shown.append({"path": name, "caption": caption or ""})
        else:
            self.unshown.append(name)
        return name

    def _claim(self) -> str:
        """The next free ``images/NNN.png``, created empty so another process cannot take it."""
        while True:
            self.saved += 1
            name = f"images/{self.saved:03d}.png"
            try:
                (self.folder.parent / name).open("xb").close()
            except FileExistsError:
                continue
            return name

    def __repr__(self) -> str:
        return "<show(image, caption=None)>"


def served(
    call: Callable[..., Any],
    enabled: Sequence[str],
    workspace: Path,
    max_images: int,
    *,
    script: bool = False,
) -> dict[str, Any]:
    """``show``, and ``segment`` and ``track`` when the control serves them, sending their
    requests through ``call``."""
    found: dict[str, Any] = {"show": Shower(workspace, max_images, script=script)}
    if "segment" in enabled:
        found["segment"] = Segment(call)
    if "track" in enabled:
        found["track"] = Track(call)
    return found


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


def _rgb(image: Any) -> np.ndarray:
    """An image for a model: height x width x 3 uint8. Grey is repeated and alpha is dropped."""
    pixels = _pixels(image)
    if pixels.ndim == 2:
        pixels = np.repeat(pixels[:, :, None], 3, axis=2)
    return np.ascontiguousarray(pixels[:, :, :3])


@dataclass(frozen=True)
class Segments:
    """What ``segment`` found: one entry per object, in the order the service ranks them.

    ``masks`` is ``(n, height, width)`` bool, ``boxes`` is ``(n, 4)`` pixels ``x0, y0, x1, y1``,
    ``scores`` is ``(n,)`` and ``labels`` has one string per object.
    """

    masks: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    labels: list[str]

    def __len__(self) -> int:
        return len(self.scores)


@dataclass(frozen=True)
class Tracks:
    """What ``track`` followed: ``tracks`` is ``(frames, points, 2)`` pixels ``x, y`` and
    ``visible`` is ``(frames, points)`` bool. A point's track holds a guess where it is not
    visible."""

    tracks: np.ndarray
    visible: np.ndarray


class Segment:
    """``segment(image, text=None, points=None, box=None)``: find objects in an image."""

    def __init__(self, call: Callable[..., Any]) -> None:
        self._call = call

    def __call__(
        self,
        image: Any,
        text: str | None = None,
        points: Sequence[Sequence[float]] | np.ndarray | None = None,
        box: Sequence[float] | np.ndarray | None = None,
        point_labels: Sequence[int] | None = None,
    ) -> Segments:
        """Masks, boxes and scores for the objects that ``text`` names, that contain the pixel
        ``points`` (``[x, y]`` each, with ``point_labels`` of 1 on the object and 0 off it), or
        that lie in ``box`` (``[x0, y0, x1, y1]``). Give exactly one of the three. ``image`` is
        an array, a PIL image or a ``robot.Camera``. Raises ``robot.ServiceError`` when the
        service does not answer."""
        given = [
            name
            for name, value in (("text", text), ("points", points), ("box", box))
            if value is not None
        ]
        if len(given) != 1:
            raise ValueError(f"give exactly one of text, points and box, not {given or 'none'}")
        if text is not None and not (isinstance(text, str) and text.strip()):
            raise ValueError("text must be a non-empty string")
        args: dict[str, Any] = {"image": _rgb(image), "text": text}
        if points is not None:
            array = np.asarray(points, dtype=np.float64)
            if array.ndim != 2 or array.shape[1] != 2 or not len(array):
                raise ValueError("points is a list of [x, y] pixels")
            labels = [1] * len(array) if point_labels is None else [int(v) for v in point_labels]
            if len(labels) != len(array) or any(v not in (0, 1) for v in labels):
                raise ValueError("point_labels has one 1 or 0 per point")
            args["points"], args["point_labels"] = array, labels
        elif point_labels is not None:
            raise ValueError("point_labels goes with points")
        if box is not None:
            corners = np.asarray(box, dtype=np.float64)
            if corners.shape != (4,):
                raise ValueError("box is [x0, y0, x1, y1] in pixels")
            args["box"] = corners
        return Segments(**self._call("segment", **args))

    def __repr__(self) -> str:
        return "<segment(image, text=None, points=None, box=None)>"


class Track:
    """``track(frames, points, query_frame=0)``: follow points through frames."""

    def __init__(self, call: Callable[..., Any]) -> None:
        self._call = call

    def __call__(
        self,
        frames: Sequence[Any],
        points: Sequence[Sequence[float]] | np.ndarray,
        query_frame: int = 0,
    ) -> Tracks:
        """Where each of ``points`` (``[x, y]`` pixels in frame ``query_frame``) is in every one
        of ``frames``. ``frames`` are the same camera's images in time order, each an array, a PIL
        image or a ``robot.Camera``. Raises ``robot.ServiceError`` when the service does not
        answer."""
        images = [_rgb(frame) for frame in frames]
        if len(images) < 2:
            raise ValueError("track needs at least two frames")
        if len({image.shape for image in images}) != 1:
            raise ValueError("every frame must have the same size")
        array = np.asarray(points, dtype=np.float64)
        if array.ndim != 2 or array.shape[1] != 2 or not len(array):
            raise ValueError("points is a list of [x, y] pixels")
        if not 0 <= query_frame < len(images):
            raise ValueError(f"query_frame must be one of the {len(images)} frames")
        return Tracks(
            **self._call(
                "track", frames=np.stack(images), points=array, query_frame=int(query_frame)
            )
        )

    def __repr__(self) -> str:
        return "<track(frames, points, query_frame=0)>"
