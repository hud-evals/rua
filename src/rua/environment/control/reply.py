"""What the agent reads back after a call: one text block, then the camera frames."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from mcp.types import ImageContent, TextContent
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from rua.environment.control.frames import Frame
    from rua.environment.control.settle import Verdict
    from rua.environment.control.spaces import Space, SpaceName, ToolName

Content = list[TextContent | ImageContent]

# Base64 bytes of all images in one reply. The client rejects an SSE event over 1 MiB (mcp 2.3.0,
# fastmcp 4.2), so this leaves room for the text and the JSON-RPC envelope.
IMAGE_BUDGET_BYTES = 768 * 1024
_JPEG_QUALITY = 85
_SHRINK = 0.85
_MIN_SCALE = 0.1

Status = Literal["played", "cut_short", "refused", "vetoed", "done"]

_SETTLE = {
    "arrived": "At the target.",
    "short": "Stopped short; the arm is at rest.",
    "timeout": "Settle timed out.",
}


@dataclass(frozen=True)
class Outcome:
    """How one call ended. ``target`` is the last keyframe, absolute, in the call's space."""

    status: Status
    played_ticks: int
    seconds: float
    reason: str | None = None
    tool: ToolName | None = None
    space: SpaceName | None = None
    target: NDArray[np.float64] | None = None
    limit_s: float | None = None
    settle: Verdict | None = None


def render(
    outcome: Outcome,
    measured: Mapping[SpaceName, NDArray[np.float64]],
    frames: Sequence[Frame],
    spaces: Mapping[SpaceName, Space],
) -> Content:
    """The reply. The trace viewer reads its first line, ``Played N steps (X s).``"""
    lines = [f"Played {outcome.played_ticks} steps ({outcome.seconds:.1f} s)."]
    if outcome.status == "cut_short":
        lines.append(f"Cut short at {outcome.limit_s:.1f} s.")
    elif outcome.status == "refused":
        lines.append(f"Refused: {outcome.reason}")
    elif outcome.status == "vetoed":
        lines.append(f"Vetoed: {outcome.reason}")
    if outcome.settle is not None:
        lines.append(_SETTLE[outcome.settle])
    for name, space in spaces.items():
        lines.append(f"{name}: {_pose(space, measured[name])}")
    if outcome.target is not None and outcome.space is not None:
        space = spaces[outcome.space]
        lines.append(f"target ({outcome.tool}): {_pose(space, outcome.target)}")
        lines.append(f"gap: {_gap(space, outcome.target, measured[outcome.space])}")
    content: Content = [TextContent(type="text", text="\n".join(lines))]
    images = _encode(frames)
    for frame, (data, mime_type) in zip(frames, images, strict=True):
        content.append(TextContent(type="text", text=_caption(frame)))
        content.append(ImageContent(type="image", data=data, mime_type=mime_type))
    return content


def _caption(frame: Frame) -> str:
    if frame.offset_s == 0:
        return f"camera {frame.camera}, now:"
    return f"camera {frame.camera} at {frame.offset_s:.2f} s:"


def _pose(space: Space, vector: NDArray[np.float64]) -> str:
    parts = []
    for dim, value in zip(space.dims, vector, strict=True):
        if dim.is_angle:
            shown = _signed(math.degrees(_wrap(float(value))), 1)
        else:
            shown = _signed(float(value), 2 if dim.unit == "1" else 4)
        parts.append(f"{dim.name}={shown}")
    return " ".join(parts)


def _gap(space: Space, target: NDArray[np.float64], measured: NDArray[np.float64]) -> str:
    parts = []
    for dim, goal, now in zip(space.dims, target, measured, strict=True):
        if dim.is_angle:
            shown = _signed(math.degrees(_wrap(float(goal - now))), 1)
        else:
            shown = _signed(float(goal - now), 2 if dim.unit == "1" else 4)
        parts.append(f"{dim.name}={shown}")
    return " ".join(parts)


def _signed(value: float, places: int) -> str:
    """Fixed decimals, never ``-0.0000``."""
    return f"{round(value, places) + 0.0:.{places}f}"


def _wrap(angle: float) -> float:
    """``angle`` in (-pi, pi], so a half turn reads 180 on both sides."""
    wrapped = (angle + math.pi) % (2 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi + 1e-9 else wrapped


def _png(pixels: Any) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _jpeg(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=_JPEG_QUALITY)
    return base64.b64encode(buffer.getvalue()).decode()


def _encode(frames: Sequence[Frame], budget: int = IMAGE_BUDGET_BYTES) -> list[tuple[str, str]]:
    """``(base64, mime type)`` per frame, every frame kept, in order.

    Lossless PNG while the frames fit ``budget`` together. Past it, JPEG at full size, then JPEG
    shrunk by one factor for all frames (so cameras stay comparable) until they fit; the MCP
    client drops any event over 1 MiB, and a reply is one event.
    """
    if not frames:
        return []
    pngs = [(_png(f.pixels), "image/png") for f in frames]
    if sum(len(data) for data, _ in pngs) <= budget:
        return pngs
    sources = [Image.fromarray(np.asarray(f.pixels, dtype=np.uint8)).convert("RGB") for f in frames]
    scale = 1.0
    while True:
        shown = [_scaled(image, scale) for image in sources]
        jpegs = [(_jpeg(image), "image/jpeg") for image in shown]
        if sum(len(data) for data, _ in jpegs) <= budget or scale <= _MIN_SCALE:
            return jpegs
        scale *= _SHRINK


def _scaled(image: Image.Image, scale: float) -> Image.Image:
    if scale >= 1.0:
        return image
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)
