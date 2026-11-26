"""What a motion call's reply says: a structured ``MoveReport`` and its text.

Every reply states the time played, the labelled state, the measured pose, the
commanded target, the signed offset per dimension and, for a target, a verdict with
the remaining gaps, largest first. An env adds its own lines with ``report_hook``.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from mcp.types import ImageContent, TextContent
from PIL import Image

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from numpy.typing import NDArray

    from rua.environment.control.dimensions import Gap

Content = list[TextContent | ImageContent]

# How a verdict states each quantity's distance: (scale, unit, decimals).
_UNITS = {
    "position": (1e3, "mm", 2),
    "rotation": (1.0, "rad", 5),
    "joint": (1.0, "rad", 5),
    "grip": (1.0, "", 4),
}


@dataclass(frozen=True)
class MoveReport:
    """One call's outcome, as its reply states it.

    ``pose`` and ``commanded`` are by tool dimension (rotations as wrapped euler angles);
    ``states`` holds every labelled observation vector. ``offsets`` are ``(label, value,
    unit)``, signed ``pose - target`` (a rotation's angle to it). ``gaps`` are the named
    dimensions' remaining distances, largest first relative to their tolerances.
    """

    tool: str
    data: Mapping[str, Any]
    played: int
    rate: float
    terminated: bool
    seconds_left: float | None = None
    states: dict[str, dict[str, float]] = field(default_factory=dict)
    pose: dict[str, float] | None = None
    commanded: dict[str, float] | None = None
    offsets: list[tuple[str, float, str]] | None = None
    fingers: dict[str, float] | None = None
    verdict: str | None = None
    gaps: list[Gap] = field(default_factory=list)


def text(report: MoveReport, extra: Iterable[str] = ()) -> str:
    """The reply's text block; ``extra`` lines go after the verdict, before the episode lines."""
    # Keep this opening line: the trace viewer reads it to place each call on the video.
    opening = f"Played {report.played} steps ({report.played / report.rate:.1f} s)."
    if report.seconds_left is not None:
        opening += f" Time remaining: {report.seconds_left:.1f} s."
    lines = [opening]
    lines += [f"{key}: {labeled(values.items())}" for key, values in report.states.items()]
    if report.pose is not None:
        lines.append("pose: " + labeled(report.pose.items()))
    if report.commanded is not None:
        lines.append("commanded: " + labeled(report.commanded.items()))
    if report.offsets is not None:
        lines.append(
            "off: "
            + ", ".join(
                f"{label}={decimal(value)}{' ' + unit if unit else ''}"
                for label, value, unit in report.offsets
            )
        )
    if report.fingers is not None:
        lines.append("fingers: " + labeled(report.fingers.items()))
    if report.verdict is not None:
        lines.append(
            f"{report.verdict} Remaining offsets: {', '.join(offset(gap) for gap in report.gaps)}."
        )
    lines += list(extra)
    if report.seconds_left == 0:
        lines.append("The time limit is reached.")
    if report.terminated:
        lines.append("The episode has ended; stop calling tools.")
    return "\n".join(lines)


def content(report: MoveReport, cameras: Iterable[str], extra: Iterable[str] = ()) -> Content:
    """The reply: its text, then each camera's frame."""
    blocks: Content = [TextContent(type="text", text=text(report, extra))]
    for camera in cameras:
        blocks.append(TextContent(type="text", text=f"camera {camera}:"))
        blocks.append(
            ImageContent(type="image", data=png(report.data[camera]), mime_type="image/png")
        )
    return blocks


def offset(gap: Gap) -> str:
    scale, unit, decimals = _UNITS[gap.quantity]
    return f"{round(gap.distance * scale, decimals):.4g}{' ' + unit if unit else ''} on {gap.label}"


def labeled(pairs: Iterable[tuple[str, Any]]) -> str:
    return ", ".join(f"{name}={decimal(float(value))}" for name, value in pairs)


def decimal(value: float) -> str:
    """Four decimals, unsigned when the value rounds to zero, so ``-0.0000`` never shows."""
    return f"{round(value, 4) + 0.0:.4f}"


def png(frame: NDArray[Any]) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(frame, dtype=np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()
