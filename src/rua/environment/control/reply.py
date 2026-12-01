"""What the agent reads back after a call: one JSON text block, then the camera frames."""

from __future__ import annotations

import base64
import io
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from mcp.types import ImageContent, TextContent
from PIL import Image

from rua.environment.control.frames import spread
from rua.environment.orientation import euler_to_xyzw, xyzw_to_matrix

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from rua.environment.control.frames import Frame
    from rua.environment.control.settle import Verdict
    from rua.environment.control.spaces import Dim, Part, RobotSpec, SpaceKind

Content = list[TextContent | ImageContent]

Status = Literal["completed", "cut_short", "refused", "vetoed", "ended"]

_VALUES: dict[SpaceKind, str] = {
    "ee_abs": "pose",
    "ee_delta": "pose",
    "joint_abs": "joints",
    "grip": "grip",
    "base_vel": "vel_base",
    "base_abs": "pose_odom",
}
_PLACES = {"m": 4, "rad": 1, "1": 2, "m/s": 4, "rad/s": 1}
#: Base64 bytes of images that observed frames may fill a reply up to, well under 1 MiB.
OBSERVE_BUDGET = 768 * 1024


@dataclass(frozen=True)
class Outcome:
    """How one call ended. ``target`` is the last keyframe, absolute and flat on the spec's
    columns. ``named`` are the parts the call gave a value, which are the ones with a gap."""

    status: Status
    played_ticks: int
    seconds: float
    reason: str | None = None
    named: frozenset[str] = field(default_factory=frozenset)
    target: NDArray[np.float64] | None = None
    settle: Verdict | None = None


def render(
    outcome: Outcome,
    measured: Mapping[str, NDArray[np.float64]],
    report: Mapping[str, Mapping[str, Mapping[str, float]]],
    frames: Sequence[Frame],
    spec: RobotSpec,
    observed: Sequence[Sequence[Frame]] = (),
) -> Content:
    """The reply: a JSON body with the status and every part's measured state, then each
    camera frame after its caption, oldest first. The parts the call named carry their gap to
    the target. Readouts the report keys by a name that is not a part go under ``state``.

    ``observed`` are the moments observed keyframes asked for, each every camera at one tick.
    They are thinned evenly until the reply's images fit ``OBSERVE_BUDGET``, and the body says
    how many were left out."""
    body: dict[str, Any] = {"status": outcome.status}
    if outcome.reason is not None:
        body["reason"] = outcome.reason
    if outcome.settle is not None:
        body["settle"] = outcome.settle
    body["elapsed_s"] = round(outcome.seconds, 2)
    body["steps"] = outcome.played_ticks
    targets = {} if outcome.target is None else spec.split(outcome.target)
    parts: dict[str, Any] = {}
    for part in spec.parts:
        entry: dict[str, Any] = {} if part.frame == "none" else {"frame": part.frame}
        entry[_VALUES[part.space]] = _values(part, measured[part.name])
        entry.update(report.get(part.name, {}))
        if part.name in outcome.named and part.name in targets:
            entry["gap"] = _gap(part, targets[part.name], measured[part.name])
        parts[part.name] = entry
    body["parts"] = parts
    if state := {name: values for name, values in report.items() if name not in spec.slices}:
        body["state"] = state
    images = [(frame, _png(frame.pixels)) for frame in frames]
    moments = [[(frame, _png(frame.pixels)) for frame in moment] for moment in observed]
    shown = _fit(moments, OBSERVE_BUDGET - sum(len(data) for _, data in images))
    if len(shown) < len(moments):
        body["observed"] = (
            f"{len(shown)} of {len(moments)} observed moments shown. More would pass the "
            f"{OBSERVE_BUDGET // 1024} KiB image budget of a reply."
        )
    images += [image for i in shown for image in moments[i]]
    images.sort(key=lambda image: image[0].offset_s)
    content: Content = [TextContent(type="text", text=json.dumps(body))]
    for frame, data in images:
        content.append(TextContent(type="text", text=_caption(frame)))
        content.append(ImageContent(type="image", data=data, mime_type="image/png"))
    return content


def _fit(moments: Sequence[Sequence[tuple[Frame, str]]], budget: int) -> list[int]:
    """The most moments, evenly spread, whose images fit ``budget`` bytes."""
    sizes = [sum(len(data) for _, data in moment) for moment in moments]
    for count in range(len(moments), 0, -1):
        picked = spread(list(range(len(moments))), count)
        if sum(sizes[i] for i in picked) <= budget:
            return picked
    return []


def _caption(frame: Frame) -> str:
    if frame.call_s is not None:
        return f"camera {frame.camera} at t={frame.call_s:.2f} s of this call:"
    if frame.offset_s == 0:
        return f"camera {frame.camera}, now:"
    return f"camera {frame.camera} at {frame.offset_s:.2f} s:"


def _values(part: Part, vector: NDArray[np.float64]) -> dict[str, float] | float:
    shown = {
        dim.name: _show(dim, _wrap(float(value)) if dim.wraps else float(value))
        for dim, value in zip(part.dims, vector, strict=True)
    }
    return shown["grip"] if part.space == "grip" else shown


def _gap(
    part: Part, target: NDArray[np.float64], measured: NDArray[np.float64]
) -> dict[str, Any] | float:
    """How far each part is from its target. Always a size, never a direction."""
    miss = [
        abs(_diff(dim, goal, now))
        for dim, goal, now in zip(part.dims, target, measured, strict=True)
    ]
    if part.space == "grip":
        return round(miss[0], 2)
    if part.space == "joint_abs":
        out: dict[str, Any] = {}
        for unit, label in (("rad", "max_deg"), ("m", "max_m")):
            same = [i for i, dim in enumerate(part.dims) if dim.unit == unit]
            if same:
                out[label] = _show(part.dims[same[0]], max(miss[i] for i in same))
        spans = [
            (m / (dim.high - dim.low) if dim.high > dim.low else m)
            for m, dim in zip(miss, part.dims, strict=True)
        ]
        out["worst"] = part.dims[int(np.argmax(spans))].name
        return out
    if part.space in ("ee_abs", "ee_delta"):
        out = {}
        linear = [i for i, dim in enumerate(part.dims) if not dim.is_angle]
        if linear:
            out["pos_mm"] = round(1000 * math.hypot(*(miss[i] for i in linear)), 1)
        angles = [i for i, dim in enumerate(part.dims) if dim.is_angle]
        if angles:
            out["rot_deg"] = round(math.degrees(_rotation_gap(part, target, measured, miss)), 1)
        return out
    return {dim.name: _show(dim, m) for dim, m in zip(part.dims, miss, strict=True)}


def _rotation_gap(
    part: Part, target: NDArray[np.float64], measured: NDArray[np.float64], miss: list[float]
) -> float:
    """The angle between two orientations, or the combined angle miss when roll, pitch and
    yaw are not all there."""
    if (group := part.rotation) is None:
        return math.hypot(*(m for m, dim in zip(miss, part.dims, strict=True) if dim.is_angle))
    goal = xyzw_to_matrix(euler_to_xyzw(*(float(target[i]) for i in group)))
    now = xyzw_to_matrix(euler_to_xyzw(*(float(measured[i]) for i in group)))
    return math.acos(float(np.clip((np.trace(goal @ now.T) - 1) / 2, -1.0, 1.0)))


def _diff(dim: Dim, goal: float, now: float) -> float:
    return _wrap(float(goal - now)) if dim.wraps else float(goal - now)


def _show(dim: Dim, value: float) -> float:
    """``value`` in the tool's units, angles in degrees, rounded and never ``-0.0``."""
    shown = math.degrees(value) if dim.is_angle else value
    return round(shown, _PLACES[dim.unit]) + 0.0


def _wrap(angle: float) -> float:
    """``angle`` in (-pi, pi], so a half turn reads 180 on both sides."""
    wrapped = (angle + math.pi) % (2 * math.pi) - math.pi
    return math.pi if wrapped <= -math.pi + 1e-9 else wrapped


def _png(pixels: Any) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()
