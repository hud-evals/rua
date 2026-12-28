"""What the agent reads back after a call: one JSON text block, then the camera frames."""

from __future__ import annotations

import base64
import io
import json
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from mcp.types import ImageContent, TextContent
from PIL import Image

from rua.direct import rotation as orientation
from rua.orientation import euler_to_xyzw, xyzw_to_matrix

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from rua.direct.curve import Blocked, BlockingJoint, Veto
    from rua.direct.frames import Frame
    from rua.direct.settle import Verdict
    from rua.direct.spaces import Dim, Part, RobotSpec, SpaceKind
    from rua.telemetry.steps import RequestStatus

Content = list[TextContent | ImageContent]

_VALUES: dict[SpaceKind, str] = {
    "ee_abs": "pose",
    "ee_delta": "pose",
    "joint_abs": "joints",
    "grip": "grip",
    "base_vel": "vel_base",
    "base_abs": "pose_odom",
}
#: How far a pose may end from its target before the call counts as stopped short.
SHORT_MM = 10.0
SHORT_DEG = 3.0
_PLACES = {"m": 4, "rad": 1, "1": 2, "m/s": 4, "rad/s": 1}
#: Base64 bytes of images a reply may carry once it has observed snapshots. Our own choice: the
#: reply is one JSON body, which the MCP client reads whole, so mcp's 1 MiB cap on a streamed
#: event does not apply. It stays under the model APIs' request limits (Claude 128 MB, OpenAI
#: 512 MB) and under hud's 4 MiB telemetry batch.
REPLY_IMAGE_BUDGET = 3 * 1024 * 1024
#: Observed snapshots are JPEG at the largest of these scales that fits ``REPLY_IMAGE_BUDGET``.
SNAPSHOT_SCALES = (1.0, 0.75, 0.5, 0.35, 0.25)
SNAPSHOT_JPEG_QUALITY = 85


class _Image(NamedTuple):
    frame: Frame
    data: str
    mime: str
    size: str


@dataclass(frozen=True)
class Outcome:
    """How one call ended. ``target`` is the last keyframe, absolute and flat on the spec's
    columns. ``named`` are the parts the call gave a value, which are the ones with a gap."""

    status: RequestStatus
    played_ticks: int
    seconds: float
    reason: str | None = None
    named: frozenset[str] = field(default_factory=frozenset)
    target: NDArray[np.float64] | None = None
    settle: Verdict | None = None
    blocked: Blocked | None = None


def render(
    outcome: Outcome,
    measured: Mapping[str, NDArray[np.float64]],
    report: Mapping[str, Mapping[str, Mapping[str, float]]],
    frames: Sequence[Frame],
    spec: RobotSpec,
    observed: Sequence[Sequence[Frame]] = (),
    *,
    rotation: str,
    origins: Mapping[str, NDArray[np.float64]] | None = None,
    streams: Mapping[str, str] | None = None,
) -> Content:
    """The reply: a JSON body with the status and every part's measured state, then each
    camera frame after its caption, oldest first. The parts the call named carry their gap to
    the target. Readouts the report keys by a name that is not a part go under ``state``.

    ``observed`` are the observed keyframes' snapshots, each every camera at one tick, oldest
    first. They are JPEG, scaled down together until the reply's images fit
    ``REPLY_IMAGE_BUDGET``. When even the smallest scale does not fit, no snapshot is shown and
    the status is ``observe_failed``, with the reason.

    An ``ee_abs`` part's orientation is shown in the ``rotation`` format, the ``offsets`` format
    from each part's roll, pitch and yaw in ``origins`` at the episode's start.

    ``streams`` maps a frame's camera name to the stream key its image's ``hud/video`` stamp
    carries."""
    # Level 1 is faster but larger, so snapshots that share the reply's byte budget keep level 6.
    level = 6 if observed else 1
    images = [_Image(frame, _png(frame.pixels, level), "image/png", "") for frame in frames]
    status, reason = outcome.status, outcome.reason
    if observed:
        encoded = _encode_snapshots(observed, sum(len(image.data) for image in images))
        if encoded is None:
            times = ", ".join(f"{snapshot[0].call_s:.2f}" for snapshot in observed)
            status = "observe_failed"
            reason = (
                f"observe asked for {len(observed)} snapshots (t = {times} s) but they do not "
                f"fit the {REPLY_IMAGE_BUDGET // 1024} KiB image budget of a reply even at "
                f"{SNAPSHOT_SCALES[-1]:.0%} size, so none are shown. The call's own status was "
                f"{outcome.status}. Observe fewer keyframes."
            )
        else:
            images += encoded
    body: dict[str, Any] = {"status": status}
    if reason is not None:
        body["reason"] = reason
    if outcome.blocked is not None:
        body["blocked"] = _blocked(outcome.blocked, spec, rotation, origins or {})
    if outcome.settle is not None:
        body["settle"] = outcome.settle
    body["elapsed_s"] = round(outcome.seconds, 2)
    body["steps"] = outcome.played_ticks
    targets = {} if outcome.target is None else spec.split(outcome.target)
    parts: dict[str, Any] = {}
    for part in spec.parts:
        entry: dict[str, Any] = {} if part.frame == "none" else {"frame": part.frame}
        entry[_VALUES[part.space]] = _values(
            part, measured[part.name], rotation, (origins or {}).get(part.name)
        )
        entry.update(report.get(part.name, {}))
        if part.name in outcome.named and part.name in targets:
            entry["gap"] = _gap(part, targets[part.name], measured[part.name])
        parts[part.name] = entry
    body["parts"] = parts
    if state := {name: values for name, values in report.items() if name not in spec.slices}:
        body["state"] = state
    images.sort(key=lambda image: image.frame.offset_s)
    content: Content = [TextContent(type="text", text=json.dumps(body))]
    for image in images:
        content.append(TextContent(type="text", text=_caption(image.frame, image.size)))
        camera = (streams or {}).get(image.frame.camera, image.frame.camera)
        stamp = {"camera": camera, "t": image.frame.t}
        content.append(
            ImageContent(
                type="image", data=image.data, mime_type=image.mime, meta={"hud/video": stamp}
            )
        )
    return content


def ends_short(
    outcome: Outcome, measured: Mapping[str, NDArray[np.float64]], spec: RobotSpec
) -> bool:
    """Whether a pose part the call named ended farther from its target than ``SHORT_MM`` or
    ``SHORT_DEG``."""
    if outcome.target is None:
        return False
    targets = spec.split(outcome.target)
    for part in spec.parts:
        if part.name in outcome.named and part.space in ("ee_abs", "ee_delta"):
            gap = _gap(part, targets[part.name], measured[part.name])
            assert isinstance(gap, dict)
            if gap.get("pos_mm", 0.0) > SHORT_MM or gap.get("rot_deg", 0.0) > SHORT_DEG:
                return True
    return False


def veto_reason(
    veto: Veto,
    spec: RobotSpec,
    rotation: str,
    origins: Mapping[str, NDArray[np.float64]] | None = None,
) -> str:
    """What the agent reads for ``veto``. A blocked veto says where the hand gets to, in the
    ``rotation`` format, and how far short that is."""
    blocked = veto.blocked
    if blocked is None:
        return veto.reason
    part = _part(blocked, spec)
    shown = _values(part, blocked.reached, rotation, (origins or {}).get(part.name))
    if not isinstance(shown, dict):
        shown = {part.dims[0].name: shown}
    pose = ", ".join(f"{name}={value}" for name, value in shown.items())
    mm, rad = _shortfall(part, blocked)
    short = [
        text
        for text in (
            None if mm is None else f"{mm:.0f} mm",
            None if rad is None else f"{math.degrees(rad):.1f}°",
        )
        if text is not None
    ]
    return blocked.reason(f"{pose}, {' and '.join(short)} short" if short else pose)


def _part(blocked: Blocked, spec: RobotSpec) -> Part:
    part = next((part for part in spec.parts if part.name == blocked.part), None)
    if part is None:
        raise ValueError(
            f"a veto names the part {blocked.part!r}, the robot's parts are "
            f"{[part.name for part in spec.parts]}"
        )
    return part


def _shortfall(part: Part, blocked: Blocked) -> tuple[float | None, float | None]:
    """How far ``blocked.reached`` is from the target: millimetres of position and radians of
    orientation, each None for a part without that kind of dimension."""
    miss = [
        _diff(dim, goal, now)
        for dim, goal, now in zip(part.dims, blocked.target, blocked.reached, strict=True)
    ]
    linear = [m for m, dim in zip(miss, part.dims, strict=True) if dim.unit == "m"]
    mm = 1000 * math.hypot(*linear) if linear else None
    rad = (
        _rotation_gap(part, blocked.target, blocked.reached, [abs(m) for m in miss])
        if orientation.rotates(part)
        else None
    )
    return mm, rad


def _blocked(
    blocked: Blocked, spec: RobotSpec, rotation: str, origins: Mapping[str, NDArray[np.float64]]
) -> dict[str, Any]:
    """The veto's structured cause: where on the path, the joint at its limit, the signed miss of
    each linear dimension, the orientation miss as an angle, and the pose reached."""
    part = _part(blocked, spec)
    out: dict[str, Any] = {
        "kind": blocked.kind,
        "part": blocked.part,
        "keyframe": blocked.keyframe,
        "t": round(blocked.t, 2),
    }
    if blocked.joint is not None:
        out["joint"] = _joint(blocked.joint)
    miss = [
        _diff(dim, goal, now)
        for dim, goal, now in zip(part.dims, blocked.target, blocked.reached, strict=True)
    ]
    out["miss"] = {
        dim.name: _show(dim, value)
        for dim, value in zip(part.dims, miss, strict=True)
        if not (orientation.rotates(part) and dim.name in orientation.ANGLES)
    }
    if orientation.rotates(part):
        _, rad = _shortfall(part, blocked)
        assert rad is not None
        out["miss"]["rot_deg"] = round(math.degrees(rad), 1)
    out["reached"] = _values(part, blocked.reached, rotation, origins.get(part.name))
    return out


def _joint(joint: BlockingJoint) -> dict[str, Any]:
    angle = joint.unit == "rad"
    places = _PLACES[joint.unit]
    return {
        "name": joint.name,
        "at": round(math.degrees(joint.value) if angle else joint.value, places) + 0.0,
        "limit": round(math.degrees(joint.limit) if angle else joint.limit, places) + 0.0,
        "unit": "deg" if angle else "m",
    }


def _encode_snapshots(snapshots: Sequence[Sequence[Frame]], spent: int) -> list[_Image] | None:
    """Every snapshot frame as JPEG at the largest scale that keeps the reply's images, with
    ``spent`` base64 bytes already in it, within ``REPLY_IMAGE_BUDGET``. None when none fits."""
    for scale in SNAPSHOT_SCALES:
        encoded = [_jpeg(frame, scale) for snapshot in snapshots for frame in snapshot]
        if spent + sum(len(image.data) for image in encoded) <= REPLY_IMAGE_BUDGET:
            return encoded
    return None


def _jpeg(frame: Frame, scale: float) -> _Image:
    picture = Image.fromarray(np.asarray(frame.pixels, dtype=np.uint8))
    size = ""
    if scale < 1.0:
        width, height = round(picture.width * scale), round(picture.height * scale)
        picture = picture.resize((width, height), Image.Resampling.LANCZOS)
        size = f"{width}x{height}"
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=SNAPSHOT_JPEG_QUALITY)
    return _Image(frame, base64.b64encode(buffer.getvalue()).decode(), "image/jpeg", size)


def _caption(frame: Frame, size: str = "") -> str:
    if frame.call_s is not None:
        now = ", now" if frame.offset_s == 0 else ""
        scaled = f", scaled to {size}" if size else ""
        return f"camera {frame.camera} at t={frame.call_s:.2f} s of this call{now}{scaled}:"
    if frame.offset_s == 0:
        return f"camera {frame.camera}, now:"
    return f"camera {frame.camera} at {frame.offset_s:.2f} s:"


def _values(
    part: Part, vector: NDArray[np.float64], fmt: str, origin: NDArray[np.float64] | None
) -> dict[str, Any] | float:
    turns = orientation.rotates(part)
    shown: dict[str, Any] = {}
    for dim, value in zip(part.dims, vector, strict=True):
        if not (turns and dim.name in orientation.ANGLES):
            shown[dim.name] = _show(dim, _wrap(float(value)) if dim.wraps else float(value))
    if turns:
        rows = part.rotation
        assert rows is not None
        shown.update(orientation.show(part, fmt, vector[list(rows)], origin))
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
            if out["pos_mm"] > SHORT_MM:
                out["most_along"] = part.dims[max(linear, key=miss.__getitem__)].name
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


def _png(pixels: Any, level: int) -> str:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(
        buffer, format="PNG", compress_level=level
    )
    return base64.b64encode(buffer.getvalue()).decode()
