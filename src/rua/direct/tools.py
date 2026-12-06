"""The schema and description of the ``move`` tool, generated from the robot's spec."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Any

from rua.direct import rotation as orientation
from rua.direct.settings import MAX_OBSERVED
from rua.direct.spaces import SPACES

if TYPE_CHECKING:
    from rua.direct.settings import Settings
    from rua.direct.spaces import Dim, Part, RobotSpec, SpaceKind

NOTE = "What you see in the frames and why you chose this. One or two plain sentences, or null."
OBSERVE = "true to also see every camera at this keyframe's t, or null."

_UNITS = {"m": "m", "rad": "deg", "1": "", "m/s": "m/s", "rad/s": "deg/s"}
MEANING: dict[SpaceKind, str] = {
    "ee_abs": "the hand pose to be at at time t",
    "ee_delta": "the hand offset from its pose at the call start, not from the previous keyframe",
    "joint_abs": "the joint values to be at at time t",
    "grip": "a bare number, the closure to be at at time t, 0 open to 1 closed",
    "base_vel": "the velocity to be at at time t, ramping between keyframes, held after the last",
    "base_abs": "the base pose to be at at time t, in the odom frame",
}


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    """A strict-mode object: every property required, none extra."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def move_schema(spec: RobotSpec, settings: Settings) -> dict[str, Any]:
    """The ``move`` arguments. Parts and dimensions are optional and each also admits null.

    Null means hold, which lets a strict-mode client that forces every property required still
    leave things out. The schema checks fields and ranges. Increasing ``t`` and everything
    physical is checked after parsing.
    """
    keyframe: dict[str, Any] = {
        "type": "object",
        "properties": {part.name: _part_schema(part, settings["rotation"]) for part in spec.parts},
        "additionalProperties": False,
    }
    array: dict[str, Any] = {"type": "array", "minItems": 1, "items": keyframe}
    if settings["path_density"] == "keyframes":
        keyframe["properties"] = {
            "t": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "Seconds from the call start.",
            },
            **keyframe["properties"],
        }
        keyframe["required"] = ["t"]
        array["maxItems"] = settings["max_keyframes"]
    if settings["observe"]:
        keyframe["properties"]["observe"] = {"type": ["boolean", "null"], "description": OBSERVE}
    properties: dict[str, Any] = {"keyframes": array}
    if settings["notes"]:
        properties["note"] = {"type": ["string", "null"], "description": NOTE}
    return {
        "type": "object",
        "properties": properties,
        "required": ["keyframes"],
        "additionalProperties": False,
    }


def describe(spec: RobotSpec, settings: Settings, *, cameras: str) -> str:
    """One line per part, the frames, the keyframe rules, and an example that names every part
    type. ``cameras``, the words for where each camera is, follow the frames when the setting
    ``describe_cameras`` is on."""
    lines = [
        "Move the robot through timed keyframes, then return each part's measured state and "
        "the camera frames.",
        "",
        "Parts:",
        *part_lines(spec, settings["rotation"]),
        "",
        "Values: " + "; ".join(f"{space} is {MEANING[space]}" for space in _spaces(spec)) + ".",
        frames_text(spec, settings),
        *([cameras] if cameras and settings["describe_cameras"] else []),
        _rules(spec, settings),
        "Example: " + json.dumps(_example(spec, settings)),
    ]
    return "\n".join(lines)


def part_lines(spec: RobotSpec, rotation: str) -> list[str]:
    """One line per part: its name, space, frame, and dimensions with ranges and units. A
    part's orientation is listed in the ``rotation`` format."""
    lines = []
    for part in spec.parts:
        frame = "" if part.frame == "none" else f", {part.frame} frame"
        lines.append(f"- {part.name} ({part.space}{frame}): {_dims(part, rotation)}")
    return lines


def motion_text(spec: RobotSpec, step: str = "keyframe") -> str:
    """How parts move through each `step` and what a part or dimension left out does."""
    velocity = {part.name for part in spec.parts if SPACES[part.space].velocity}
    lines = []
    if len(velocity) < len(spec.parts):
        lines.append(
            f"A position part moves on a smooth path through every {step} and comes to rest at "
            "the last one. A position part or dimension left out or null keeps its last "
            "command, so a closed hand stays closed."
        )
    if velocity:
        names = ", ".join(sorted(velocity))
        lines.append(
            f"A velocity part ({names}) ramps linearly to each {step}'s velocity and holds its "
            f"last {step}'s velocity after the call ends, so the robot keeps moving at it until "
            "a later call changes it. The velocity is not reset between calls: to stop, command "
            f"0 in a {step}. A dimension a {step} leaves out or sets to null keeps the previous "
            f"{step}'s velocity, and a velocity part or dimension the whole call leaves out keeps "
            "the velocity it was last commanded."
        )
    return " ".join(lines)


def frames_text(spec: RobotSpec, settings: Settings) -> str:
    """The frames the spec's spaces use, how an orientation is given in the ``rotation``
    format, the gimbal lock paragraph when ``gimbal_note`` is on and the format has
    angles, and the units."""
    rotation = settings["rotation"]
    spaces = _spaces(spec)
    frames = []
    if any(SPACES[space].frame == "base" for space in spaces):
        frames.append("The base frame is ROS style, with x forward, y left and z up.")
        turning = orientation.text(spec, rotation)
        if turning:
            frames.append(turning)
            if settings["gimbal_note"] and rotation != "axes":
                frames.append(orientation.GIMBAL_LOCK)
        offset = any(p.space == "ee_delta" and p.rotation is not None for p in spec.parts)
        if offset and (rotation == "axes" or not turning):
            frames.append("Roll, pitch and yaw rotate about the fixed base axes X, then Y, then Z.")
    if "base_abs" in spaces or "base_vel" in spaces:
        frames.append("The odom frame is where the base started the episode, fixed in the world.")
    frames.append("Distances are in metres and angles in degrees.")
    return " ".join(frames)


def done_schema() -> dict[str, Any]:
    return object_schema({"reason": {"type": "string", "description": "Why you are done."}})


DONE_DESCRIPTION = (
    "Call when the task is finished or you cannot go on. Moves are refused afterwards."
)


def hindsight_schema() -> dict[str, Any]:
    return object_schema(
        {
            "difficult": {"type": "string", "description": "What was hard about the task."},
            "did_not_work": {"type": "string", "description": "What you tried that failed."},
        }
    )


HINDSIGHT_DESCRIPTION = "Report what was difficult and what did not work, once, after the task."


def bounds(part: Part, dim: Dim) -> tuple[float, float]:
    """The range a keyframe value may take, in the tool's units (degrees for angles)."""
    offsets = SPACES[part.space].offsets
    if dim.is_angle:
        if dim.wraps or offsets:
            return -180.0, 180.0
        return math.degrees(dim.low), math.degrees(dim.high)
    if offsets:
        return -(dim.high - dim.low), dim.high - dim.low
    return dim.low, dim.high


def _part_schema(part: Part, rotation: str) -> dict[str, Any]:
    if part.space == "grip":
        return {
            "type": ["number", "null"],
            "minimum": 0,
            "maximum": 1,
            "description": f"{part.space}: 0 open, 1 closed",
        }
    properties: dict[str, Any] = {}
    for dim in part.dims:
        low, high = bounds(part, dim)
        properties[dim.name] = {
            "type": ["number", "null"],
            "minimum": round(low, 6),
            "maximum": round(high, 6),
            "description": _UNITS[dim.unit],
        }
    if orientation.rotates(part):
        for name in orientation.ANGLES:
            del properties[name]
        properties.update(orientation.properties(part, rotation))
    frame = "" if part.frame == "none" else f", {part.frame} frame"
    return {
        "type": ["object", "null"],
        "properties": properties,
        "additionalProperties": False,
        "description": f"{part.space}{frame}",
    }


def _dims(part: Part, rotation: str) -> str:
    if part.space == "grip":
        return "a bare number from 0 (open) to 1 (closed)"
    arrows = rotation == "axes" and orientation.rotates(part)
    out = []
    for dim in part.dims:
        if arrows and dim.name in orientation.ANGLES:
            continue
        low, high = bounds(part, dim)
        unit = f" {_UNITS[dim.unit]}" if _UNITS[dim.unit] else ""
        out.append(f"{dim.name} [{low:.4g}, {high:.4g}]{unit}")
    if arrows:
        out.append(orientation.dims_text(part))
    return ", ".join(out)


def _spaces(spec: RobotSpec) -> list[SpaceKind]:
    return list(dict.fromkeys(part.space for part in spec.parts))


def _rules(spec: RobotSpec, settings: Settings) -> str:
    if settings["path_density"] == "keyframes":
        timing = (
            "Each keyframe has t, the seconds from the call start, above 0 and increasing, "
            "and names parts. All parts share one clock, so everything named at one t arrives "
            f"together. A call takes up to {settings['max_keyframes']} keyframes and plays at most "
            f"{settings['max_call_s']:g} s of motion."
        )
    else:
        timing = (
            "Each keyframe names parts and plays as one control step, and t is not accepted. "
            f"A call plays at most {settings['max_call_s']:g} s of motion."
        )
    rules = [timing, motion_text(spec)]
    rules.append(
        "To pause, repeat a value at a later t. A call that asks for more speed or acceleration "
        "than the robot can give is vetoed, and the reply names the least time that works."
    )
    if settings["observe"]:
        rules.append(observe_text(settings))
    if settings["notes"]:
        rules.append("Set note to what you see and why, or null.")
    return " ".join(rules)


def observe_text(settings: Settings) -> str:
    """What ``observe`` on a keyframe adds to the reply."""
    if settings["path_density"] == "keyframes":
        when = "at its t, captioned with that t"
        watch = "keyframes with only t and observe"
    else:
        when = "at its tick, captioned with its time from the call start"
        watch = "rows with only observe"
    return (
        f"Set observe to true on a keyframe to also see every camera {when}. At most "
        f"{MAX_OBSERVED} keyframes of a call may observe; a call with more is refused. To watch "
        f"without moving, give {watch}."
    )


def _example(spec: RobotSpec, settings: Settings) -> list[dict[str, Any]]:
    """Two keyframes: the first names the first part of every space, the second one dimension."""
    chosen: dict[str, Part] = {}
    for part in spec.parts:
        chosen.setdefault(part.space, part)
    timed = settings["path_density"] == "keyframes"
    first: dict[str, Any] = {"t": 2.0} if timed else {}
    first.update({part.name: _sample(part, 0) for part in chosen.values()})
    lead = next(iter(chosen.values()))
    second: dict[str, Any] = {"t": 3.0} if timed else {}
    second[lead.name] = _sample(lead, 1, only=1)
    return [first, second]


def _sample(part: Part, which: int, only: int = 2) -> Any:
    if part.space == "grip":
        return 1.0 - which
    values = {}
    for dim in part.dims[:only]:
        low, high = bounds(part, dim)
        if part.space == "base_vel":
            value = 0.0 if which else 0.25 * high
        else:
            value = low + (high - low) * (0.4 if which else 0.75)
        values[dim.name] = round(value, 2)
    return values
