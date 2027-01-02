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

NOTE = "What you see in the images and why you chose this. One or two plain sentences."
OBSERVE = "true to also see every camera at this keyframe's t, or null."
REAL_TIME = (
    "Time keeps running while you think, and the robot holds its last command until your next move."
)

_UNITS = {"m": "m", "rad": "deg", "1": "", "m/s": "m/s", "rad/s": "deg/s"}
TAKES: dict[SpaceKind, str] = {
    "ee_abs": "the pose the hand should reach, in the base frame described below. Positions are "
    "absolute, not steps from where the hand is now.",
    "ee_delta": "how far the hand should move from where it was when the call started, in the "
    "base frame described below.",
    "joint_abs": "the value each joint should reach.",
    "grip": "how closed the jaws should be, from 0 open to 1 closed.",
    "base_vel": "the speed the base should move at, kept after the call ends.",
    "base_abs": "the base pose to reach, in the odom frame.",
}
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
                "description": "Seconds from the call start at which this keyframe's values are "
                "reached.",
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


def describe(spec: RobotSpec, settings: Settings, *, cameras: str, real_time: bool = False) -> str:
    """What each space moves, the frames, how the path is computed, the keyframe rules, and an
    example that names every part type. ``cameras``, the words for where each camera is, follow
    the parts when the setting ``describe_cameras`` is on. ``real_time`` adds that time runs on
    between moves."""
    motion = (
        path_text(spec) if settings["path_density"] == "keyframes" else motion_text(spec, "row")
    )
    lines = [
        "Move the robot through timed keyframes, then reply with where every part is and "
        f"{reply_images(settings)}.",
        "",
        "What moves",
        *moves_lines(spec),
        *([cameras] if cameras and settings["describe_cameras"] else []),
        frames_text(spec, settings),
        *(["", "How the motion is computed", motion] if motion else []),
        "",
        "Rules",
        _rules(spec, settings),
        *([REAL_TIME] if real_time else []),
        *(["Set note to what you see and why you chose this move."] if settings["notes"] else []),
        *(["A video clip of the move follows its reply."] if settings["video_native"] else []),
        *_example_lines(spec, settings),
    ]
    return "\n".join(lines)


def reply_images(settings: Settings) -> str:
    """The camera images a reply carries."""
    if len(settings["frame_history"]) == 1:
        return "one image from each camera"
    return "images from each camera at several recent moments, oldest first and ending with now"


def space_groups(spec: RobotSpec) -> dict[SpaceKind, list[str]]:
    """The names of the parts of each space, in part order."""
    groups: dict[SpaceKind, list[str]] = {}
    for part in spec.parts:
        groups.setdefault(part.space, []).append(part.name)
    return groups


def moves_lines(spec: RobotSpec) -> list[str]:
    """One line per space: the parts in it and what their numbers mean."""
    lines = []
    for space, names in space_groups(spec).items():
        line = f"- {', '.join(names)}: {TAKES[space]}"
        if space == "grip":
            line += (
                " A grip's gap is how far its jaws ended from the target: jaws closing on an "
                "object stop short of closed, so a gap well above 0 after closing means it holds "
                "something, and 0 means it closed on nothing. A full open or close takes some "
                "time, so check the gap after it."
            )
        lines.append(line)
    return lines


def path_text(spec: RobotSpec) -> str:
    """How a part moves through the keyframes of a call and ends it."""
    velocity = {part.name for part in spec.parts if SPACES[part.space].velocity}
    sentences = []
    if len(velocity) < len(spec.parts) and any(part.rotation for part in spec.parts):
        sentences.append("A rotation turns along the shortest arc between keyframes.")
    if velocity:
        sentences.append(_velocity_text(velocity, "keyframe"))
    if "grip" in space_groups(spec):
        sentences.append(
            "A grip is commanded at the keyframe times too, but its jaws move at their own rate, "
            "so a close or open can still be finishing when a call ends and the next call "
            "carries on."
        )
    return " ".join(sentences)


def example_text(spec: RobotSpec, settings: Settings) -> str:
    """The first keyframe of the example in words: the call it is, and what it asks for."""
    first = _example(spec, settings)[0]
    asks = []
    for name, value in first.items():
        if name == "t":
            continue
        if isinstance(value, dict):
            reach = " and ".join(f"{dim} = {number:g}" for dim, number in value.items())
        else:
            reach = f"{value:g}"
        asks.append(f"{name} at {reach}")
    put = " and ".join(asks)
    return (
        f"For example, {json.dumps(first)} puts {put} when {first['t']:g} s of the call have "
        "passed."
    )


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
            f"A position part moves in a straight line at a steady speed from each {step} to the "
            "next and comes to rest at the last one. A position part or dimension left out or "
            "null keeps its last command, so a closed hand stays closed."
        )
    if velocity:
        lines.append(_velocity_text(velocity, step))
    return " ".join(lines)


def _velocity_text(velocity: set[str], step: str) -> str:
    names = ", ".join(sorted(velocity))
    return (
        f"A velocity part ({names}) ramps linearly to each {step}'s velocity and holds its "
        f"last {step}'s velocity after the call ends, so the robot keeps moving at it until "
        "a later call changes it. The velocity is not reset between calls: to stop, command "
        f"0 in a {step}. A dimension a {step} leaves out or sets to null keeps the previous "
        f"{step}'s velocity, and a velocity part or dimension the whole call leaves out keeps "
        "the velocity it was last commanded."
    )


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
    return object_schema(
        {"reason": {"type": "string", "description": "What the images show is done."}}
    )


DONE_DESCRIPTION = (
    "End the episode. Call it once fresh images show every part of the task done. No move is "
    "accepted afterwards."
)


def tries_text(tries: int) -> str:
    """The overview's paragraph on tries, for an episode with more than one."""
    return (
        f"You get {tries} tries. `reset` ends the try in progress, gives its score from "
        "0 to 1 and how many tries are left, and puts the scene back as it was at the start for "
        "the next one. Your final score is the score of the try in progress when the episode ends."
    )


def reset_description(tries: int) -> str:
    return (
        f"End the try in progress and grade it. You get {tries} tries. The reply gives the try's "
        "score, from 0 to 1, and how many tries are left. If any are left, the scene is reset to "
        "how the episode started and the reply shows it. After the last try nothing more moves. "
        "Your final score is the score of the try in progress when the episode ends."
    )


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
        return "0 (open) to 1 (closed)"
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
        rules = [
            "t is above 0 and increases. A call takes up to "
            f"{settings['max_keyframes']} keyframes and at most {settings['max_call_s']:g} s of "
            "motion. A part or dimension left out or null keeps its last command, and a keyframe "
            "that names nothing holds every position part still."
        ]
    else:
        rules = [
            "Each keyframe names parts and plays as one control step, and t is not accepted. "
            f"A call plays at most {settings['max_call_s']:g} s of motion. A part or dimension "
            "left out or null keeps its last command."
        ]
    rules.append(
        "A call that moves a part faster than the robot can follow is vetoed and moves nothing; "
        "the reply gives the least time that works."
    )
    if settings["observe"]:
        rules.append(observe_text(settings))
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


def _example_lines(spec: RobotSpec, settings: Settings) -> list[str]:
    keyframes = _example(spec, settings)
    label = (
        "Example, arriving, closing once there, then moving a part on:"
        if "grip" in space_groups(spec)
        else "Example:"
    )
    return [label, json.dumps(keyframes)]


def _example(spec: RobotSpec, settings: Settings) -> list[dict[str, Any]]:
    """The first part of every space arrives in one keyframe, a grip closes in the next, and a
    last keyframe moves one dimension of the first part on, or opens a grip with nothing else."""
    chosen: dict[str, Part] = {}
    for part in spec.parts:
        chosen.setdefault(part.space, part)
    grip = chosen.pop("grip", None)
    stamp = iter((2.0, 3.0, 4.0))

    def keyframe(values: dict[str, Any]) -> dict[str, Any]:
        return {"t": next(stamp), **values} if settings["path_density"] == "keyframes" else values

    keyframes = []
    if chosen:
        keyframes.append(keyframe({part.name: _sample(part, 0) for part in chosen.values()}))
    if grip is not None:
        keyframes.append(keyframe({grip.name: 1.0}))
    if chosen:
        lead = next(iter(chosen.values()))
        keyframes.append(keyframe({lead.name: _sample(lead, 1, only=1)}))
    else:
        assert grip is not None
        keyframes.append(keyframe({grip.name: 0.0}))
    return keyframes


def _sample(part: Part, which: int, only: int = 2) -> dict[str, float]:
    values = {}
    for dim in part.dims[:only]:
        low, high = bounds(part, dim)
        if dim.is_angle:
            low, high = max(low, -180.0), min(high, 180.0)
        if part.space == "base_vel":
            value = 0.0 if which else 0.25 * high
        else:
            value = low + (high - low) * (0.4 if which else 0.75)
        values[dim.name] = round(value, 2)
    return values
