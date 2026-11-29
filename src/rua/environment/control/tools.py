"""The schema and description of each tool, generated from the spaces a robot serves."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from rua.environment.control.spaces import TOOLS

if TYPE_CHECKING:
    from rua.environment.control.settings import Settings
    from rua.environment.control.spaces import Dim, Space, ToolName

NOTE = "What you see in the frames and why you chose this. One or two plain sentences, or null."


def object_schema(properties: dict[str, Any]) -> dict[str, Any]:
    """A strict-mode object: every property required, none extra."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def motion_schema(tool: ToolName, space: Space, settings: Settings) -> dict[str, Any]:
    keyframe: dict[str, Any] = {}
    if settings.path_density == "keyframes":
        keyframe["t"] = {"type": ["number", "null"], "description": "Seconds from the call start."}
    offsets = TOOLS[tool][1]
    for dim in space.dims:
        keyframe[dim.name] = {
            "type": ["number", "null"],
            "description": _range(dim, offsets),
        }
    properties: dict[str, Any] = {"waypoints": {"type": "array", "items": object_schema(keyframe)}}
    if settings.notes:
        properties["note"] = {"type": ["string", "null"], "description": NOTE}
    return object_schema(properties)


def describe(tool: ToolName, space: Space, settings: Settings) -> str:
    offsets = TOOLS[tool][1]
    if tool == "move_joints":
        what = "Move the arm through timed keyframes to absolute joint angles"
    elif offsets:
        what = "Move the hand through timed keyframes by offsets from its pose at the call start"
    else:
        what = "Move the hand through timed keyframes to absolute poses"
    sentences = [f"{what}, then return the measured pose and the camera frames."]
    sentences.append(_units(space))
    if any(dim.name == "roll" for dim in space.dims):
        sentences.append(
            "The frame is the robot base frame, ROS style, with x forward, y left and z up. "
            "Roll, pitch and yaw rotate about the fixed base axes X, then Y, then Z."
        )
    ranges = ", ".join(f"{dim.name} {_range(dim, offsets)}" for dim in space.dims)
    sentences.append(f"Ranges: {ranges}.")
    if offsets:
        sentences.append(
            "Every offset is from the pose at the call start, not from the previous keyframe. "
            "Null means no offset."
        )
    if settings.path_density == "keyframes":
        sentences.append(
            "Each keyframe's t is the seconds from the call start, above 0, and must increase. "
            "To pause, repeat a pose at a later t. A null t takes a safe default step. "
            f"A call takes up to {settings.max_keyframes} keyframes and plays at most "
            f"{settings.max_call_s:g} s of motion."
        )
    else:
        sentences.append(
            f"Each keyframe plays as one control step and t is not accepted. A call plays at "
            f"most {settings.max_call_s:g} s of motion."
        )
    if not offsets:
        sentences.append("A dimension set to null keeps the previous keyframe's value.")
    sentences.append(
        "Grip keeps its last command when you leave it null. The path is smooth and ends at rest."
    )
    if settings.notes:
        sentences.append("Set note to what you see and why, or null.")
    return " ".join(sentences)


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


def _units(space: Space) -> str:
    parts = []
    if any(dim.unit == "m" for dim in space.dims):
        parts.append("positions in metres")
    if any(dim.is_angle for dim in space.dims):
        parts.append("angles in degrees")
    if any(dim.unit == "1" for dim in space.dims):
        parts.append("grip from 0 (open) to 1 (closed)")
    return "Units: " + ", ".join(parts) + "."


def _range(dim: Dim, offsets: bool) -> str:
    if dim.is_angle:
        low, high = (
            (-180.0, 180.0) if dim.wraps else (math.degrees(dim.low), math.degrees(dim.high))
        )
        unit = " deg"
    else:
        low, high = dim.low, dim.high
        unit = " m" if dim.unit == "m" else ""
    if offsets and dim.relative:
        if dim.is_angle:
            return "offset in degrees"
        return f"offset in metres, the result stays within [{low:g}, {high:g}]"
    return f"[{low:.4g}, {high:.4g}]{unit}"
