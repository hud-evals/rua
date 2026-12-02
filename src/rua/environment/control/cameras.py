"""Plain words for where each camera is, from the ``camera`` field of the contract's cameras.

A camera feature (``"type": "rgb"``) may carry ``camera``, an object with any of:

- ``mount``: ``"world"`` for a camera fixed in the world, else the body part it moves with, in
  plain words (``"wrist"``, ``"head"``, ``"left wrist"``).
- ``pose``: for a world camera, the 4 by 4 transform from its optical frame (x right, y down,
  z forward) to the robot's base frame, in metres. ``look_at_pose`` builds one.
- ``description``: the words that follow the camera's name, in place of derived ones, for a
  camera whose sim cannot say where it is.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

FIELDS = ("mount", "pose", "description")
WORLD = "world"
_ORTHONORMAL = 1e-3
_NEAR_M = 0.05  # a position offset under this is not worth a word
_STRAIGHT_DEG = 75.0  # a camera tilted further than this looks straight down or up
_LEVEL_DEG = 5.0
_TOWARD_DEG = 30.0
_HEADINGS = (
    "forward",
    "forward and to the left",
    "to the left",
    "back and to the left",
    "back",
    "back and to the right",
    "to the right",
    "forward and to the right",
)


def describe_cameras(features: Mapping[str, Mapping[str, Any]]) -> str:
    """One sentence per camera feature with a ``camera`` field, after ``Cameras:``; else ``""``.

    A ``camera`` field that is not what the module docstring says raises ``ValueError`` naming
    the feature.
    """
    sentences = []
    for name, feature in features.items():
        if feature.get("type") != "rgb" or "camera" not in feature:
            continue
        try:
            words = _words(feature["camera"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"contract feature {name!r}: camera {error}") from error
        sentences.append(f"`{name.rsplit('/', 1)[-1]}` {words}")
    return "Cameras: " + " ".join(sentences) if sentences else ""


def look_at_pose(eye: Sequence[float], target: Sequence[float]) -> NDArray[np.float64]:
    """The optical-to-base pose of a camera at ``eye`` looking at ``target``, image up as near
    base +z as it can be, or base +x for a camera looking straight down or up."""
    position = np.asarray(eye, dtype=np.float64)
    forward = _unit(np.asarray(target, dtype=np.float64) - position)
    up = np.array([0.0, 0.0, 1.0]) if abs(forward[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
    right = _unit(np.cross(forward, up))
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = (
        right,
        np.cross(forward, right),
        forward,
        position,
    )
    return pose


def _words(given: Any) -> str:
    if not isinstance(given, dict):
        raise TypeError(f"must be an object with some of {list(FIELDS)}")
    if bad := sorted(set(given) - set(FIELDS)):
        raise ValueError(f"has unknown fields {bad}, it takes {list(FIELDS)}")
    fields: dict[str, Any] = dict(given)
    description = fields.get("description")
    if description is not None:
        if not isinstance(description, str) or not description.strip():
            raise ValueError("description must be a non-empty string")
        return description.strip()
    mount = fields.get("mount")
    if not isinstance(mount, str) or not mount.strip():
        raise ValueError(
            f"needs a mount ({WORLD!r} or the body part it moves with) or a description"
        )
    if mount != WORLD:
        if fields.get("pose") is not None:
            raise ValueError(f"pose is for a {WORLD!r} camera, not one that moves with the {mount}")
        return f"moves with the {mount.strip()}."
    if fields.get("pose") is None:
        return "is fixed in the world."
    pose = _pose(fields["pose"])
    return f"is fixed in the world, {_place(pose[:3, 3])}, {_look(pose[:3, 2], pose[:3, 3])}."


def _pose(value: Any) -> NDArray[np.float64]:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"pose must be a finite 4 by 4 matrix, not shape {matrix.shape}")
    rotation = matrix[:3, :3]
    rigid = np.allclose(rotation.T @ rotation, np.eye(3), atol=_ORTHONORMAL)
    if not rigid or np.linalg.det(rotation) < 0 or not np.allclose(matrix[3], [0, 0, 0, 1]):
        raise ValueError("pose must be a rigid transform with last row 0 0 0 1")
    return matrix


def _place(position: NDArray[np.float64]) -> str:
    """Where a point is from the base, in at most three offsets, such as 'about 0.95 m in front
    of the base, 0.55 m to its right and 0.45 m above it'."""
    relations = (
        ("in front of the base", "in front of it", "behind the base", "behind it"),
        ("to the left of the base", "to its left", "to the right of the base", "to its right"),
        ("above the base", "above it", "below the base", "below it"),
    )
    phrases = []
    for value, (ahead, ahead_later, behind, behind_later) in zip(position, relations, strict=True):
        if abs(value) < _NEAR_M:
            continue
        first = not phrases
        word = (
            (ahead if first else ahead_later) if value > 0 else (behind if first else behind_later)
        )
        phrases.append(f"{_metres(value)} m {word}")
    if not phrases:
        return "at the base"
    listed = phrases[0] if len(phrases) == 1 else ", ".join(phrases[:-1]) + " and " + phrases[-1]
    return f"about {listed}"


def _look(forward: NDArray[np.float64], position: NDArray[np.float64]) -> str:
    """Which way the camera looks in the base frame, and how far down."""
    tilt = math.degrees(math.asin(float(np.clip(-forward[2], -1.0, 1.0))))
    if abs(tilt) > _STRAIGHT_DEG:
        return "looking straight down" if tilt > 0 else "looking straight up"
    heading = math.degrees(math.atan2(forward[1], forward[0]))
    words = f"looking {_HEADINGS[round(heading / 45) % 8]}"
    if np.linalg.norm(position[:2]) > 2 * _NEAR_M:
        back = math.degrees(math.atan2(-position[1], -position[0]))
        if abs((heading - back + 180) % 360 - 180) < _TOWARD_DEG:
            words += " toward the base"
    if abs(tilt) < _LEVEL_DEG:
        return f"{words}, level"
    return f"{words}, {round(abs(tilt) / 5) * 5} degrees {'down' if tilt > 0 else 'up'}"


def _metres(value: float) -> str:
    return f"{max(round(abs(value) / _NEAR_M) * _NEAR_M, _NEAR_M):.2f}"


def _unit(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    norm = float(np.linalg.norm(vector))
    if norm == 0:
        raise ValueError("eye and target must differ")
    return vector / norm
