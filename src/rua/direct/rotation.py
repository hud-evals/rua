"""How a call gives and shows a part's orientation: three formats over one canonical frame.

A part with ``Part.axes`` has a canonical frame whose x is its first named axis, y its second and
z their cross product. ``euler`` gives roll, pitch and yaw in that frame (ROS RPY, fixed X, Y,
Z), ``offsets`` gives roll, pitch and yaw as a rotation about the fixed base axes from the
orientation the part had when the episode began, and ``axes`` gives the directions the two
named axes point in the base frame. The embodiment's own roll, pitch and yaw stay the native
representation of the flat vector; conversion happens here, once, on the way in and out.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, TypeGuard

import numpy as np

from rua.orientation import euler_to_xyzw, matrix_to_xyzw, xyzw_to_euler, xyzw_to_matrix

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from rua.direct.spaces import Axis, Part, RobotSpec

FORMATS = ("euler", "offsets", "axes")
ANGLES = ("roll", "pitch", "yaw")
COORDINATES = ("x", "y", "z")
#: How far from perpendicular the second arrow may be before a call is refused.
PERPENDICULAR_DEG = 10.0
#: How close to the first arrow a held second arrow may be and still be kept.
PARALLEL_DEG = 20.0


GIMBAL_LOCK = (
    "Gimbal lock: when pitch is near +90° or -90°, roll and yaw turn the hand about the same axis, "
    "so one pose has many roll and yaw pairs. Near there, the readback may show roll and yaw "
    "numbers different from what you sent even though the hand is where you asked; in that case, "
    "trust the reply's gap and the images rather than the individual angles. Keep sending the "
    "angles you meant, and to turn the wrist, change your own roll or yaw by the amount you want "
    "rather than copying the readback."
)


def rotates(part: Part) -> bool:
    """Whether the part takes an orientation: an ``ee_abs`` part with roll, pitch and yaw."""
    return part.space == "ee_abs" and part.rotation is not None


def check(spec: RobotSpec, rotation: str) -> None:
    """Raise when ``rotation`` is ``axes`` and a rotating part declares no axes."""
    if rotation != "axes":
        return
    for part in spec.parts:
        if rotates(part) and part.axes is None:
            raise ValueError(
                f"setting 'rotation': the axes format needs {part.name} to declare two named "
                "perpendicular body axes, such as "
                "Part(..., axes=(Axis('fingers', (0, 0, 1)), Axis('jaw', (0, 1, 0)))); "
                "use rotation 'offsets' or 'euler', or declare them"
            )


def keys(part: Part, rotation: str) -> tuple[str, ...]:
    """The names a keyframe's part object takes for its orientation."""
    return tuple(axis.name for axis in _axes(part)) if rotation == "axes" else ANGLES


def properties(part: Part, rotation: str) -> dict[str, Any]:
    """The schema of each orientation key of a part under ``rotation``."""
    if rotation == "axes":
        arrow = {"type": ["number", "null"]}
        return {
            axis.name: {
                "type": ["object", "null"],
                "properties": {name: dict(arrow) for name in COORDINATES},
                "additionalProperties": False,
                "description": f"direction of the {axis.name} in the base frame",
            }
            for axis in _axes(part)
        }
    note = "deg, offset from the start orientation" if rotation == "offsets" else "deg"
    return {
        name: {"type": ["number", "null"], "minimum": -180, "maximum": 180, "description": note}
        for name in ANGLES
    }


def dims_text(part: Part) -> str:
    """The part line's words for the orientation under ``axes``."""
    return ", ".join(f"{axis.name} {{x, y, z}}" for axis in _axes(part))


def text(spec: RobotSpec, rotation: str) -> str:
    """The sentences that say what the orientation keys mean for every rotating part."""
    parts = [part for part in spec.parts if rotates(part)]
    if not parts:
        return ""
    if rotation == "axes":
        named = "; ".join(
            f"{part.name} has {_axes(part)[0].name} and {_axes(part)[1].name}" for part in parts
        )
        return (
            "A part's orientation is the directions its own axes point in the base frame: "
            f"{named}. A direction is {{x, y, z}} of any length above 0. Give both axes to place "
            "the part. The second is made perpendicular to the first, and a call whose second "
            f"axis is more than {PERPENDICULAR_DEG:g} degrees from perpendicular is refused. "
            "Give one axis alone and the other stays as close to where it was as the first allows."
        )
    about = "Roll, pitch and yaw rotate about the fixed base axes X, then Y, then Z."
    if rotation == "offsets":
        return (
            f"{about} They are an offset from the orientation the part had when the episode "
            "began, so roll = pitch = yaw = 0 is that starting orientation."
        )
    zero = "; ".join(
        f"{part.name}'s {part.axes[0].name} points along +x and its {part.axes[1].name} along +y"
        for part in parts
        if part.axes is not None
    )
    return f"{about} At roll = pitch = yaw = 0, {zero}." if zero else about


def assign(
    part: Part,
    rotation: str,
    given: Mapping[str, object],
    native: NDArray[np.float64],
    origin: NDArray[np.float64] | None,
) -> NDArray[np.float64] | str:
    """The native roll, pitch and yaw after a keyframe sets the orientation keys in ``given``.

    ``native`` is the part's held roll, pitch and yaw in the embodiment's own frame and ``origin``
    those at the episode's start. Returns a refusal reason when a value is bad.
    """
    now = _matrix(native)
    if rotation == "axes":
        goal = _from_arrows(part, given, now @ _frame(part))
        return goal if isinstance(goal, str) else _rpy(goal @ _frame(part).T)
    angles = {}
    for name, value in given.items():
        if not _finite(value):
            return f"{part.name} {name} must be a finite number, got {value!r}."
        angles[name] = math.radians(value)
    if rotation == "offsets":
        start = _matrix(_required(origin, part))
        turn = _rpy(now @ start.T)
        return _rpy(_matrix(_replace(turn, angles)) @ start)
    frame = _own_frame(part)
    return _rpy(_matrix(_replace(_rpy(now @ frame), angles)) @ frame.T)


def show(
    part: Part, rotation: str, native: NDArray[np.float64], origin: NDArray[np.float64] | None
) -> dict[str, Any]:
    """The part's orientation keys as a reply shows them: degrees, or arrows rounded to 3 places."""
    now = _matrix(native)
    if rotation == "axes":
        goal = now @ _frame(part)
        return {
            axis.name: {
                name: round(float(goal[row, column]), 3) + 0.0
                for row, name in enumerate(COORDINATES)
            }
            for column, axis in enumerate(_axes(part))
        }
    if rotation == "offsets":
        angles = _rpy(now @ _matrix(_required(origin, part)).T)
    else:
        angles = _rpy(now @ _own_frame(part))
    return {
        name: round(math.degrees(float(a)), 1) + 0.0 for name, a in zip(ANGLES, angles, strict=True)
    }


def _from_arrows(
    part: Part, given: Mapping[str, object], held: NDArray[np.float64]
) -> NDArray[np.float64] | str:
    """The canonical rotation whose first and second columns are the arrows ``given``, each
    kept at its ``held`` direction when left out."""
    first_name, second_name = (axis.name for axis in _axes(part))
    arrows: dict[str, NDArray[np.float64]] = {}
    for name, raw in given.items():
        arrow = _arrow(part, name, raw)
        if isinstance(arrow, str):
            return arrow
        arrows[name] = arrow
    first = arrows.get(first_name, held[:, 0])
    second = arrows.get(second_name, held[:, 1])
    angle = math.degrees(math.acos(float(np.clip(first @ second, -1.0, 1.0))))
    if first_name in arrows and second_name in arrows:
        if abs(90.0 - angle) > PERPENDICULAR_DEG:
            return (
                f"{part.name}: {first_name} and {second_name} are {angle:.1f} degrees apart. "
                f"They must be within {PERPENDICULAR_DEG:g} degrees of perpendicular."
            )
    elif first_name in arrows or second_name in arrows:
        given_name = first_name if first_name in arrows else second_name
        held_name = second_name if first_name in arrows else first_name
        if min(angle, 180.0 - angle) < PARALLEL_DEG:
            return (
                f"{part.name}: {held_name} was {angle:.1f} degrees from the new {given_name}, so "
                f"it cannot be kept. Give both {first_name} and {second_name}."
            )
    if second_name in arrows and first_name not in arrows:
        first = first - (first @ second) * second
        first = first / np.linalg.norm(first)
    else:
        second = second - (second @ first) * first
        second = second / np.linalg.norm(second)
    return np.column_stack([first, second, np.cross(first, second)])


def _arrow(part: Part, name: str, raw: object) -> NDArray[np.float64] | str:
    if not isinstance(raw, dict):
        return f"{part.name} {name} must be an object of x, y and z, got {raw!r}."
    unknown = sorted(set(raw) - set(COORDINATES))
    if unknown:
        return f"{part.name} {name} has no coordinate {unknown[0]!r}. Its coordinates are x, y, z."
    values = [raw.get(coordinate) for coordinate in COORDINATES]
    if not all(_finite(value) for value in values):
        return f"{part.name} {name} needs finite x, y and z, got {raw!r}."
    vector = np.array(values, dtype=np.float64)
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        return f"{part.name} {name} must not be the zero vector."
    return vector / length


def _axes(part: Part) -> tuple[Axis, Axis]:
    if part.axes is None:
        raise ValueError(
            f"{part.name} has no axes. Give the Part two named perpendicular body axes, such as "
            "Part(..., axes=(Axis('fingers', (0, 0, 1)), Axis('jaw', (0, 1, 0)))), so every "
            "orientation is given in one frame."
        )
    return part.axes


def _frame(part: Part) -> NDArray[np.float64]:
    """The canonical frame's columns in the part's own frame: first axis, second, their cross."""
    first, second = (np.array(axis.direction, dtype=np.float64) for axis in _axes(part))
    return np.column_stack([first, second, np.cross(first, second)])


def _own_frame(part: Part) -> NDArray[np.float64]:
    """The frame ``euler`` angles are in: the canonical one, or the embodiment's own."""
    return np.eye(3) if part.axes is None else _frame(part)


def _required(origin: NDArray[np.float64] | None, part: Part) -> NDArray[np.float64]:
    if origin is None:
        raise ValueError(f"{part.name}: the offsets format needs the episode's start orientation")
    return origin


def _replace(angles: NDArray[np.float64], new: Mapping[str, float]) -> NDArray[np.float64]:
    out = np.array(angles)
    for i, name in enumerate(ANGLES):
        if name in new:
            out[i] = new[name]
    return out


def _matrix(rpy: NDArray[np.float64]) -> NDArray[np.float64]:
    return xyzw_to_matrix(euler_to_xyzw(float(rpy[0]), float(rpy[1]), float(rpy[2])))


def _rpy(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.array(xyzw_to_euler(matrix_to_xyzw(matrix)), dtype=np.float64)


def _finite(value: object) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
