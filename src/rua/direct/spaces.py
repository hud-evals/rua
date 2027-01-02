"""What a robot is commanded in: named parts, each in one space fixed for the run."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

SpaceKind = Literal["ee_abs", "ee_delta", "joint_abs", "grip", "base_vel", "base_abs"]
FrameKind = Literal["base", "joint", "odom", "none"]

ROTATION_AXES = ("roll", "pitch", "yaw")
_POSE = ("x", "y", "z", *ROTATION_AXES)
_AXIS_TOLERANCE = 1e-6

FINGERS = ("TH", "FF", "MF", "RF", "LF")


def finger_joint(finger: str, number: int) -> str:
    """A hand joint's dimension name, Shadow Hand style: ``FFJ1``, ``THJ5``.

    ``finger`` is TH (thumb), FF (first, the index), MF (middle), RF (ring) or LF (little).
    ``number`` counts from the fingertip, so J1 is the distal joint. A hand with fewer joints
    per finger (LEAP, Allegro, Dex3) uses the numbers of the joints it has.
    """
    if finger not in FINGERS:
        raise ValueError(f"finger must be one of {FINGERS}, not {finger!r}")
    if number < 1:
        raise ValueError(f"joint numbers start at 1, the distal joint, not {number}")
    return f"{finger}J{number}"


CLASSES = (
    "single_arm",
    "bimanual",
    "dexterous_arm",
    "complex_upper_body",
    "simple_mobile_base",
    "articulated_mobile_base",
    "drone",
    "mobile_manipulator",
    "humanoid",
)


@dataclass(frozen=True)
class SpaceRule:
    """What one kind of space means: its frame, its curve and the dimension names it allows.

    ``velocity`` spaces ramp linearly between keyframes, start from the last commanded velocity
    and hold the last keyframe's value after the call.
    ``offsets`` spaces take values as offsets from the pose at the call start. ``names`` is the
    set of allowed dimension names, or ``None`` for any.
    """

    frame: FrameKind
    velocity: bool
    offsets: bool
    names: tuple[str, ...] | None


SPACES: dict[SpaceKind, SpaceRule] = {
    "ee_abs": SpaceRule("base", velocity=False, offsets=False, names=_POSE),
    "ee_delta": SpaceRule("base", velocity=False, offsets=True, names=_POSE),
    "joint_abs": SpaceRule("joint", velocity=False, offsets=False, names=None),
    "grip": SpaceRule("none", velocity=False, offsets=False, names=("grip",)),
    "base_vel": SpaceRule("base", velocity=True, offsets=False, names=("vx", "vy", "vz", "wz")),
    "base_abs": SpaceRule("odom", velocity=False, offsets=False, names=("x", "y", "yaw")),
}


@dataclass(frozen=True)
class Dim:
    """One commandable dimension. Angles are radians here and degrees only at the tool boundary.

    A position dimension needs ``max_speed``; its ``max_accel`` is optional and only
    ``robot.step`` checks it, since a move changes speed at each keyframe. A velocity dimension
    needs ``max_accel``, the limit on how fast its value changes; its range caps the speed.
    Infinity leaves a limit unchecked. A grip dimension needs no limit: its jaws move at their
    own rate and a call is never vetoed for how fast it closes them.

    Each limit is the fastest speed the sim's controller can actually follow. If nobody has
    measured that, use the robot's rated joint speed. Never a cautious comfort value: a slow
    limit makes the agent slow, and a benchmark then measures the limit, not the agent. A part's
    position dimensions share one pair of limits, a cap on the norm of their rates, and so do
    its roll, pitch and yaw.
    """

    name: str
    unit: Literal["m", "rad", "1", "m/s", "rad/s"]
    low: float
    high: float
    max_speed: float = float("inf")
    max_accel: float = float("inf")
    wraps: bool = False

    @property
    def is_angle(self) -> bool:
        return self.unit in ("rad", "rad/s")


@dataclass(frozen=True)
class Axis:
    """A named direction fixed in a part's own frame, such as a gripper's ``fingers``.

    ``direction`` is a unit vector in the frame the embodiment measures the part's roll, pitch
    and yaw in.
    """

    name: str
    direction: tuple[float, float, float]


@dataclass(frozen=True)
class Part:
    """A body part the agent names in a keyframe, with the space its numbers are in.

    ``axes`` are two perpendicular named body axes of a part that has a rotation (``ee_abs``
    with roll, pitch and yaw). They define the part's canonical frame, in which direct control
    gives and shows every orientation: x is the first axis, y the second, z their cross product.
    """

    name: str
    space: SpaceKind
    dims: tuple[Dim, ...]
    axes: tuple[Axis, Axis] | None = None

    @property
    def frame(self) -> FrameKind:
        return SPACES[self.space].frame

    @property
    def groups(self) -> tuple[tuple[str, tuple[int, ...]], ...]:
        """Dimensions whose limit caps the norm of their rates, not each rate alone.

        ``position`` is x, y, z, capped as the speed of the point through space; ``linear`` is
        vx, vy, vz, capped as the acceleration of the base. ``rotation`` is roll, pitch, yaw,
        capped as the rate the orientation turns at. A group needs at least two of its
        dimensions.
        """
        names = [dim.name for dim in self.dims]
        velocity = self.space == "base_vel"
        linear = ("vx", "vy", "vz") if velocity else ("x", "y", "z")
        found = []
        if self.space != "joint_abs" and self.space != "grip":
            position = tuple(names.index(n) for n in linear if n in names)
            if len(position) > 1:
                found.append(("linear" if velocity else "position", position))
        if self.rotation is not None:
            found.append(("rotation", self.rotation))
        return tuple(found)

    @property
    def rotation(self) -> tuple[int, int, int] | None:
        """Indices of roll, pitch and yaw in ``dims`` when an end-effector part has all three."""
        if "roll" not in (SPACES[self.space].names or ()):
            return None
        names = [dim.name for dim in self.dims]
        if not all(axis in names for axis in ROTATION_AXES):
            return None
        return (names.index("roll"), names.index("pitch"), names.index("yaw"))


@dataclass(frozen=True)
class Column:
    """One entry of the flat vector: a dimension and the part it belongs to."""

    part: Part
    dim: Dim


@dataclass(frozen=True)
class RobotSpec:
    """The parts of a robot, fixed for the run. The shown reference says how it is commanded.

    The curve, the vetoes and settle run on one flat vector with a column per (part, dimension)
    in part order. ``split`` and ``flatten`` convert between it and ``{part: values}``. ``name``
    is how the prompt introduces the robot to the agent, such as ``"Name (two arms)"``.
    """

    robot_class: str
    reference: str
    parts: tuple[Part, ...]
    name: str | None = None

    def __post_init__(self) -> None:
        if self.robot_class not in CLASSES:
            raise ValueError(f"robot_class must be one of {CLASSES}, not {self.robot_class!r}")
        names = [part.name for part in self.parts]
        if len(set(names)) < len(names):
            raise ValueError(f"part names must be unique, got {names}")
        for part in self.parts:
            allowed = SPACES[part.space].names
            dims = [dim.name for dim in part.dims]
            if not dims or len(set(dims)) < len(dims):
                raise ValueError(f"{part.name}: dimensions must be unique and not empty: {dims}")
            if allowed is not None and not set(dims) <= set(allowed):
                raise ValueError(f"{part.name}: a {part.space} part allows only {allowed}")
            if part.space == "grip" and dims != ["grip"]:
                raise ValueError(f"{part.name}: a grip part has exactly one dimension, grip")
            limit = "max_accel" if SPACES[part.space].velocity else "max_speed"
            unlimited = [d.name for d in part.dims if math.isinf(getattr(d, limit))]
            if unlimited and part.space != "grip":
                raise ValueError(f"{part.name}: {unlimited} need a finite {limit}")
            if part.axes is not None:
                _check_axes(part)
            for group, index in part.groups:
                for name in ("max_speed", "max_accel"):
                    if len({getattr(part.dims[i], name) for i in index}) > 1:
                        raise ValueError(
                            f"{part.name}: the {group} dimensions share one {name}, a cap on "
                            "the norm of their rates"
                        )

    @cached_property
    def columns(self) -> tuple[Column, ...]:
        return tuple(Column(part, dim) for part in self.parts for dim in part.dims)

    @cached_property
    def slices(self) -> dict[str, slice]:
        out, first = {}, 0
        for part in self.parts:
            out[part.name] = slice(first, first + len(part.dims))
            first += len(part.dims)
        return out

    @cached_property
    def velocity(self) -> NDArray[np.bool_]:
        """Which columns are velocities: they ramp between keyframes and hold their last value."""
        return np.array([SPACES[column.part.space].velocity for column in self.columns])

    def part(self, name: str) -> Part:
        return next(part for part in self.parts if part.name == name)

    def split(self, vector: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        """Each part's values from flat rows. The last axis is the columns."""
        return {name: vector[..., s] for name, s in self.slices.items()}

    def flatten(self, values: Mapping[str, NDArray[np.float64]]) -> NDArray[np.float64]:
        """The flat vector from every part's values, one entry per part."""
        return np.concatenate(
            [np.asarray(values[part.name], dtype=np.float64) for part in self.parts]
        )


def _check_axes(part: Part) -> None:
    assert part.axes is not None
    if part.space != "ee_abs" or part.rotation is None:
        raise ValueError(
            f"{part.name}: axes name directions of a rotation, and only an ee_abs part with roll, "
            "pitch and yaw has one"
        )
    first, second = part.axes
    taken = {dim.name for dim in part.dims}
    if first.name == second.name:
        raise ValueError(f"{part.name}: the two axes need different names, got {first.name!r}")
    for axis in part.axes:
        if not axis.name.isidentifier() or axis.name in taken:
            raise ValueError(
                f"{part.name}: axis name {axis.name!r} must be an identifier that is not one of "
                f"the part's dimensions {sorted(taken)}"
            )
        if abs(math.hypot(*axis.direction) - 1.0) > _AXIS_TOLERANCE:
            raise ValueError(f"{part.name}: axis {axis.name!r} must be a unit vector")
    if abs(float(np.dot(first.direction, second.direction))) > _AXIS_TOLERANCE:
        raise ValueError(
            f"{part.name}: axes {first.name!r} and {second.name!r} must be perpendicular"
        )
