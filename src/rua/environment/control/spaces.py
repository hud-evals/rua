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

    ``velocity`` spaces ramp linearly between keyframes and start from the measured velocity.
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

    A position dimension needs ``max_speed``; its ``max_accel`` is optional. A velocity dimension
    needs ``max_accel``, the limit on how fast its value changes; its range caps the speed.
    Infinity leaves a limit unchecked.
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
class Part:
    """A body part the agent names in a keyframe, with the space its numbers are in."""

    name: str
    space: SpaceKind
    dims: tuple[Dim, ...]

    @property
    def frame(self) -> FrameKind:
        return SPACES[self.space].frame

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
    in part order. ``split`` and ``flatten`` convert between it and ``{part: values}``.
    """

    robot_class: str
    reference: str
    parts: tuple[Part, ...]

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
            if unlimited := [d.name for d in part.dims if math.isinf(getattr(d, limit))]:
                raise ValueError(f"{part.name}: {unlimited} need a finite {limit}")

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
        """Which columns are velocities: they ramp between keyframes and are not held in place."""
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
