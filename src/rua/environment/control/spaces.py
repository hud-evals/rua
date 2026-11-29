"""The spaces a robot can be commanded in, and the tool that serves each."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

SpaceName = Literal["hand", "joints"]
ToolName = Literal["move_to", "move_by", "move_joints"]

# Tool -> (space, offsets from the pose at the call start). A robot serves a tool exactly when
# its embodiment serves that tool's space.
TOOLS: dict[ToolName, tuple[SpaceName, bool]] = {
    "move_to": ("hand", False),
    "move_by": ("hand", True),
    "move_joints": ("joints", False),
}

ROTATION_AXES = ("roll", "pitch", "yaw")


def leaf(name: str) -> str:
    """A dimension's name without its arm prefix: ``left.grip`` is ``grip``."""
    return name.rpartition(".")[2]


@dataclass(frozen=True)
class Dim:
    """One commandable dimension. Angles are radians here and degrees only at the tool boundary."""

    name: str
    unit: Literal["m", "rad", "1"]
    low: float
    high: float
    max_speed: float
    relative: bool = True
    wraps: bool = False

    @property
    def is_angle(self) -> bool:
        return self.unit == "rad"


@dataclass(frozen=True)
class Space:
    name: SpaceName
    dims: tuple[Dim, ...]

    def index(self, name: str) -> int:
        for i, dim in enumerate(self.dims):
            if dim.name == name:
                return i
        raise KeyError(name)

    def arms(self) -> list[str]:
        """The arm prefixes of the dimension names, in order. One unprefixed arm gives none."""
        found: list[str] = []
        for dim in self.dims:
            prefix = dim.name.rpartition(".")[0]
            if prefix and prefix not in found:
                found.append(prefix)
        return found

    def grips(self) -> list[int]:
        """The indices of every grip dimension, one per arm."""
        return [i for i, dim in enumerate(self.dims) if leaf(dim.name) == "grip"]

    def rotation_groups(self) -> list[tuple[int, int, int]]:
        """Index triples of roll, pitch, yaw dimensions that share a name prefix."""
        names = {dim.name: i for i, dim in enumerate(self.dims)}
        groups = []
        for name, i in names.items():
            prefix, _, stem = name.rpartition(".")
            if stem != ROTATION_AXES[0]:
                continue
            rest = [names.get(f"{prefix}.{axis}" if prefix else axis) for axis in ROTATION_AXES[1:]]
            if all(r is not None for r in rest):
                groups.append((i, rest[0], rest[1]))  # type: ignore[arg-type]
        return groups
