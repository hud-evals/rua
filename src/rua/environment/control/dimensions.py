"""The dimensions a motion tool addresses, and how they map onto contract action columns.

A tool dimension is a contract column, or one euler angle of a contract rotation
block (quaternion, axis-angle or euler), which the tool always speaks as intrinsic
XYZ ``roll`` / ``pitch`` / ``yaw``. Every name becomes its standard name (``x``,
``yaw``, ``grip``, ``joint3``, ``left_arm.x``) when all standard names are distinct.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np

from rua.environment.orientation import (
    Orientation,
    angular_distance,
    euler_to_xyzw,
    find_orientations,
    wrap_angle,
    xyzw_to_euler,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rua.environment.control.modes import Mode

# Default ``position`` tolerance, in metres. It only picks the verdict; the model never sees it.
DEFAULT_TOLERANCE_M = 1e-3
# Fingertip metres per unit of each quantity (a 0.15 m gripper at the wrist, a 2.5 m summed
# arm lever): the position tolerance over it is the rotation / joint default.
LEVER_M = {"position": 1.0, "rotation": 0.15, "joint": 2.5}

# Standard name of a native leaf (the last dotted part, after any ``left_`` / ``right_``).
_LEAF_STANDARD = {"drx": "roll", "dry": "pitch", "drz": "yaw"} | {
    leaf: axis for axis in ("x", "y", "z", "roll", "pitch", "yaw") for leaf in (axis, f"d{axis}")
}


class Gap(NamedTuple):
    """How far one named dimension (or a whole rotation, ``orientation``) is from its goal."""

    label: str
    distance: float
    quantity: str


@dataclass(frozen=True)
class Axis:
    """One tool dimension: a contract column, or one euler component of a rotation block."""

    kind: Literal["scalar", "euler"]
    index: int  # scalar: contract column; euler: roll/pitch/yaw component (0/1/2)
    block: Orientation | None = None


class Dimensions:
    """A contract action's columns as one mode's tool dimensions.

    ``dims`` limits the dimensions a call may address, by tool name, native name, or any
    contract column of a rotation block (default: all).
    """

    def __init__(
        self,
        names: list[str],
        mode: Mode,
        low: NDArray[np.float64],
        high: NDArray[np.float64],
        dims: list[str] | None = None,
    ) -> None:
        self.names = names
        self.low = low
        self.high = high
        # Wrist rotation columns are exposed as roll/pitch/yaw on an end-effector target only.
        self.orientations = find_orientations(names) if mode.tool == "move_to" else []
        self.orient_columns = {
            column for block in self.orientations for column in block.contract_columns
        }
        self.scalar_columns = [i for i in range(len(names)) if i not in self.orient_columns]
        self.axes, self.order = self._addressable(dims)
        # What each tool dimension of a targeting mode measures, which picks its tolerance.
        self.quantity = {
            name: "rotation"
            if axis.block is not None
            else "grip"
            if "grip" in names[axis.index]
            else mode.quantity
            for name, axis in self.axes.items()
            if mode.quantity is not None
        }

    def __len__(self) -> int:
        return len(self.names)

    def schema(self) -> dict[str, Any]:
        """Every dimension, nullable (null holds it). ``group.leaf`` names nest under ``group``."""
        targets: dict[str, Any] = {}
        groups: dict[str, dict[str, Any]] = {}
        for name in self.order:
            axis = self.axes[name]
            # Euler dimensions are unbounded in the contract; report them as ±pi.
            low, high = (
                (-math.pi, math.pi)
                if axis.kind == "euler"
                else (self.low[axis.index], self.high[axis.index])
            )
            number = {"type": ["number", "null"], "description": f"[{low:.4g}, {high:.4g}]"}
            group, dot, leaf = name.partition(".")
            if dot:
                groups.setdefault(group, {})[leaf] = number
            else:
                targets[name] = number
        for group, leaves in groups.items():
            targets[group] = {"anyOf": [strict_object(leaves), {"type": "null"}]}
        return strict_object(targets)

    def addressed(self, named: set[str]) -> list[Orientation]:
        """The rotation blocks a call names any angle of."""
        return [b for b in self.orientations if any(self.axes[n].block is b for n in named)]

    def columns(self, named: set[str]) -> list[int]:
        """The contract columns the named dimensions write."""
        scalar = [self.axes[n].index for n in named if self.axes[n].kind == "scalar"]
        rotation = [c for block in self.addressed(named) for c in block.contract_columns]
        return sorted({*scalar, *rotation})

    def target(
        self, base: NDArray[np.float64], values: dict[str, float], *, check_range: bool
    ) -> NDArray[np.float64]:
        """``base`` with the named values written in; unnamed dimensions keep their ``base`` value.

        Named euler angles overwrite those of ``base``'s rotation; the rest of it holds.
        """
        end = base.copy()
        for name, value in values.items():
            axis = self.axes[name]
            if axis.kind == "scalar":
                index = axis.index
                if check_range and not self.low[index] <= value <= self.high[index]:
                    raise ValueError(
                        f"{name}={value} is outside [{self.low[index]:.4g}, {self.high[index]:.4g}]"
                    )
                end[index] = value
        for block in self.addressed(set(values)):
            euler = list(xyzw_to_euler(block.read(base)))
            for name, value in values.items():
                axis = self.axes[name]
                if axis.kind == "euler" and axis.block is block:
                    euler[axis.index] = value
            target_q = euler_to_xyzw(euler[0], euler[1], euler[2])
            # Same rotation as now: keep the contract components bit for bit.
            if angular_distance(block.read(base), target_q) <= 1e-8:
                continue
            block.write(end, target_q)
        return end

    def reading(self, vector: NDArray[np.float64]) -> list[tuple[str, float]]:
        """``vector`` by tool dimension, rotations as wrapped euler angles."""
        euler: dict[int, NDArray[np.float64]] = {}
        reading: list[tuple[str, float]] = []
        for name in self.order:
            axis = self.axes[name]
            if axis.kind == "scalar":
                reading.append((name, float(vector[axis.index])))
                continue
            assert axis.block is not None
            key = id(axis.block)
            if key not in euler:
                angles = np.asarray(xyzw_to_euler(axis.block.read(vector)))
                euler[key] = wrap_angle(angles)
            reading.append((name, float(euler[key][axis.index])))
        return reading

    def gaps(
        self, proprio: NDArray[np.float64], goal: NDArray[np.float64], named: set[str]
    ) -> list[Gap]:
        """Each named dimension's gap; a rotation is one ``orientation``."""
        gaps: list[Gap] = []
        blocks: set[int] = set()
        for name in self.order:
            if name not in named:
                continue
            axis = self.axes[name]
            if axis.block is None:
                offset = abs(float(proprio[axis.index] - goal[axis.index]))
                gaps.append(Gap(name, offset, self.quantity[name]))
            elif id(axis.block) not in blocks:
                blocks.add(id(axis.block))
                offset = angular_distance(axis.block.read(proprio), axis.block.read(goal))
                gaps.append(Gap("orientation", offset, "rotation"))
        return gaps

    def offsets(
        self, proprio: NDArray[np.float64], goal: NDArray[np.float64], *, reads_grip: bool
    ) -> list[tuple[str, float, str]]:
        """Signed ``proprio - goal`` per scalar dimension, and each rotation's angle to its goal.

        Each entry is ``(label, value, unit)``. Gripper dimensions are left out when the
        reference does not read the gripper.
        """
        parts: list[tuple[str, float, str]] = []
        reported: set[int] = set()
        for name in self.order:
            axis = self.axes[name]
            if axis.kind == "scalar":
                if reads_grip or self.quantity.get(name) != "grip":
                    parts.append((name, float(proprio[axis.index] - goal[axis.index]), ""))
                continue
            assert axis.block is not None
            key = id(axis.block)
            if key in reported:
                continue
            reported.add(key)
            angle = angular_distance(axis.block.read(proprio), axis.block.read(goal))
            parts.append(("orientation", angle, "rad"))
        return parts

    def _addressable(self, dims: list[str] | None) -> tuple[dict[str, Axis], list[str]]:
        """Tool dimensions by name, and the ones the tool addresses in order."""
        axes: dict[str, Axis] = {}
        covered: set[int] = set()
        for block in self.orientations:
            covered.update(block.contract_columns)
            for component, name in enumerate(block.tool_names):
                axes[name] = Axis("euler", component, block)
        for index, name in enumerate(self.names):
            if index not in covered:
                axes[name] = Axis("scalar", index)
        order = _tool_order(self.names, self.orientations)
        rename = {name: standard for name in order if (standard := standard_name(name))}
        if len(set(rename.values())) < len(order):
            rename = {name: name for name in order}
        axes = {rename[name]: axis for name, axis in axes.items()}
        if dims is None:
            return axes, [rename[name] for name in order]
        aliases = {name: [tool] for native, tool in rename.items() for name in (native, tool)}
        for block in self.orientations:
            tools = [rename[name] for name in block.tool_names]
            aliases.update({self.names[column]: tools for column in block.contract_columns})
        unknown = sorted(name for name in dims if name not in aliases)
        if unknown:
            raise ValueError(f"dims {unknown} are not dimensions of this tool ({', '.join(axes)})")
        chosen = [tool for name in dims for tool in aliases[name]]
        return axes, list(dict.fromkeys(chosen))


def standard_name(name: str) -> str | None:
    """``name`` in the standard convention, or ``None`` when it has none.

    Standard names are ``x``, ``roll``, ``grip``, ``joint3`` and the like, under
    ``left_arm.`` or ``right_arm.`` for a ``left_`` or ``right_`` name.
    """
    side = re.match(r"(left|right)[_.]", name)
    rest = name[side.end() :] if side else name
    leaf = rest.rsplit(".", 1)[-1]
    if "grip" in rest:
        standard = "grip"
    elif joint := re.search(r"joint_?(\d+)$", leaf):
        standard = f"joint{joint[1]}"
    else:
        standard = _LEAF_STANDARD.get(leaf)
    if standard is None or side is None:
        return standard
    return f"{side[1]}_arm.{standard}"


def strict_object(properties: dict[str, Any]) -> dict[str, Any]:
    """A strict-mode object schema: every property required, none extra."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _tool_order(names: list[str], blocks: list[Orientation]) -> list[str]:
    order: list[str] = []
    index = 0
    while index < len(names):
        block = next((b for b in blocks if index in b.contract_columns), None)
        if block is None:
            order.append(names[index])
            index += 1
            continue
        order.extend(block.tool_names)
        index = max(block.contract_columns) + 1
    return order
