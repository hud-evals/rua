"""A robot known only by its contract, served as an ``Embodiment``.

The contract's action says what the controller takes: absolute end-effector poses, end-effector
deltas, or absolute joint positions. This class converts between the interface's frame and units
(robot base frame, metres, radians, grip 0 open to 1 closed) and the controller's own. The robot
has an ``arm`` part and, when the action has a grip column, a ``gripper`` part. It has no
model of the robot, so it checks only what the contract states: the controller's limits and the
speed limits it was given. It cannot veto an unreachable pose, a joint-limit crossing inside a
hand move, or a self-collision.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from rua.direct import Axis, Dim, Part, RobotSpec, Veto
from rua.orientation import (
    euler_to_xyzw,
    find_orientations,
    matrix_to_xyzw,
    xyzw_to_euler,
    xyzw_to_matrix,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from rua.direct import SpaceKind
    from rua.direct.curve import Curve

# Action kind -> (the arm's default space, whether controller rows are per-tick differences).
KINDS: dict[str, tuple[SpaceKind, bool]] = {
    "EE_ABS_POSE": ("ee_abs", False),
    "EE_ABS_POS": ("ee_abs", False),
    "EE_DEL_POSE": ("ee_abs", True),
    "EE_DEL_POS": ("ee_abs", True),
    "JOINT_ABS_POS": ("joint_abs", False),
}
_TYPE_KINDS = {"ee_abs": "EE_ABS_POSE", "joint_pos": "JOINT_ABS_POS", "ee_del": "EE_DEL_POSE"}

# A delta-only contract states no workspace, so absolute calls to it stay within this reach.
DELTA_REACH_M = 1.0
_AXES = ("x", "y", "z")
_ROTATION = ("roll", "pitch", "yaw")
_LIMIT_SLACK = 1e-9


class ContractEmbodiment:
    """Serve a robot from its contract's action feature.

    - ``contract`` - the robot contract, as the bridge publishes it.
    - ``state`` - maps the observation's state vectors to the robot's current pose in the
      action's own layout: controller frame, controller units, the rotation in the action's
      representation, the gripper in controller units. By default it is the one state vector
      as wide as the action. A delta contract needs it spelled out when none is.
    - ``base_from_native`` - a 4 by 4 transform from the controller's world frame to the ROS
      base frame. ``None`` means they are the same.
    - ``gripper`` - the controller's ``(open, closed)`` values of the grip column. Required
      when the action has one.
    - ``max_speed`` - the speed limits by quantity: ``position`` (m/s), ``rotation`` and
      ``joint`` (rad/s), and ``grip`` (per second) when the action has a grip column. Each is
      the fastest speed the sim's controller can follow, else the robot's rated joint speed.
      ``joint`` is one number for every joint, or one number per joint, in joint order.
    - ``space`` - the arm's space: ``ee_abs`` or ``ee_delta`` for an end-effector contract and
      ``joint_abs`` for a joint contract. By default ``ee_abs`` and ``joint_abs`` by the action
      kind.
    - ``dims`` - the dimensions a call may name, by interface or contract name. The rest hold.
    - ``axes`` - the arm's two perpendicular named body axes (``Axis``), unit vectors in the frame
      the contract measures its orientation in. Needed only by the ``axes`` rotation format.

    The arm's joints are named ``j1`` to ``jN``. A delta contract plays each step of the curve
    as the difference from the step before it, with a rotation as the world-frame change. That
    is the controller's own convention and independent of ``space``. Joints are in radians.
    """

    def __init__(
        self,
        contract: Mapping[str, Any],
        *,
        state: Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]] | None = None,
        base_from_native: NDArray[Any] | None = None,
        gripper: tuple[float, float] | None = None,
        max_speed: Mapping[str, float],
        space: SpaceKind | None = None,
        dims: list[str] | None = None,
        axes: tuple[Axis, Axis] | None = None,
    ) -> None:
        action = next(f for f in contract["features"].values() if f["role"] == "action")
        kind = action.get("state_type") or _TYPE_KINDS.get(action.get("type") or "", "")
        if kind not in KINDS:
            raise ValueError(
                f"a contract embodiment serves the action kinds {sorted(KINDS)}, "
                f"not {kind or action.get('type')!r}"
            )
        default, self._delta = KINDS[kind]
        self._joint_mode = default == "joint_abs"
        allowed = ("joint_abs",) if self._joint_mode else ("ee_abs", "ee_delta")
        space = space or default
        if space not in allowed:
            raise ValueError(f"a {kind} contract serves the arm in {allowed}, not {space!r}")
        self._names: list[str] = list(action["names"])
        bounds = action.get("limits") or action["stats"]
        self._low = np.asarray(bounds["min"], dtype=np.float64)
        self._high = np.asarray(bounds["max"], dtype=np.float64)
        self._state = state
        self._gripper = gripper
        self._max_speed = max_speed
        self._base = _rigid(base_from_native)
        self._native: NDArray[np.float64] | None = None
        self._position: dict[str, int] = {}
        self._joints: list[int] = []
        self._grip: int | None = None
        self._rotation: Any = None
        full = self._joint_dims() if self._joint_mode else self._hand_dims(dims)
        self._layout = [dim.name for dim in full]
        self._served = _served(full, dims, self._column_names())
        served = [full[i] for i in self._served]
        arm = tuple(dim for dim in served if dim.name != "grip")
        grip = tuple(dim for dim in served if dim.name == "grip")
        parts = [Part("arm", space, arm, axes)] if arm else []
        parts += [Part("gripper", "grip", grip)] if grip else []
        self._spec = RobotSpec("single_arm", space, tuple(parts))
        self._checked = self._set_columns()

    def spec(self) -> RobotSpec:
        return self._spec

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[str, NDArray[np.float64]]:
        native = np.asarray(self._read(state), dtype=np.float64).reshape(-1)
        if native.size != len(self._names):
            raise ValueError(f"state has {native.size} values, the action has {len(self._names)}")
        self._native = native
        return self._spec.split(self._full(native)[self._served])

    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        return {}

    def realize(
        self, curve: Curve, measured: Mapping[str, NDArray[np.float64]]
    ) -> NDArray[np.float64] | Veto:
        assert self._native is not None, "realize needs the measure of the same observation"
        poses = np.tile(self._full(self._native), (len(curve.times), 1))
        poses[:, self._served] = curve.poses
        rows = self._joint_rows(poses) if self._joint_mode else self._hand_rows(poses)
        return self._within(rows, curve)

    def _hand_dims(self, wanted: list[str] | None) -> list[Dim]:
        names = self._names
        blocks = find_orientations(names)
        if len(blocks) > 1:
            raise ValueError("a contract embodiment serves one end effector, not several")
        self._rotation = blocks[0] if blocks else None
        taken = {c for block in blocks for c in block.contract_columns}
        unknown = []
        for column, name in enumerate(names):
            if column in taken:
                continue
            axis = _axis(name)
            if axis is not None and axis not in self._position:
                self._position[axis] = column
            elif _is_grip(name) and self._grip is None:
                self._grip = column
            else:
                unknown.append(name)
        left = [name for name in unknown if wanted is None or name in wanted]
        if left:
            raise ValueError(
                f"the action has columns {left} with no standard dimension: "
                "pass dims=... to name the ones a call may set"
            )
        if self._base is not None and len(self._position) != 3:
            raise ValueError("base_from_native needs the contract to carry x, y and z")
        speed = self._speeds("position", *(["rotation"] if blocks else []))
        dims = [Dim(axis, "m", *self._reach(axis), speed[0]) for axis in self._position]
        if blocks:
            dims += [
                Dim(axis, "rad", -math.pi, math.pi, speed[1], wraps=True) for axis in _ROTATION
            ]
        return [*dims, *self._grip_dims()]

    def _joint_dims(self) -> list[Dim]:
        self._grip = next((c for c, name in enumerate(self._names) if _is_grip(name)), None)
        self._joints = [c for c in range(len(self._names)) if c != self._grip]
        (speed,) = self._speeds("joint")
        count = len(self._joints)
        speeds = (
            np.full(count, speed) if np.ndim(speed) == 0 else np.asarray(speed, dtype=np.float64)
        )
        if speeds.shape != (count,):
            raise ValueError(
                f"max_speed['joint'] is one number or one per joint ({count}), got {speeds.size}"
            )
        dims = [
            Dim(f"j{i + 1}", "rad", float(self._low[c]), float(self._high[c]), float(speeds[i]))
            for i, c in enumerate(self._joints)
        ]
        return [*dims, *self._grip_dims()]

    def _grip_dims(self) -> list[Dim]:
        if self._grip is None:
            return []
        if self._gripper is None:
            raise ValueError(
                f"the action has a grip column {self._names[self._grip]!r}: "
                "pass gripper=(open, closed)"
            )
        (speed,) = self._speeds("grip")
        return [Dim("grip", "1", 0.0, 1.0, speed)]

    def _speeds(self, *quantities: str) -> list[float]:
        missing = [q for q in quantities if q not in self._max_speed]
        if missing:
            raise ValueError(f"max_speed needs {missing}, got {sorted(self._max_speed)}")
        return [
            self._max_speed[q] if q == "joint" else float(self._max_speed[q]) for q in quantities
        ]

    def _reach(self, axis: str) -> tuple[float, float]:
        """The hand's range along ``axis`` of the base frame."""
        if self._delta:
            return -DELTA_REACH_M, DELTA_REACH_M
        columns = list(self._position.values())
        low, high = self._low[columns], self._high[columns]
        index = list(self._position).index(axis)
        if self._base is None:
            return float(low[index]), float(high[index])
        corners = np.array(np.meshgrid(*zip(low, high, strict=True))).reshape(3, -1).T
        moved = corners @ self._base[:3, :3].T + self._base[:3, 3]
        return float(moved[:, index].min()), float(moved[:, index].max())

    def _column_names(self) -> dict[str, str]:
        """The contract column behind each interface dimension."""
        if self._joint_mode:
            found = {f"j{i + 1}": self._names[c] for i, c in enumerate(self._joints)}
        else:
            found = {axis: self._names[c] for axis, c in self._position.items()}
            if self._rotation is not None:
                found.update(zip(_ROTATION, self._rotation.tool_names, strict=True))
        if self._grip is not None:
            found["grip"] = self._names[self._grip]
        return found

    def _set_columns(self) -> list[int]:
        """The contract columns a call can set. Held columns are never checked."""
        columns: list[int] = []
        for dim in (column.dim for column in self._spec.columns):
            if dim.name == "grip":
                columns.append(self._grip)  # type: ignore[arg-type]
            elif dim.name in _AXES:
                columns.append(self._position[dim.name])
            elif dim.name in _ROTATION:
                columns += list(self._rotation.contract_columns)
            else:
                columns.append(self._joints[int(dim.name.removeprefix("j")) - 1])
        return sorted(set(columns))

    def _read(self, state: Mapping[str, NDArray[Any]]) -> NDArray[Any]:
        if self._state is not None:
            return self._state(state)
        wide = [key for key, value in state.items() if np.size(value) == len(self._names)]
        if len(wide) != 1:
            raise ValueError(
                f"no single observation is as wide as the action ({len(self._names)}): "
                "pass state=..."
            )
        return state[wide[0]]

    def _full(self, native: NDArray[np.float64]) -> NDArray[np.float64]:
        """Every dimension of the robot's pose in the interface's frame and units."""
        if self._joint_mode:
            values = [native[c] for c in self._joints]
        else:
            point = native[list(self._position.values())]
            if self._base is not None:
                point = self._base[:3, :3] @ point + self._base[:3, 3]
            values = list(point)
            if self._rotation is not None:
                rotation = xyzw_to_matrix(self._rotation.read(native))
                if self._base is not None:
                    rotation = self._base[:3, :3] @ rotation
                values += xyzw_to_euler(matrix_to_xyzw(rotation))
        if self._grip is not None:
            assert self._gripper is not None
            opened, closed = self._gripper
            values.append(np.clip((native[self._grip] - opened) / (closed - opened), 0.0, 1.0))
        return np.array(values, dtype=np.float64)

    def _hand_rows(self, poses: NDArray[np.float64]) -> NDArray[np.float64]:
        native = self._native
        assert native is not None
        count = len(poses)
        rows = np.zeros((count, native.size)) if self._delta else np.tile(native, (count, 1))
        columns = list(self._position.values())
        point = poses[:, : len(columns)]
        inverse = None if self._base is None else np.linalg.inv(self._base)
        if inverse is not None:
            point = point @ inverse[:3, :3].T + inverse[:3, 3]
        if self._delta:
            rows[:, columns] = np.diff(np.vstack([native[columns], point]), axis=0)
        else:
            rows[:, columns] = point
        if self._rotation is not None:
            first = len(columns)
            wanted = [xyzw_to_matrix(euler_to_xyzw(*pose[first : first + 3])) for pose in poses]
            if inverse is not None:
                wanted = [inverse[:3, :3] @ matrix for matrix in wanted]
            self._write_rotation(rows, wanted)
        self._write_grip(rows, poses)
        return rows

    def _write_rotation(self, rows: NDArray[np.float64], wanted: list[Any]) -> None:
        block = self._rotation
        previous = xyzw_to_matrix(block.read(self._native))
        last = matrix_to_xyzw(previous)
        for row, matrix in zip(rows, wanted, strict=True):
            if self._delta:
                row_quaternion = matrix_to_xyzw(matrix @ previous.T)
            else:
                row_quaternion = matrix_to_xyzw(matrix)
                if block.kind == "quat" and float(row_quaternion @ last) < 0.0:
                    row_quaternion = -row_quaternion
                last = row_quaternion
            block.write(row, row_quaternion)
            previous = matrix

    def _write_grip(self, rows: NDArray[np.float64], poses: NDArray[np.float64]) -> None:
        if self._grip is None:
            return
        assert self._gripper is not None
        opened, closed = self._gripper
        unit = np.clip(poses[:, self._layout.index("grip")], 0.0, 1.0)
        rows[:, self._grip] = opened + unit * (closed - opened)

    def _joint_rows(self, poses: NDArray[np.float64]) -> NDArray[np.float64]:
        assert self._native is not None
        rows = np.tile(self._native, (len(poses), 1))
        rows[:, self._joints] = poses[:, : len(self._joints)]
        self._write_grip(rows, poses)
        return rows

    def _within(self, rows: NDArray[np.float64], curve: Curve) -> NDArray[np.float64] | Veto:
        """Veto rows outside the controller's limits. An absolute column measured past a limit
        passes the check as far out as it was, so a call can bring it back inside, and its rows
        are clipped into the declared limits, which the controller enforces."""
        low, high = self._low, self._high
        if not self._delta and self._native is not None:
            low, high = np.minimum(low, self._native), np.maximum(high, self._native)
        low, high = low[self._checked], high[self._checked]
        values = rows[:, self._checked]
        outside = (values < low - _LIMIT_SLACK) | (values > high + _LIMIT_SLACK)
        if not outside.any():
            checked = self._checked
            rows[:, checked] = np.clip(values, self._low[checked], self._high[checked])
            return rows
        tick, index = np.argwhere(outside)[0]
        column = self._checked[index]
        what = "step" if self._delta else "value"
        part = "gripper" if column == self._grip else "arm"
        keyframe = int(curve.keyframes_at(curve.times[tick]))
        return Veto(
            f"{part}, keyframe {keyframe}: {self._dimension(column)} would need a {what} of "
            f"{rows[tick, column]:.4g} at "
            f"step {tick + 1}, outside the controller's limits of "
            f"{self._low[column]:.4g} to {self._high[column]:.4g}."
        )

    def _dimension(self, column: int) -> str:
        """The tool's name for a contract column, or what it moves when no one name fits."""
        if column == self._grip:
            return "grip"
        if self._joint_mode:
            return f"j{self._joints.index(column) + 1}"
        if column in self._position.values() and self._base is None:
            return next(axis for axis, c in self._position.items() if c == column)
        if column in self._position.values():
            return "the hand position"
        return "the hand rotation"


def _served(full: list[Dim], wanted: list[str] | None, columns: Mapping[str, str]) -> list[int]:
    """The indices of the dimensions a call may name: all, or those ``dims`` picks."""
    if wanted is None:
        return list(range(len(full)))
    kept = [
        i for i, dim in enumerate(full) if dim.name in wanted or columns.get(dim.name) in wanted
    ]
    if not kept:
        raise ValueError(f"dims {sorted(wanted)} name no dimension of the action")
    return kept


def _axis(name: str) -> str | None:
    leaf = name.rsplit(".", 1)[-1].lower()
    if len(leaf) == 2 and leaf[0] == "d":
        leaf = leaf[1]
    return leaf if leaf in _AXES else None


def _is_grip(name: str) -> bool:
    return "grip" in name.lower()


def _rigid(matrix: NDArray[Any] | None) -> NDArray[np.float64] | None:
    if matrix is None:
        return None
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"base_from_native must be 4 by 4, got {transform.shape}")
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise ValueError("base_from_native must be a rigid transform")
    return None if np.allclose(transform, np.eye(4)) else transform
