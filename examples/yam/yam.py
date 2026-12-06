"""The YAM arm from MuJoCo Menagerie as an ``Embodiment``.

Kinematics, joint limits and self-collision come from the pinned MJCF. Controller rows are
six joint position targets in radians plus the gripper actuator command in metres. The arm part
is commanded in the space ``reference`` names and the gripper part in ``grip``.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Literal

import mujoco
import numpy as np
from assets import menagerie
from mujoco_clash import ModelClash

from rua.direct import Axis, Dim, Part, RobotSpec, Veto
from rua.direct.curve import Curve, too_fast
from rua.embodiments.composite import Composite
from rua.orientation import (
    euler_to_xyzw,
    matrix_to_xyzw,
    xyzw_to_euler,
    xyzw_to_matrix,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Designer constants. The speed limits are placeholders, neither measured on the sim's
# controller nor datasheet numbers. The hand point and the workspace box are measured from the
# pinned MJCF.
HAND_SPEED_M_S = 0.5
WRIST_SPEED_RAD_S = math.pi
JOINT_SPEED_RAD_S = math.pi
GRIP_SPEED_PER_S = 2.0
WORKSPACE_X = (-0.6, 0.6)
WORKSPACE_Y = (-0.6, 0.6)
WORKSPACE_Z = (0.0, 0.8)

# Centre between the fingertips, in the tcp_site frame (mean of the six tip spheres per finger).
HAND_POINT_IN_TCP = np.array([0.044, 0.0, 0.130])
# The hand frame is the tcp_site frame turned 180 degrees about z, so a straight-down grasp that
# the arm reaches naturally reads roll=180, pitch=0, yaw=0.
HAND_FROM_TCP = np.diag([-1.0, -1.0, 1.0])
# The fingertips point along the hand frame's +z and the fingers slide along its y axis.
HAND_AXES = (Axis("fingers", (0.0, 0.0, 1.0)), Axis("jaw", (0.0, 1.0, 0.0)))

GRIPPER_OPEN_M = 0.0375
GRIPPER_CTRL_OPEN = 0.041
ARM_JOINTS = 6
STATE_KEY = "observation/state"

_IK_ITERATIONS = 100
_IK_DAMPING = 1e-4
_POSITION_TOLERANCE = 1e-5
_ROTATION_TOLERANCE = 1e-4
_GRIPPER_BODIES = (
    "link_6",
    "link_left_finger",
    "lf_rot",
    "lf_down",
    "link_right_finger",
    "rf_rot",
    "rf_down",
)


Reference = Literal["ee_abs", "ee_delta", "joint_abs"]


class YamEmbodiment:
    """One YAM arm: parts ``arm`` (x y z roll pitch yaw or j1..j6, by ``reference``), ``gripper``.

    ``measure`` keeps the joint angles it read, which ``realize`` seeds its inverse kinematics from
    and checks speed against, so ``realize`` needs the ``measure`` of the same observation.

    - ``base_from_arm`` - a 4 by 4 rigid transform from the arm's own base to the robot's base
      frame, for an arm mounted beside another. Hand poses and the workspace box are in the
      robot's frame. ``None`` means they are the same.
    - ``state_key`` - the observation that holds this arm's six joints and gripper opening.
    """

    def __init__(
        self,
        reference: Reference = "ee_abs",
        *,
        base_from_arm: NDArray[Any] | None = None,
        state_key: str = STATE_KEY,
    ) -> None:
        if reference not in ("ee_abs", "ee_delta", "joint_abs"):
            raise ValueError(f"reference must be ee_abs, ee_delta or joint_abs, not {reference!r}")
        self.reference: Reference = reference
        self.base_from_arm = _rigid(base_from_arm)
        self._state_key = state_key
        self._model = mujoco.MjModel.from_xml_path(str(menagerie("i2rt_yam") / "yam.xml"))
        self._data = mujoco.MjData(self._model)
        self._site = self._model.site("tcp_site").id
        self._body = int(self._model.site_bodyid[self._site])
        self._low = self._model.jnt_range[:ARM_JOINTS, 0].copy()
        self._high = self._model.jnt_range[:ARM_JOINTS, 1].copy()
        self._jac_p = np.zeros((3, self._model.nv))
        self._jac_r = np.zeros((3, self._model.nv))
        self._gripper = {self._model.body(name).id for name in _GRIPPER_BODIES}
        joints = tuple(
            Dim(f"j{i + 1}", "rad", float(lo), float(hi), JOINT_SPEED_RAD_S)
            for i, (lo, hi) in enumerate(zip(self._low, self._high, strict=True))
        )
        self._joint_spec = RobotSpec("single_arm", "joint_abs", (Part("arm", "joint_abs", joints),))
        grip = Part("gripper", "grip", (Dim("grip", "1", 0.0, 1.0, GRIP_SPEED_PER_S),))
        arm = (
            Part("arm", "joint_abs", joints)
            if reference == "joint_abs"
            else _hand(reference, self.base_from_arm)
        )
        self._spec = RobotSpec("single_arm", reference, (arm, grip))
        self._q = np.zeros(ARM_JOINTS)

    @property
    def joint_limits(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return self._low, self._high

    def spec(self) -> RobotSpec:
        return self._spec

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[str, NDArray[np.float64]]:
        vector = np.asarray(state[self._state_key], dtype=np.float64).reshape(-1)
        self._q = vector[:ARM_JOINTS]
        grip = 1.0 - float(np.clip(vector[ARM_JOINTS] / GRIPPER_OPEN_M, 0.0, 1.0))
        arm = self._q if self.reference == "joint_abs" else self._pose(self._q)
        return {"arm": np.array(arm), "gripper": np.array([grip])}

    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        q = np.asarray(state[self._state_key], dtype=np.float64).reshape(-1)[:ARM_JOINTS]
        if self.reference == "joint_abs":
            pose = self._pose(q)
            shown = {name: round(float(v), 4) for name, v in zip("xyz", pose[:3], strict=True)}
            shown |= {
                name: round(math.degrees(v), 1)
                for name, v in zip(("roll", "pitch", "yaw"), pose[3:], strict=True)
            }
            return {"arm": {"pose": shown}}
        return {
            "arm": {"joints": {f"j{i + 1}": round(math.degrees(v), 1) for i, v in enumerate(q)}}
        }

    def hand_pose(self, q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Hand point and hand-frame rotation in the robot base frame, which is ROS-aligned."""
        self._kinematics(q)
        tcp_rotation = self._data.site_xmat[self._site].reshape(3, 3).copy()
        position = self._data.site_xpos[self._site] + tcp_rotation @ HAND_POINT_IN_TCP
        rotation = tcp_rotation @ HAND_FROM_TCP
        if self.base_from_arm is None:
            return np.array(position), rotation
        mount = self.base_from_arm
        return mount[:3, :3] @ position + mount[:3, 3], mount[:3, :3] @ rotation

    def realize(
        self, curve: Curve, measured: Mapping[str, NDArray[np.float64]]
    ) -> NDArray[np.float64] | Veto:
        rows = self._spec.split(curve.poses)
        arm = np.array(rows["arm"])
        start = self._q
        if self.reference == "joint_abs":
            joints = arm
            veto = self._limits(joints, curve)
        else:
            solved = self._inverse(arm, curve, start)
            if isinstance(solved, Veto):
                return solved
            joints, veto = solved, None
        if veto is None:
            veto = self._collisions(joints, curve)
        if veto is None and self.reference != "joint_abs":
            veto = self._joint_speed(joints, start, curve)
        if veto is not None:
            return veto
        commands = GRIPPER_CTRL_OPEN * (1.0 - np.clip(rows["gripper"][:, 0], 0.0, 1.0))
        return np.column_stack([joints, commands])

    def _pose(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        position, rotation = self.hand_pose(q)
        return np.array([*position, *xyzw_to_euler(matrix_to_xyzw(rotation))])

    def _kinematics(self, q: NDArray[np.float64]) -> None:
        self._data.qpos[:ARM_JOINTS] = q
        mujoco.mj_kinematics(self._model, self._data)
        mujoco.mj_comPos(self._model, self._data)

    def _limits(self, joints: NDArray[np.float64], curve: Curve) -> Veto | None:
        outside = (joints < self._low - 1e-9) | (joints > self._high + 1e-9)
        if not outside.any():
            return None
        tick, joint = np.argwhere(outside)[0]
        return self._limit_veto(
            int(joint), float(joints[tick, joint]), curve, float(curve.times[tick])
        )

    def _limit_veto(self, joint: int, value: float, curve: Curve, time: float) -> Veto:
        low, high = np.degrees(self._low[joint]), np.degrees(self._high[joint])
        return self._veto(
            curve,
            time,
            f"j{joint + 1} would reach {math.degrees(value):.1f} degrees at t={time:.2f} s, "
            f"outside its limits of {low:.1f} to {high:.1f} degrees.",
        )

    def _veto(self, curve: Curve, time: float, reason: str) -> Veto:
        """A veto that names the arm and the keyframe whose segment holds ``time``."""
        keyframe = int(curve.keyframes_at(np.array(time)))
        return Veto(f"arm, keyframe {keyframe}: {reason}")

    def _collisions(self, joints: NDArray[np.float64], curve: Curve) -> Veto | None:
        model, data = self._model, self._data
        for q, time in zip(joints, curve.times, strict=True):
            data.qpos[:ARM_JOINTS] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            for contact in data.contact[: data.ncon]:
                first, second = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
                if self._ignored(int(first), int(second)):
                    continue
                return self._veto(
                    curve,
                    float(time),
                    f"self-collision between {model.body(first).name} and "
                    f"{model.body(second).name} at t={time:.2f} s.",
                )
        return None

    def _ignored(self, first: int, second: int) -> bool:
        if first == 0 or second == 0:
            return True
        if first in self._gripper and second in self._gripper:
            return True
        parents = self._model.body_parentid
        return bool(parents[first] == second or parents[second] == first)

    def _joint_speed(
        self, joints: NDArray[np.float64], start: NDArray[np.float64], curve: Curve
    ) -> Veto | None:
        assert curve.knots is not None
        rate = 1.0 / float(curve.times[0])
        steps = np.abs(np.diff(np.vstack([start, joints]), axis=0)) * rate
        segments = np.zeros((len(curve.knots) - 1, ARM_JOINTS))
        np.maximum.at(segments, curve.keyframes_at(curve.times) - 1, steps)
        return too_fast(
            Curve(curve.times, joints, segments.max(axis=0), curve.duration, curve.knots, segments),
            self._joint_spec,
        )

    def _inverse(
        self, poses: NDArray[np.float64], curve: Curve, seed: NDArray[np.float64]
    ) -> NDArray[np.float64] | Veto:
        rows = np.empty((len(curve.times), ARM_JOINTS))
        q = np.array(seed)
        for i, (pose, time) in enumerate(zip(poses, curve.times, strict=True)):
            position, rotation = pose[:3], xyzw_to_matrix(euler_to_xyzw(*pose[3:6]))
            if self.base_from_arm is not None:
                inverse = self.base_from_arm[:3, :3].T
                position = inverse @ (position - self.base_from_arm[:3, 3])
                rotation = inverse @ rotation
            solution = self._solve(position, rotation, q, clip=True)
            if solution is None:
                return self._unreachable(pose, position, rotation, q, curve, float(time))
            rows[i] = q = solution
        return rows

    def _unreachable(
        self,
        pose: NDArray[np.float64],
        position: NDArray[np.float64],
        rotation: NDArray[np.float64],
        seed: NDArray[np.float64],
        curve: Curve,
        time: float,
    ) -> Veto:
        free = self._solve(position, rotation, seed, clip=False)
        if free is not None:
            joint = int(np.argmax(np.maximum(self._low - free, free - self._high)))
            return self._limit_veto(joint, float(free[joint]), curve, time)
        return self._veto(
            curve,
            time,
            f"the hand cannot reach x={pose[0]:.3f} y={pose[1]:.3f} z={pose[2]:.3f} with that "
            f"orientation at t={time:.2f} s. It is out of reach.",
        )

    def _solve(
        self,
        position: NDArray[np.float64],
        rotation: NDArray[np.float64],
        seed: NDArray[np.float64],
        *,
        clip: bool,
    ) -> NDArray[np.float64] | None:
        """Damped least squares on the hand point and the hand-frame rotation, in the arm's
        own base frame."""
        target = rotation @ HAND_FROM_TCP.T
        q = np.array(seed)
        for _ in range(_IK_ITERATIONS):
            self._kinematics(q)
            tcp_rotation = self._data.site_xmat[self._site].reshape(3, 3)
            point = self._data.site_xpos[self._site] + tcp_rotation @ HAND_POINT_IN_TCP
            position_error = position - point
            rotation_error = _rotation_error(target, tcp_rotation)
            if (
                np.linalg.norm(position_error) < _POSITION_TOLERANCE
                and np.linalg.norm(rotation_error) < _ROTATION_TOLERANCE
            ):
                return q
            mujoco.mj_jac(self._model, self._data, self._jac_p, self._jac_r, point, self._body)
            jacobian = np.vstack([self._jac_p[:, :ARM_JOINTS], self._jac_r[:, :ARM_JOINTS]])
            error = np.concatenate([position_error, rotation_error])
            step = jacobian.T @ np.linalg.solve(
                jacobian @ jacobian.T + _IK_DAMPING * np.eye(6), error
            )
            q = q + step
            if clip:
                q = np.clip(q, self._low, self._high)
        return None


def yam_arms(
    mounts: Mapping[str, NDArray[Any] | None],
    *,
    state_keys: Mapping[str, str],
    reference: Reference = "ee_abs",
    robot_class: str = "bimanual",
    clash: bool = False,
) -> Composite:
    """Several YAM arms as one robot in one shared base frame.

    - ``mounts`` - each arm's ``base_from_arm`` by part prefix, in the order the parts are
      listed, for example ``{"left": left_mount, "right": right_mount}``.
    - ``state_keys`` - the observation that holds each arm's joints and gripper opening.
    - ``clash`` - veto a call on which one arm would hit another. Off by default: arms that
      touch play, as the sim decides. If the model for the check cannot be built, a warning is
      logged and the robot is served without it.

    Each arm fills seven action columns in the order given: six joint targets in radians and
    its gripper command in metres. The arm-arm check poses every arm's collision geometry at
    each tick of the planned path in one MuJoCo model, so it costs one collision pass per tick.
    """
    members = {
        name: YamEmbodiment(reference, base_from_arm=mount, state_key=state_keys[name])
        for name, mount in mounts.items()
    }
    columns = {
        name: range(i * (ARM_JOINTS + 1), (i + 1) * (ARM_JOINTS + 1))
        for i, name in enumerate(mounts)
    }
    check = None
    if clash:
        try:
            check = ModelClash(_arms_model(mounts), dict.fromkeys(mounts, _arm_qpos))
        except Exception:
            logger.warning("no arm-arm check: its model could not be built", exc_info=True)
    return Composite(members, columns=columns, robot_class=robot_class, clash=check)


def _arms_model(mounts: Mapping[str, NDArray[Any] | None]) -> mujoco.MjModel:
    """One model with a YAM arm at each mount, its joints and bodies named ``<prefix>_...``."""
    spec = mujoco.MjSpec()
    for name, mount in mounts.items():
        arm = mujoco.MjSpec.from_file(str(menagerie("i2rt_yam") / "yam.xml"))
        spec.option.integrator = arm.option.integrator
        transform = np.eye(4) if mount is None else np.asarray(mount, dtype=np.float64)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, transform[:3, :3].reshape(-1))
        frame = spec.worldbody.add_frame(pos=transform[:3, 3], quat=quat)
        spec.attach(arm, prefix=f"{name}_", frame=frame)
    return spec.compile()


def _arm_qpos(rows: NDArray[np.float64]) -> NDArray[np.float64]:
    """An arm's joints and both finger slides from its controller rows."""
    opening = np.clip(rows[:, ARM_JOINTS], 0.0, GRIPPER_OPEN_M)
    return np.column_stack([rows[:, :ARM_JOINTS], opening, -opening])


def _rigid(matrix: NDArray[Any] | None) -> NDArray[np.float64] | None:
    if matrix is None:
        return None
    transform = np.asarray(matrix, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"base_from_arm must be 4 by 4, got {transform.shape}")
    rotation = transform[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6) or np.linalg.det(rotation) < 0:
        raise ValueError("base_from_arm must be a rigid transform")
    return None if np.allclose(transform, np.eye(4)) else transform


def _hand(space: Reference, mount: NDArray[np.float64] | None) -> Part:
    box = [WORKSPACE_X, WORKSPACE_Y, WORKSPACE_Z]
    if mount is not None:
        corners = np.array(np.meshgrid(*box)).reshape(3, -1)
        moved = mount[:3, :3] @ corners + mount[:3, 3:]
        box = [(float(lo), float(hi)) for lo, hi in zip(moved.min(1), moved.max(1), strict=True)]
    return Part(
        "arm",
        space,
        (
            Dim("x", "m", *box[0], HAND_SPEED_M_S),
            Dim("y", "m", *box[1], HAND_SPEED_M_S),
            Dim("z", "m", *box[2], HAND_SPEED_M_S),
            Dim("roll", "rad", -math.pi, math.pi, WRIST_SPEED_RAD_S, wraps=True),
            Dim("pitch", "rad", -math.pi, math.pi, WRIST_SPEED_RAD_S, wraps=True),
            Dim("yaw", "rad", -math.pi, math.pi, WRIST_SPEED_RAD_S, wraps=True),
        ),
        HAND_AXES if space == "ee_abs" else None,
    )


def _rotation_error(
    target: NDArray[np.float64], current: NDArray[np.float64]
) -> NDArray[np.float64]:
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, (target @ current.T).reshape(-1))
    error = np.zeros(3)
    mujoco.mju_quat2Vel(error, quaternion, 1.0)
    return error
