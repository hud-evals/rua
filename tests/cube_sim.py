"""``CubeSim``: a point hand, a cube on a table and two ray-cast cameras, in numpy only.

Direct control and Code Control tests play scripted episodes on it. The hand follows each
commanded row halfway per tick, so a call ends with the hand a little behind its last row, and
closing the grip on the cube lifts it. ``cube_contract`` is the wire contract of the sim and
``cube_embodiment`` the generic ``ContractEmbodiment`` that serves it.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import gymnasium
import numpy as np
from gymnasium import spaces

from rua.direct import Axis, Task, look_at_pose
from rua.direct.recording import last_above_first
from rua.embodiments.contract import ContractEmbodiment
from rua.orientation import euler_to_xyzw, slerp, xyzw_to_euler, xyzw_to_matrix

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

Reference = Literal["ee_abs", "joint_abs"]

RATE = 15
CUBE_HALF = 0.02
CUBE_HOME_XY = (0.35, 0.0)
CUBE_JITTER = 0.02
CUBE_REST_Z = CUBE_HALF
LIFT_M = 0.05
HAND_HOME = np.array([0.3, 0.0, 0.12])
HAND_FLOOR_Z = 0.005
FOLLOW = 0.8
GRASP_RADIUS_M = 0.03
GRASP_HEIGHT_M = 0.04
FRONT_EYE = (0.95, -0.55, 0.45)
FRONT_TARGET = (0.25, 0.0, 0.12)
FRONT_FOVY = 45.0
WRIST_FOVY = 85.0
WRIST_EYE_IN_HAND = (-0.06, 0.0, -0.05)
WRIST_FORWARD_IN_HAND = (0.45, 0.0, 1.0)
HAND_HALF = np.array([0.025, 0.025, 0.04])
STATE_KEY = "observation/state"
SPEED = {"position": 0.5, "rotation": math.pi, "joint": math.pi, "grip": 2.0}
JOINT_LIMIT = math.pi / 2
JOINT_METRES = 0.2

DOWN = euler_to_xyzw(math.pi, 0.0, 0.0)
CUBE_RGB = np.array([230.0, 40.0, 30.0])
HAND_RGB = np.array([30.0, 30.0, 120.0])
SKY_RGB = np.array([200.0, 200.0, 200.0])
TABLE_GRAY = 150.0
TABLE_SWING = 40.0
TABLE_WAVE_PER_M = 6.0

LIFT_TASK = Task(
    "Lift the cube 5 cm.", last_above_first("privileged/cube_pos", index=2, rise=LIFT_M)
)


def cube_contract(reference: Reference = "ee_abs") -> dict[str, Any]:
    """The wire contract of ``CubeSim``: the hand's pose and grip, or three joints and a grip."""
    if reference == "ee_abs":
        names = ["x", "y", "z", "euler.rx", "euler.ry", "euler.rz", "grip"]
        low = [-0.6, -0.6, 0.0, -math.pi, -math.pi, -math.pi, 0.0]
        high = [0.6, 0.6, 0.8, math.pi, math.pi, math.pi, 1.0]
        kind = "ee_abs"
    else:
        names = ["j1", "j2", "j3", "grip"]
        low = [-JOINT_LIMIT] * 3 + [0.0]
        high = [JOINT_LIMIT] * 3 + [1.0]
        kind = "joint_pos"
    return {
        "control_rate": RATE,
        "features": {
            "observation/front": {
                "role": "observation",
                "type": "rgb",
                "camera": {
                    "mount": "world",
                    "pose": look_at_pose(FRONT_EYE, FRONT_TARGET).tolist(),
                },
            },
            "observation/wrist": {
                "role": "observation",
                "type": "rgb",
                "camera": {"mount": "wrist"},
            },
            STATE_KEY: {"role": "observation", "names": names},
            "privileged/cube_pos": {"role": "privileged", "names": ["x", "y", "z"]},
            "action": {
                "role": "action",
                "type": kind,
                "names": names,
                "stats": {"min": low, "max": high},
            },
        },
    }


def cube_embodiment(reference: Reference = "ee_abs", *, axes: bool = True) -> ContractEmbodiment:
    hand_axes = (Axis("fingers", (1.0, 0.0, 0.0)), Axis("jaw", (0.0, 1.0, 0.0)))
    return ContractEmbodiment(
        cube_contract(reference),
        gripper=(0.0, 1.0),
        max_speed=SPEED,
        axes=hand_axes if axes and reference == "ee_abs" else None,
    )


def hand_at_joints(joints: NDArray[np.float64]) -> NDArray[np.float64]:
    """Where the joint-mode hand is: each of the first three joints moves it along one axis."""
    return HAND_HOME + JOINT_METRES * np.asarray(joints[:3], dtype=np.float64)


class CubeSim(gymnasium.Env):  # type: ignore[type-arg]
    """Lift a cube with a point hand. Observations are the front and wrist cameras and the state.

    ``reference`` picks the action: the hand's pose and grip (``ee_abs``) or three joints and a
    grip (``joint_abs``). The state is laid out as the action is.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_fps": RATE}
    instruction = "Lift the cube 5 cm."

    def __init__(
        self,
        *,
        reference: Reference = "ee_abs",
        max_steps: int = 900,
        image_size: int = 256,
        floor_z: float = HAND_FLOOR_Z,
    ) -> None:
        self.reference = reference
        self.floor_z = floor_z
        self.max_steps = max_steps
        self._size = image_size
        contract = cube_contract(reference)["features"]["action"]["stats"]
        low = np.asarray(contract["min"], dtype=np.float32)
        high = np.asarray(contract["max"], dtype=np.float32)
        self.action_space = spaces.Box(low, high, dtype=np.float32)
        image = spaces.Box(0, 255, (image_size, image_size, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(
            {
                "observation/front": image,
                "observation/wrist": image,
                STATE_KEY: spaces.Box(-10.0, 10.0, (len(low),), dtype=np.float32),
            }
        )
        self.hand = HAND_HOME.copy()
        self.quat = DOWN.copy()
        self.joints = np.zeros(3)
        self.grip = 0.0
        self.cube = np.array([*CUBE_HOME_XY, CUBE_REST_Z])
        self._held: NDArray[np.float64] | None = None
        self._steps = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if "cube_xy" in options:
            xy = np.asarray(options["cube_xy"], dtype=np.float64)
        else:
            xy = np.array(CUBE_HOME_XY)
            if seed is not None:
                xy = xy + self.np_random.uniform(-CUBE_JITTER, CUBE_JITTER, 2)
        self.hand = HAND_HOME.copy()
        self.quat = DOWN.copy()
        self.joints = np.zeros(3)
        self.grip = 0.0
        self.cube = np.array([xy[0], xy[1], CUBE_REST_Z])
        self._held = None
        self._steps = 0
        return self._observation(), self._info()

    def step(
        self, action: NDArray[Any]
    ) -> tuple[dict[str, NDArray[Any]], float, bool, bool, dict[str, Any]]:
        command = np.clip(
            np.asarray(action, dtype=np.float64).reshape(-1),
            self.action_space.low,
            self.action_space.high,
        )
        if self.reference == "ee_abs":
            target = command[:3]
            self.quat = slerp(self.quat, euler_to_xyzw(*command[3:6]), FOLLOW)
        else:
            self.joints = self.joints + FOLLOW * (command[:3] - self.joints)
            target = hand_at_joints(command)
        self.hand = self.hand + FOLLOW * (target - self.hand)
        self.hand[2] = max(self.hand[2], self.floor_z)
        self.grip += FOLLOW * (command[-1] - self.grip)
        self._move_cube()
        self._steps += 1
        return self._observation(), 0.0, False, self._steps >= self.max_steps, self._info()

    def state(self) -> NDArray[np.float32]:
        """The observed state, laid out as the action is."""
        if self.reference == "ee_abs":
            pose = [*self.hand, *xyzw_to_euler(self.quat)]
            return np.array([*pose, self.grip], dtype=np.float32)
        return np.array([*self.joints, self.grip], dtype=np.float32)

    def render(self, camera: str) -> NDArray[np.uint8]:
        return render(camera, self._camera_pose(camera), self.cube, self.hand, self._size)[0]

    def _camera_pose(self, camera: str) -> NDArray[np.float64]:
        if camera == "front":
            return look_at_pose(FRONT_EYE, FRONT_TARGET)
        return wrist_pose(self.hand, xyzw_to_matrix(self.quat))

    def _move_cube(self) -> None:
        closed = self.grip > 0.5
        if self._held is not None:
            if closed:
                self.cube = self.hand + self._held
                return
            self._held = None
            self.cube[2] = CUBE_REST_Z
            return
        near = (
            np.linalg.norm(self.hand[:2] - self.cube[:2]) < GRASP_RADIUS_M
            and abs(self.hand[2] - self.cube[2]) < GRASP_HEIGHT_M
        )
        if closed and near:
            self._held = self.cube - self.hand

    def _observation(self) -> dict[str, NDArray[Any]]:
        return {
            "observation/front": self.render("front"),
            "observation/wrist": self.render("wrist"),
            STATE_KEY: self.state(),
        }

    def _info(self) -> dict[str, Any]:
        return {"privileged": {"cube_pos": np.array(self.cube, dtype=np.float32)}}


class CubeCameras:
    """``K``, ``pose`` and, with ``depth``, sensor depth of each ``CubeSim`` camera.

    ``sim`` is the ``CubeSim``, or a function that returns it. The hand's pose is read from the
    observation the cell holds and nothing is written to the sim.
    """

    def __init__(self, sim: CubeSim | Callable[[], CubeSim], *, depth: bool = False) -> None:
        self._sim = sim
        self._depth = depth

    def __call__(self, data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        sim = self._sim() if callable(self._sim) else self._sim
        state = np.asarray(data[STATE_KEY], dtype=np.float64).reshape(-1)
        hand = state[:3] if sim.reference == "ee_abs" else hand_at_joints(state)
        rotation = xyzw_to_matrix(euler_to_xyzw(*state[3:6])) if sim.reference == "ee_abs" else None
        found: dict[str, dict[str, Any]] = {}
        for name in ("front", "wrist"):
            image = np.asarray(data[f"observation/{name}"])
            height, width = image.shape[:2]
            pose = (
                look_at_pose(FRONT_EYE, FRONT_TARGET)
                if name == "front"
                else wrist_pose(hand, xyzw_to_matrix(DOWN) if rotation is None else rotation)
            )
            fields: dict[str, Any] = {
                "K": pinhole(_fovy(name), height, width),
                "pose": pose,
                "frame": "base",
            }
            if self._depth:
                fields["depth"] = render(name, pose, sim.cube, hand, (height, width))[1]
                fields["depth_source"] = "sensor"
            found[name] = fields
        return found


def pinhole(fovy_deg: float, height: int, width: int) -> NDArray[np.float64]:
    focal = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    return np.array(
        [[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]]
    )


def wrist_pose(hand: NDArray[np.float64], rotation: NDArray[np.float64]) -> NDArray[np.float64]:
    """The optical-to-base pose of the wrist camera on a hand at ``hand`` turned by ``rotation``."""
    forward = _unit(rotation @ np.array(WRIST_FORWARD_IN_HAND))
    up_hint = rotation @ np.array([-1.0, 0.0, 0.0])
    up = _unit(up_hint - forward * float(up_hint @ forward))
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1], pose[:3, 2] = np.cross(forward, up), -up, forward
    pose[:3, 3] = hand + rotation @ np.array(WRIST_EYE_IN_HAND)
    return pose


def render(
    camera: str,
    pose: NDArray[np.float64],
    cube: NDArray[np.float64],
    hand: NDArray[np.float64],
    size: int | tuple[int, int],
) -> tuple[NDArray[np.uint8], NDArray[np.float32]]:
    """A ray-cast picture and z-depth (NaN where no surface is hit) of the scene from ``pose``."""
    height, width = (size, size) if isinstance(size, int) else size
    K = pinhole(_fovy(camera), height, width)
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    rays = np.stack(
        [(columns - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones_like(columns)], axis=-1
    )
    directions = rays @ pose[:3, :3].T
    origin = pose[:3, 3]

    floor = np.full(directions.shape[:2], np.inf)
    below = directions[..., 2] < -1e-9
    floor[below] = -origin[2] / directions[..., 2][below]
    cube_t, cube_face = _box(origin, directions, cube, np.full(3, CUBE_HALF))
    hand_t = np.full(floor.shape, np.inf)
    if camera == "front":
        hand_t, _ = _box(origin, directions, hand, HAND_HALF)

    depth = np.minimum(np.minimum(floor, cube_t), hand_t)
    hit = origin + directions * np.where(np.isinf(depth), 0.0, depth)[..., None]
    wave = np.cos(hit[..., 0] * TABLE_WAVE_PER_M) * np.cos(hit[..., 1] * TABLE_WAVE_PER_M)
    image = np.repeat((TABLE_GRAY + TABLE_SWING * wave)[..., None], 3, axis=-1)
    shade = np.where(cube_face == 2, 1.0, 0.8)[..., None]
    image = np.where((cube_t <= depth)[..., None], CUBE_RGB * shade, image)
    image = np.where((hand_t <= depth)[..., None], HAND_RGB, image)
    image = np.where(np.isinf(depth)[..., None], SKY_RGB, image)
    depth = np.where(np.isinf(depth), np.nan, depth).astype(np.float32)
    return image.astype(np.uint8), depth


def _box(
    origin: NDArray[np.float64],
    directions: NDArray[np.float64],
    centre: NDArray[np.float64],
    half: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int_]]:
    inverse = 1.0 / np.where(np.abs(directions) < 1e-12, 1e-12, directions)
    near = (centre - half - origin) * inverse
    far = (centre + half - origin) * inverse
    entry = np.minimum(near, far)
    enters = entry.max(axis=-1)
    leaves = np.maximum(near, far).min(axis=-1)
    hit = (leaves >= enters) & (enters > 0)
    return np.where(hit, enters, np.inf), entry.argmax(axis=-1)


def _fovy(camera: str) -> float:
    return FRONT_FOVY if camera == "front" else WRIST_FOVY


def _unit(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    return vector / np.linalg.norm(vector)
