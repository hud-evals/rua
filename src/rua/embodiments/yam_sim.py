"""``YamReach``, the reference sim for direct control: one YAM arm, a cube, two cameras.

The arm is controlled in joint position at 15 Hz with a whole number of physics steps per
tick. The cube's position rides in ``info["privileged"]`` and never in an observation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import gymnasium
import mujoco
import numpy as np
from gymnasium import spaces

from rua.embodiments.assets import menagerie
from rua.embodiments.yam import ARM_JOINTS, GRIPPER_CTRL_OPEN, GRIPPER_OPEN_M
from rua.environment.control import Task, look_at_pose
from rua.environment.control.recording import last_above_first

if TYPE_CHECKING:
    from numpy.typing import NDArray

RATE = 15
PHYSICS_STEPS_PER_TICK = 34
HOME_Q = np.array([0.0, 1.8461, 1.6108, -1.3355, 0.0, 0.0])
CUBE_HALF = 0.02
CUBE_HOME_XY = (0.35, 0.0)
CUBE_JITTER = 0.02
LIFT_M = 0.05
FRONT_EYE = (0.95, -0.55, 0.45)
FRONT_TARGET = (0.25, 0.0, 0.12)
WRIST_EYE_IN_TCP = (-0.06, 0.0, 0.02)
WRIST_FOVY = 85.0
WRIST_FORWARD = (0.45, 0.0, 1.0)
ACTION_NAMES = [f"joint{i + 1}" for i in range(ARM_JOINTS)] + ["gripper"]
STATE_NAMES = [f"joint{i + 1}" for i in range(ARM_JOINTS)] + ["gripper_opening"]


def yam_contract() -> dict[str, Any]:
    """The wire contract for ``YamReach``, with real names instead of derived ones."""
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
            "observation/state": {"role": "observation", "names": STATE_NAMES},
            "privileged/cube_pos": {"role": "privileged", "names": ["x", "y", "z"]},
            "action": {"role": "action", "names": ACTION_NAMES},
        },
    }


LIFT_TASK = Task(
    "Lift the cube 5 cm.", last_above_first("privileged/cube_pos", index=2, rise=LIFT_M)
)


class YamReach(gymnasium.Env):  # type: ignore[type-arg]
    """Lift a cube with a YAM arm. Observations are the front and wrist cameras and the state."""

    metadata: ClassVar[dict[str, Any]] = {"render_fps": RATE}
    instruction = "Lift the cube 5 cm."

    def __init__(self, *, max_steps: int = 900, image_size: int = 256) -> None:
        self.max_steps = max_steps
        self._size = image_size
        self._model = _build_model()
        self._data = mujoco.MjData(self._model)
        self._renderer: mujoco.Renderer | None = None
        self._cube = self._model.joint("cube").qposadr[0]
        self._steps = 0
        low = np.append(self._model.jnt_range[:ARM_JOINTS, 0], 0.0).astype(np.float32)
        high = np.append(self._model.jnt_range[:ARM_JOINTS, 1], GRIPPER_CTRL_OPEN).astype(
            np.float32
        )
        self.action_space = spaces.Box(low, high, dtype=np.float32)
        image = spaces.Box(0, 255, (image_size, image_size, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(
            {
                "observation/front": image,
                "observation/wrist": image,
                "observation/state": spaces.Box(-10.0, 10.0, (ARM_JOINTS + 1,), dtype=np.float32),
            }
        )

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
        model, data = self._model, self._data
        mujoco.mj_resetData(model, data)
        data.qpos[:ARM_JOINTS] = HOME_Q
        data.qpos[ARM_JOINTS] = GRIPPER_OPEN_M
        data.qpos[ARM_JOINTS + 1] = -GRIPPER_OPEN_M
        data.qpos[self._cube : self._cube + 3] = [xy[0], xy[1], CUBE_HALF - 0.01]
        data.qpos[self._cube + 3 : self._cube + 7] = [1.0, 0.0, 0.0, 0.0]
        data.ctrl[:ARM_JOINTS] = HOME_Q
        data.ctrl[ARM_JOINTS] = GRIPPER_CTRL_OPEN
        mujoco.mj_forward(model, data)
        for _ in range(PHYSICS_STEPS_PER_TICK * 8):
            mujoco.mj_step(model, data)
        self._steps = 0
        return self._observation(), self._info()

    def step(
        self, action: NDArray[Any]
    ) -> tuple[dict[str, NDArray[Any]], float, bool, bool, dict[str, Any]]:
        command = np.clip(
            np.asarray(action, dtype=np.float64), self.action_space.low, self.action_space.high
        )
        self._data.ctrl[: ARM_JOINTS + 1] = command
        for _ in range(PHYSICS_STEPS_PER_TICK):
            mujoco.mj_step(self._model, self._data)
        self._steps += 1
        return self._observation(), 0.0, False, self._steps >= self.max_steps, self._info()

    @property
    def physics_timestep(self) -> float:
        return float(self._model.opt.timestep)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _render(self, camera: str) -> NDArray[np.uint8]:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self._model, self._size, self._size)
        self._renderer.update_scene(self._data, camera=camera)
        flags = self._renderer.scene.flags
        flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        return self._renderer.render()

    def _observation(self) -> dict[str, NDArray[Any]]:
        state = np.append(self._data.qpos[:ARM_JOINTS], self._data.qpos[ARM_JOINTS])
        return {
            "observation/front": self._render("front"),
            "observation/wrist": self._render("wrist"),
            "observation/state": state.astype(np.float32),
        }

    def _info(self) -> dict[str, Any]:
        cube = self._data.qpos[self._cube : self._cube + 3]
        return {"privileged": {"cube_pos": np.array(cube, dtype=np.float32)}}


def _build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(menagerie("i2rt_yam") / "scene.xml"))
    spec.option.timestep = 1.0 / RATE / PHYSICS_STEPS_PER_TICK
    # The default pyramidal cone at impratio 1 lets a pinched cube creep down the fingers at about
    # 2 mm/s, though the grip holds it statically with margin to spare.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    cube = spec.worldbody.add_body(name="cube", pos=[*CUBE_HOME_XY, CUBE_HALF - 0.01])
    cube.add_freejoint(name="cube")
    cube.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[CUBE_HALF] * 3,
        mass=0.05,
        rgba=[0.9, 0.2, 0.15, 1.0],
        friction=[1.5, 0.01, 0.001],
    )
    front = look_at_pose(FRONT_EYE, FRONT_TARGET)
    spec.worldbody.add_camera(name="front", pos=FRONT_EYE, xyaxes=[*front[:3, 0], *-front[:3, 1]])
    site_rotation = np.zeros(9)
    mujoco.mju_quat2Mat(site_rotation, np.asarray(spec.site("tcp_site").quat, dtype=np.float64))
    to_link = site_rotation.reshape(3, 3)
    forward = _unit(np.array(WRIST_FORWARD))
    up = _unit(np.array([-1.0, 0.0, 0.0]) - forward * np.dot([-1.0, 0.0, 0.0], forward))
    right = np.cross(forward, up)
    spec.body("link_6").add_camera(
        name="wrist",
        fovy=WRIST_FOVY,
        pos=to_link @ np.array(WRIST_EYE_IN_TCP),
        xyaxes=[*(to_link @ right), *(to_link @ up)],
    )
    return spec.compile()


def _unit(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    return vector / np.linalg.norm(vector)
