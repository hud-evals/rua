"""Lift a cube with PyBullet's bundled Franka Panda, through a scripted Direct Control episode.

    uv run --no-project --python 3.11 --with rua --with pybullet \\
        examples/pybullet_panda/panda.py [out/]

Everything the sim needs comes with the ``pybullet`` wheel, which has no wheel for Python 3.12.
The script serves the arm as a gym env with ``GymBridge``, describes it to Direct Control with
a contract and ``ContractEmbodiment``, and plays four ``move`` calls the way a model would: over
the cube, down, grip, up. It prints each reply, the grade, and writes the camera frames to
``out/``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import pybullet as p
import pybullet_data
from fastmcp import Client
from gymnasium import spaces

from rua.direct import DirectControl, Task, grade, look_at_pose, read_settings
from rua.direct.recording import last_above_first
from rua.embodiments.contract import ContractEmbodiment
from rua.sim import GymBridge, RobotEndpoint

RATE = 15
SUBSTEPS = 16
IMAGE = 256
ARM = range(7)
FINGERS = (9, 10)
FINGER_OPEN_M = 0.04
HOME = (0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.8)
CUBE_HALF = 0.02
CUBE_XY = (0.5, 0.0)
EYE, TARGET = (1.1, -0.7, 0.7), (0.4, 0.0, 0.15)
LOW = [-2.9671, -1.8326, -2.9671, -3.1416, -2.9671, -0.0873, -2.9671, 0.0]
HIGH = [2.9671, 1.8326, 2.9671, 0.0, 2.9671, 3.8223, 2.9671, 1.0]
NAMES = [f"j{i}" for i in range(1, 8)] + ["grip"]
LIFT = Task("Lift the cube 5 cm.", last_above_first("privileged/cube_pos", index=2, rise=0.05))

CONTRACT = {
    "control_rate": RATE,
    "features": {
        "observation/front": {
            "role": "observation",
            "type": "rgb",
            "camera": {"mount": "world", "pose": look_at_pose(EYE, TARGET).tolist()},
        },
        "observation/state": {"role": "observation", "names": NAMES},
        "privileged/cube_pos": {"role": "privileged", "names": ["x", "y", "z"]},
        "action": {
            "role": "action",
            "type": "joint_pos",
            "names": NAMES,
            "stats": {"min": LOW, "max": HIGH},
        },
    },
}


class PandaLift(gymnasium.Env):  # type: ignore[type-arg]
    """The Panda on a plane with a cube. An action is seven joint targets and a grip, 0 to 1."""

    instruction = LIFT.instruction

    def __init__(self) -> None:
        self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1 / (RATE * SUBSTEPS), physicsClientId=self.client)
        p.loadURDF("plane.urdf", physicsClientId=self.client)
        self.arm = p.loadURDF(
            "franka_panda/panda.urdf", useFixedBase=True, physicsClientId=self.client
        )
        box = p.createCollisionShape(
            p.GEOM_BOX, halfExtents=[CUBE_HALF] * 3, physicsClientId=self.client
        )
        look = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[CUBE_HALF] * 3,
            rgbaColor=[0.9, 0.15, 0.1, 1],
            physicsClientId=self.client,
        )
        self.cube = p.createMultiBody(
            0.1, box, look, [*CUBE_XY, CUBE_HALF], physicsClientId=self.client
        )
        for body, link in [(self.cube, -1), *[(self.arm, f) for f in FINGERS]]:
            p.changeDynamics(body, link, lateralFriction=2.0, physicsClientId=self.client)
        self.action_space = spaces.Box(np.float32(LOW), np.float32(HIGH))
        self.observation_space = spaces.Dict(
            {
                "observation/front": spaces.Box(0, 255, (IMAGE, IMAGE, 3), np.uint8),
                "observation/state": spaces.Box(-10.0, 10.0, (8,), np.float32),
            }
        )
        self.actions: list[np.ndarray] = []

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        super().reset(seed=seed)
        for joint, angle in zip(ARM, HOME, strict=True):
            p.resetJointState(self.arm, joint, angle, physicsClientId=self.client)
        for finger in FINGERS:
            p.resetJointState(self.arm, finger, FINGER_OPEN_M, physicsClientId=self.client)
        p.resetBasePositionAndOrientation(
            self.cube, [*CUBE_XY, CUBE_HALF], [0, 0, 0, 1], physicsClientId=self.client
        )
        self.actions.clear()
        self._command(np.array([*HOME, 0.0]))
        return self._observation(), self._info()

    def step(self, action: Any) -> Any:
        row = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), LOW, HIGH)
        self.actions.append(row)
        self._command(row)
        return self._observation(), 0.0, False, False, self._info()

    def _command(self, row: np.ndarray) -> None:
        targets = [*row[:7]]
        p.setJointMotorControlArray(
            self.arm,
            [*ARM],
            p.POSITION_CONTROL,
            targets,
            forces=[87.0] * 7,
            physicsClientId=self.client,
        )
        finger = FINGER_OPEN_M * (1.0 - row[7])
        p.setJointMotorControlArray(
            self.arm,
            [*FINGERS],
            p.POSITION_CONTROL,
            [finger] * 2,
            forces=[40.0] * 2,
            physicsClientId=self.client,
        )
        for _ in range(SUBSTEPS):
            p.stepSimulation(physicsClientId=self.client)

    def _observation(self) -> dict[str, np.ndarray]:
        joints = [p.getJointState(self.arm, j, physicsClientId=self.client)[0] for j in ARM]
        opening = p.getJointState(self.arm, FINGERS[0], physicsClientId=self.client)[0]
        view = p.computeViewMatrix(EYE, TARGET, (0, 0, 1))
        projection = p.computeProjectionMatrixFOV(45, 1, 0.05, 5)
        rgba = p.getCameraImage(
            IMAGE, IMAGE, view, projection, renderer=p.ER_TINY_RENDERER, physicsClientId=self.client
        )[2]
        grip = 1.0 - opening / FINGER_OPEN_M
        return {
            "observation/front": np.reshape(rgba, (IMAGE, IMAGE, 4))[..., :3].astype(np.uint8),
            "observation/state": np.array([*joints, grip], dtype=np.float32),
        }

    def _info(self) -> dict[str, Any]:
        position, _ = p.getBasePositionAndOrientation(self.cube, physicsClientId=self.client)
        return {"privileged": {"cube_pos": np.array(position, dtype=np.float32)}}


ABOVE = {"j1": 0.1, "j2": 0.3, "j3": -0.1, "j4": -135.3, "j5": 0.0, "j6": 135.6, "j7": 45.0}
AT_CUBE = {"j1": 0.0, "j2": 27.7, "j3": 0.0, "j4": -135.2, "j5": 0.0, "j6": 162.8, "j7": 45.0}
CALLS: list[dict[str, Any]] = [
    {"keyframes": [{"t": 3.0, "arm": ABOVE}], "note": "Over the cube."},
    {"keyframes": [{"t": 2.0, "arm": AT_CUBE}], "note": "Down to the cube."},
    {"keyframes": [{"t": 1.0, "gripper": 1.0}], "note": "Close on it."},
    {"keyframes": [{"t": 2.0, "arm": ABOVE}], "note": "Lift."},
]


def fill(schema: dict[str, Any], value: Any) -> Any:
    if isinstance(value, dict) and "properties" in schema:
        listed = schema["properties"]
        return {**value, **{name: fill(sub, value.get(name)) for name, sub in listed.items()}}
    if isinstance(value, list) and "items" in schema:
        return [fill(schema["items"], item) for item in value]
    return value


async def play(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    contract = Path(tempfile.mkdtemp()) / "contract.json"
    contract.write_text(json.dumps(CONTRACT))
    sim = GymBridge(PandaLift, contract=contract)
    await sim.start()
    server = await sim.serve_control()
    endpoint = RobotEndpoint.remote("127.0.0.1", server.sockets[0].getsockname()[1])
    embodiment = ContractEmbodiment(
        CONTRACT, gripper=(0.0, 1.0), max_speed={"joint": math.pi, "grip": 2.0}
    )
    control = DirectControl(embodiment, settings=read_settings())
    control.attach(endpoint)
    await endpoint.start()
    try:
        capability = next(c for c in await endpoint.capabilities() if c.name == "control")
        await endpoint.reset()
        async with Client(capability.url) as client:
            tools = {tool.name: tool.input_schema for tool in await client.list_tools()}
            for number, call in enumerate(CALLS, start=1):
                result = await client.call_tool(
                    "move", fill(tools["move"], call), raise_on_error=False
                )
                for block in result.content:
                    if block.type == "text":
                        print(f"call {number}: {block.text}")
                    elif block.type == "image":
                        (out / f"call{number}.png").write_bytes(base64.b64decode(block.data))
        print(grade(LIFT, control.recording))
    finally:
        await endpoint.stop()
        server.close()
        await sim.stop()


if __name__ == "__main__":
    asyncio.run(play(Path(sys.argv[1] if len(sys.argv) > 1 else "out")))
