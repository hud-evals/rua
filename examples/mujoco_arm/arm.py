"""Lift a cube with a small arm written in MuJoCo XML, through a scripted Direct Control episode.

    MUJOCO_GL=egl uv run --no-project --with rua --with mujoco examples/mujoco_arm/arm.py [out/]

The arm is declared in this file, so the only install is the ``mujoco`` wheel. The script serves
it as a gym env with ``GymBridge``, describes it to Direct Control with a contract and
``ContractEmbodiment``, and plays four ``move`` calls the way a model would: over the cube,
down, grip, up. It prints each reply and the grade, and writes the camera frames to ``out/``.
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
import mujoco
import numpy as np
from fastmcp import Client
from gymnasium import spaces

from rua.direct import DirectControl, Task, grade, look_at_pose, read_settings
from rua.direct.recording import last_above_first
from rua.embodiments.contract import ContractEmbodiment
from rua.sim import GymBridge, RobotEndpoint

RATE = 15
IMAGE = 256
EYE, TARGET = (0.95, -0.75, 0.6), (0.3, 0.0, 0.1)
CUBE_XY = (0.4, 0.0)
FINGER_OPEN_M = 0.04
JOINTS = ("j1", "j2", "j3", "j4")
HOME = (0.0, -0.3, 0.3, 1.2)
LOW = [-math.pi, -1.57, -2.6, -2.0, 0.0]
HIGH = [math.pi, 1.57, 2.6, 2.0, 1.0]
NAMES = [*JOINTS, "grip"]
LIFT = Task("Lift the cube 5 cm.", last_above_first("privileged/cube_pos", index=2, rise=0.05))

ARM_XML = f"""
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <visual><global offwidth="{IMAGE}" offheight="{IMAGE}"/></visual>
  <default>
    <joint damping="2" armature="0.05"/>
    <position kp="200" kv="12"/>
    <geom friction="1.5 0.05 0.01"/>
  </default>
  <worldbody>
    <light pos="0.5 -0.5 2" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba="0.85 0.85 0.85 1"/>
    <body name="focus" pos="{TARGET[0]} {TARGET[1]} {TARGET[2]}"/>
    <camera name="front" pos="{EYE[0]} {EYE[1]} {EYE[2]}" fovy="45"
            mode="targetbody" target="focus"/>
    <geom type="cylinder" size="0.07 0.05" pos="0 0 0.05" rgba="0.3 0.3 0.35 1"/>
    <body name="shoulder" gravcomp="1" pos="0 0 0.1">
      <joint name="j1" axis="0 0 1" range="-3.14 3.14"/>
      <geom type="capsule" fromto="0 0 0.04 0 0 0.2" size="0.035" rgba="0.2 0.4 0.8 1"/>
      <body name="upper" gravcomp="1" pos="0 0 0.2">
        <joint name="j2" axis="0 1 0" range="-1.57 1.57"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.03" rgba="0.2 0.4 0.8 1"/>
        <body name="fore" gravcomp="1" pos="0.3 0 0">
          <joint name="j3" axis="0 1 0" range="-2.6 2.6"/>
          <geom type="capsule" fromto="0 0 0 0.25 0 0" size="0.025" rgba="0.2 0.4 0.8 1"/>
          <body name="hand" gravcomp="1" pos="0.25 0 0">
            <joint name="j4" axis="0 1 0" range="-2 2"/>
            <geom type="box" size="0.02 0.06 0.02" pos="0.02 0 0" rgba="0.3 0.3 0.35 1"/>
            <site name="tip" pos="0.115 0 0"/>
            <body name="left" pos="0.07 0 0">
              <joint name="left" type="slide" axis="0 1 0" range="0 {FINGER_OPEN_M}"/>
              <geom type="box" size="0.035 0.005 0.012" pos="0.035 0.005 0"/>
            </body>
            <body name="right" pos="0.07 0 0">
              <joint name="right" type="slide" axis="0 -1 0" range="0 {FINGER_OPEN_M}"/>
              <geom type="box" size="0.035 0.005 0.012" pos="0.035 -0.005 0"/>
            </body>
          </body>
        </body>
      </body>
    </body>
    <body name="cube" pos="{CUBE_XY[0]} {CUBE_XY[1]} 0.02">
      <freejoint/>
      <geom type="box" size="0.02 0.02 0.02" mass="0.05" rgba="0.9 0.15 0.1 1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="j1"/><position joint="j2"/><position joint="j3"/><position joint="j4"/>
    <position joint="left" ctrlrange="0 {FINGER_OPEN_M}" kp="400" forcerange="-15 15"/>
    <position joint="right" ctrlrange="0 {FINGER_OPEN_M}" kp="400" forcerange="-15 15"/>
  </actuator>
</mujoco>
"""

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


class ArmLift(gymnasium.Env):  # type: ignore[type-arg]
    """The arm and a cube. An action is four joint targets in radians and a grip, 0 to 1."""

    instruction = LIFT.instruction

    def __init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(ARM_XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, IMAGE, IMAGE)
        self.substeps = round(1 / (RATE * self.model.opt.timestep))
        self.action_space = spaces.Box(np.float32(LOW), np.float32(HIGH))
        self.observation_space = spaces.Dict(
            {
                "observation/front": spaces.Box(0, 255, (IMAGE, IMAGE, 3), np.uint8),
                "observation/state": spaces.Box(-10.0, 10.0, (5,), np.float32),
            }
        )

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:4] = HOME
        self.data.ctrl[:4] = HOME
        self.data.ctrl[4:] = FINGER_OPEN_M
        self.data.qpos[4:6] = FINGER_OPEN_M
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._info()

    def step(self, action: Any) -> Any:
        row = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), LOW, HIGH)
        self.data.ctrl[:4] = row[:4]
        self.data.ctrl[4:] = FINGER_OPEN_M * (1.0 - row[4])
        mujoco.mj_step(self.model, self.data, self.substeps)
        return self._observation(), 0.0, False, False, self._info()

    def _observation(self) -> dict[str, np.ndarray]:
        self.renderer.update_scene(self.data, camera="front")
        grip = 1.0 - self.data.qpos[4:6].mean() / FINGER_OPEN_M
        return {
            "observation/front": self.renderer.render(),
            "observation/state": np.array([*self.data.qpos[:4], grip], dtype=np.float32),
        }

    def _info(self) -> dict[str, Any]:
        cube = self.data.body("cube").xpos
        return {"privileged": {"cube_pos": np.array(cube, dtype=np.float32)}}


def fill(schema: dict[str, Any], value: Any) -> Any:
    if isinstance(value, dict) and "properties" in schema:
        listed = schema["properties"]
        return {**value, **{name: fill(sub, value.get(name)) for name, sub in listed.items()}}
    if isinstance(value, list) and "items" in schema:
        return [fill(schema["items"], item) for item in value]
    return value


ABOVE = {"j1": 0.0, "j2": -47.2, "j3": 85.5, "j4": 51.7}
AT_CUBE = {"j1": 0.0, "j2": -11.8, "j3": 76.6, "j4": 25.2}
CALLS: list[dict[str, Any]] = [
    {"keyframes": [{"t": 3.0, "arm": ABOVE}], "note": "Over the cube."},
    {"keyframes": [{"t": 2.0, "arm": AT_CUBE}], "note": "Down to the cube."},
    {"keyframes": [{"t": 1.0, "gripper": 1.0}], "note": "Close on it."},
    {"keyframes": [{"t": 2.0, "arm": ABOVE}], "note": "Lift."},
]


async def play(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    contract = Path(tempfile.mkdtemp()) / "contract.json"
    contract.write_text(json.dumps(CONTRACT))
    sim = GymBridge(ArmLift, contract=contract)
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
