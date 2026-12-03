<p align="center">
  <a href="https://rua.hud.ai">
    <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/banner.jpg" alt="rua: a research-first group for robot-use agents by hud ai" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://pypi.org/project/rua/"><img src="https://img.shields.io/pypi/v/rua?color=bb086f" alt="PyPI"></a>
  <a href="https://pypi.org/project/rua/"><img src="https://img.shields.io/pypi/pyversions/rua" alt="Python versions"></a>
  <a href="https://github.com/hud-evals/rua/actions/workflows/ci.yml"><img src="https://github.com/hud-evals/rua/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/hud-evals/rua/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
  <a href="https://docs.rua.hud.ai"><img src="https://img.shields.io/badge/docs-docs.rua.hud.ai-bb086f" alt="Docs"></a>
  <a href="https://discord.gg/wkjtmHYYjm"><img src="https://img.shields.io/badge/discord-join-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
</p>

<p align="center">
  <a href="https://docs.rua.hud.ai"><b>Docs</b></a> ·
  <a href="https://rua.hud.ai"><b>Website</b></a> ·
  <a href="https://pypi.org/project/rua/"><b>PyPI</b></a> ·
  <a href="https://hud.ai"><b>HUD</b></a>
</p>

**Turn any Gym environment into a rua environment, and let an LLM drive it with Direct Control.**

`attach_gym` serves a Gymnasium-style env as a [HUD](https://hud.ai) environment. Direct Control gives the agent one `move` tool that checks every call before it plays, and rua records every run so you can see what happened.

A robot-use agent (RUA) is a model that acts in the physical world through a robot: it looks at camera frames and joint state, and answers with motor commands. rua serves a robot as tools, so a frontier LLM can drive it by calling a tool or by writing code.

To measure and improve one, you need a world it can act in, reset and be graded in. For robots, that world is a simulator. rua is the layer between the simulator and the agent: it serves a robot sim as a [HUD](https://hud.ai) environment, lets an LLM drive it, checks every move before it plays, and streams state, requests and camera video onto a replayable HUD trace.

```mermaid
flowchart LR
    subgraph AG["<b>agent</b>"]
        L["<b>LLM</b><br/>tool calls or code"]
    end

    subgraph EN["<b>robot environment</b>"]
        direction TB
        DC["<b>DirectControl / CodeControl</b><br/>checked moves"]
        S["<b>simulator</b><br/>RobotBridge / attach_gym"]
        DC -->|"rua/0 wire"| S
    end

    L <-->|"mcp"| DC
    EN -->|"state, requests, video"| TR["<b>HUD trace</b>"]

    classDef node fill:#f4f0e8,stroke:#1a1511,stroke-width:1px,color:#1a1511;
    classDef sim fill:#f7e3ee,stroke:#1a1511,stroke-width:1px,color:#1a1511;
    class L,DC,TR node;
    class S sim;
    style AG fill:transparent,stroke:#a89a8c,stroke-width:1px;
    style EN fill:transparent,stroke:#a89a8c,stroke-width:1px;
```

## Control any embodiment

rua serves every robot class the same way, as tools. Each clip is a camera view from an agent's recorded run on a HUD trace.

<table>
  <tr>
    <td align="center" valign="top" width="50%" colspan="2">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/drone.webp" alt="Chase camera and drone camera side by side as a drone flies down a street to a parked SUV" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/drone"><b>Drone</b></a><br>Flies down a street to a parked SUV.</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/car.webp" alt="A car's front camera driving through a CARLA town" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/mobile-base"><b>Car</b></a><br>Drives a route in CARLA.</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/single-arm-robodojo.webp" alt="A single arm's head camera over a conveyor in RoboDojo" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/single-arm"><b>Single arm</b></a><br>Reaches in to pick from a conveyor in RoboDojo.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/humanoid-g1.webp" alt="A Unitree G1 humanoid walking to a box" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/humanoid"><b>Humanoid</b></a><br>A Unitree G1 walks to a box and presses the button.</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/bimanual-aloha.webp" alt="Overhead and wrist cameras of an ALOHA bimanual robot inserting a peg" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/bimanual"><b>Bimanual</b></a><br>ALOHA's two arms insert a peg.</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/dexterous-hand.webp" alt="A Panda arm with an Allegro hand lifting an object" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/dexterous-hand"><b>Dexterous hand</b></a><br>A Panda arm with an Allegro hand lifts an object.</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/mobile-manipulator.webp" alt="A RoboCasa mobile manipulator moving an item from a counter to a cabinet" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/mobile-manipulator"><b>Mobile manipulator</b></a><br>A RoboCasa robot moves an item from counter to cabinet.</sub>
    </td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/legged-go2.webp" alt="A Unitree Go2 quadruped walking to a red marker" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/legged"><b>Legged</b></a><br>A Unitree Go2 walks to a red marker.</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/upper-body-g2.webp" alt="An AgiBot G2 upper body straightening an object" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/upper-body"><b>Upper body</b></a><br>An AgiBot G2 straightens an object.</sub>
    </td>
    <td align="center" valign="top" width="25%">
      <img src="https://raw.githubusercontent.com/hud-evals/rua/main/.github/assets/demos/robolab-wrist.webp" alt="A single arm's wrist camera stacking bowls in RoboLab" width="100%"><br>
      <sub><a href="https://docs.rua.hud.ai/catalog/single-arm"><b>Single arm</b></a><br>Stacks bowls in RoboLab, from the wrist camera.</sub>
    </td>
    <td align="center" valign="middle" width="25%">
      <sub><a href="https://docs.rua.hud.ai/catalog"><b>All embodiments</b></a><br>Every robot class and the parts it exposes.</sub>
    </td>
  </tr>
</table>

## Direct control

**Direct control serves a robot as one `move` tool: the agent says where each body part should be and when, rua checks the move, plays it, and replies with what the robot did.**

<p align="center">
  <img src="https://raw.githubusercontent.com/hud-evals/rua/main/docs/images/interfaces/direct-control-keyframes.svg" alt="A side view of the hand following one smooth curve through three keyframes: lift, carry over the plate, lower and close." width="640">
</p>

## Install

```bash
pip install rua
```

rua needs Python 3.11 or 3.12. `pip install "rua[sim]"` adds MuJoCo for the built-in YAM arm sim.

To have a coding agent (Cursor, Claude Code, Codex) turn a Gym env into a rua environment, install the [`/rua` skill](https://github.com/hud-evals/rua/blob/main/skills/rua/SKILL.md) with `npx skills add hud-evals/rua --skill rua`.

## Example

A toy gripper, a HUD environment that serves it with direct control, and a scripted agent that calls the tools as an LLM would. It runs on a CPU with no API key.

```python
import asyncio

import numpy as np
from hud import Environment, Task
from hud.agents.base import Agent
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.direct import DirectControl, read_settings
from rua.embodiments.contract import ContractEmbodiment
from rua.sim import RobotBridge, RobotEndpoint

CONTRACT = {
    "control_rate": 10,
    "features": {
        "observation/image": {"role": "observation", "type": "rgb"},
        "observation/state": {"role": "observation", "names": ["x", "y", "grip"]},
        "action": {
            "role": "action",
            "type": "ee_abs",
            "names": ["x", "y", "grip"],
            "stats": {"min": [-1.0, -1.0, 0.0], "max": [1.0, 1.0, 1.0]},
        },
    },
}


class PointArm(RobotBridge):
    """A gripper that tracks its commanded (x, y) exactly; success is x >= 0.5 with grip closed."""

    def __init__(self) -> None:
        super().__init__()
        self.contract = CONTRACT
        self.state = np.zeros(3)

    def reset(self, **task_args) -> str:
        self.state = np.zeros(3)
        self.success = False
        return "move x to 0.5, then close the gripper"

    def step(self, action) -> None:
        self.state = np.asarray(action[0], dtype=np.float64)
        self.success = bool(self.state[0] >= 0.5 and self.state[2] >= 0.9)

    def get_observation(self):
        data = {
            "observation/image": np.zeros((1, 64, 64, 3), dtype=np.uint8),
            "observation/state": self.state[None].astype(np.float32),
        }
        return data, np.array([self.success])


env = Environment(name="arm")
sim = RobotEndpoint(PointArm).attach(env)
speeds = {"position": 0.5, "grip": 2.0}
embodiment = ContractEmbodiment(CONTRACT, gripper=(0.0, 1.0), max_speed=speeds)
DirectControl(embodiment, settings=read_settings({"max_call_s": 5})).attach(sim)


@env.initialize
async def up() -> None:
    await sim.start()
    for capability in await sim.capabilities():
        env.add_capability(capability)


@env.shutdown
async def down() -> None:
    await sim.stop()


@env.template()
async def reach():
    ep = await sim.reset()
    yield {"prompt": ep["prompt"]}
    yield await sim.result()


class Scripted(Agent):
    async def __call__(self, run):
        control = await run.client.open("control")
        print([tool.name for tool in await control.list_tools()])
        moves = [
            {"keyframes": [{"t": 2.0, "arm": {"x": 0.5}}], "note": "reach x = 0.5"},
            {"keyframes": [{"t": 1.0, "gripper": 1.0}], "note": "close the gripper"},
        ]
        for move in moves:
            result = await control.call_tool("move", move)
            print(result.content[0].text)
        await control.call_tool("done", {"reason": "reached and gripped"})


async def main():
    trace = await rollout(Task(env="arm", id="reach"), Scripted(), runtime=LocalRuntime(env))
    print("reward:", trace.reward)


if __name__ == "__main__":
    asyncio.run(main())
```

Run `python arm.py`. Next to the sim's log lines it prints:

```console
['move', 'done']
{"status": "completed", "elapsed_s": 2.0, "steps": 20, "parts": {"arm": {"frame": "base", "pose": {"x": 0.5, "y": 0.0}, "gap": {"pos_mm": 0.0}}, "gripper": {"grip": 0.0}}}
{"status": "ended", "elapsed_s": 0.9, "steps": 9, "parts": {"arm": {"frame": "base", "pose": {"x": 0.5, "y": 0.0}}, "gripper": {"grip": 0.97, "gap": 0.03}}}
reward: 1.0
```

The second reply is `ended` because the task succeeded while that move played.

## What the agent sees and calls

| Tool | Arguments | Effect |
|------|-----------|--------|
| `move` | `keyframes`, `note` | Each keyframe has a time `t` in seconds and a target for each part it moves, such as `arm` and `gripper`. One smooth curve passes through all of them. A part left out keeps its last command. |
| `done` | `reason` | Ends the agent's moves: a later `move` is refused. |

- **A reply** opens with JSON: the call's `status`, and each part's measured state and its gap to the target. A camera frame follows for each camera.
- **A veto** comes back as the reply, with the reason, and nothing moves. Every call is checked against the robot's speed limits before it plays. `YamEmbodiment` also checks reach, joint limits and self-collision.
- **Settings** are the tunable factors of the interface, such as `max_call_s`, `notes` and `frame_history`. `rua.direct.SETTINGS` holds the defaults, and each is set by the `settings=` argument of `DirectControl` or by a `RUA_DC_<NAME>` variable. `read_settings` resolves them and raises on a name or value it does not know.
- **A real LLM** drives the same tools through `create_direct_agent`, which takes a model from the HUD gateway and needs `HUD_API_KEY`. `examples/yam_llm.py` runs one episode on the YAM arm.

The [direct control guide](https://docs.rua.hud.ai/guides/direct-control) covers spaces, units and settings, and the [reference](https://docs.rua.hud.ai/reference/direct-control) every reply and veto.

## Also in rua

- **[Embodiments](https://docs.rua.hud.ai/catalog).** The YAM arm with a MuJoCo sim, `ContractEmbodiment` for any robot described by its contract, and `Composite` for robots with several arms.
- **[Any simulator](https://docs.rua.hud.ai/guides/serving-a-gym-env).** `attach_gym` serves a gym-style env as a HUD environment, and [`RobotBridge`](https://docs.rua.hud.ai/guides/writing-a-bridge) is the base class for a custom sim.
- **[Telemetry](https://docs.rua.hud.ai/guides/recording-traces).** With `HUD_API_KEY` set, every run lands on its HUD trace: numeric state, every `move` request and per-camera video.

## Documentation

Everything is at **[docs.rua.hud.ai](https://docs.rua.hud.ai)**, with the source in [`docs/`](https://github.com/hud-evals/rua/tree/main/docs): [quickstart](https://docs.rua.hud.ai/start/quickstart), [concepts](https://docs.rua.hud.ai/start/concepts), [guides](https://docs.rua.hud.ai/guides/direct-control) and [reference](https://docs.rua.hud.ai/reference/direct-control).

rua is in alpha (version 0.2): interfaces may still change between minor versions. It runs robot-use agents that drive a robot through tools, and does not run robot policies itself.

## Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/hud-evals/rua/blob/main/CONTRIBUTING.md) for the dev setup, and [SECURITY.md](https://github.com/hud-evals/rua/blob/main/SECURITY.md) to report a vulnerability privately.

## License

Apache-2.0. See [LICENSE](https://github.com/hud-evals/rua/blob/main/LICENSE).
