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

**rua lets AI agents control robots in simulation, and records every run so you can see what happened.**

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

## Features

- **Any simulator.** `attach_gym` serves a gym-style env, vectorized or not, as a HUD environment. The sim runs in its own process; `RobotBridge` is the base class for a custom one.
- **LLMs as robot controllers.** `DirectControl` serves the robot as a single MCP `move` tool with timed keyframes, checked for speed, reach, joint limits and self-collision. `CodeControl` serves the same checked moves to an LLM that writes Python.
- **Embodiments.** A built-in model of the YAM arm with a MuJoCo sim, `ContractEmbodiment` for any robot described only by its contract, and `Composite` for robots with several arms.
- **Telemetry.** Every run lands on its HUD trace: numeric state, every `move` request and per-camera H.264 video.
- **Eval interface.** The small `Robot` / `Agent` / `run` interface used by [rua-bench](https://pypi.org/project/rua-bench/), the benchmark for robot-use agents.

## Install

```bash
pip install rua
```

rua needs Python 3.11 or 3.12. Optional extras: `pip install "rua[yam]"` adds MuJoCo for the YAM reference arm sim, and `rua[perception]` is reserved for the Code Control perception services, which turn on by URL and need nothing extra today. To try an unreleased commit, install `"rua @ git+https://github.com/hud-evals/rua.git@<sha>"`.

## Quickstart

The smallest complete robot rollout: a simulated gripper, a HUD environment that serves it with direct control, and a scripted agent that moves it to a reward. It runs locally with no API key and no GPU.

**`sim.py`**, a bridge: three hooks and a contract describing the robot:

```python
import numpy as np

from rua.sim import RobotBridge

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
        self.state = np.asarray(action[0], dtype=np.float64)  # [N, A] -> this env's row
        self.success = bool(self.state[0] >= 0.5 and self.state[2] >= 0.9)

    def get_observation(self):
        data = {
            "observation/image": np.zeros((1, 64, 64, 3), dtype=np.uint8),
            "observation/state": self.state[None].astype(np.float32),
        }
        return data, np.array([self.success])
```

**`env.py`** serves the sim as a HUD environment with one task template, and gives the agent the `move` tool:

```python
import math

from hud import Environment

from rua.direct import DirectControl
from rua.embodiments.contract import ContractEmbodiment
from rua.sim import RobotEndpoint
from sim import CONTRACT, PointArm

env = Environment(name="arm")
sim = RobotEndpoint(PointArm).attach(env)
speeds = {"position": 0.5, "rotation": math.pi, "joint": math.pi}
embodiment = ContractEmbodiment(CONTRACT, gripper=(0.0, 1.0), max_speed=speeds)
DirectControl(embodiment).attach(sim)


@env.initialize
async def up() -> None:
    await sim.start()
    for capability in await sim.capabilities():
        env.add_capability(capability)


@env.shutdown
async def down() -> None:
    await sim.stop()


@env.template()
async def reach(max_ticks: int | None = 200):
    ep = await sim.reset(max_ticks=max_ticks)
    yield {"prompt": ep["prompt"]}
    yield await sim.result()
```

**`run.py`** plays two moves, as a tool-calling LLM would:

```python
import asyncio

from hud import Task
from hud.agents.base import Agent
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

MOVES = [
    {"keyframes": [{"t": 2.0, "arm": {"x": 0.5}}], "note": "reach x = 0.5"},
    {"keyframes": [{"t": 1.0, "gripper": 1.0}], "note": "close the gripper"},
]


class Scripted(Agent):
    async def __call__(self, run):
        control = await run.client.open("control")
        for move in MOVES:
            result = await control.call_tool("move", move)
            print(result.content[0].text)
        run.trace.content = "done"


async def main():
    trace = await rollout(Task(env="arm", id="reach"), Scripted(), runtime=LocalRuntime("env.py"))
    print("reward:", trace.reward)


asyncio.run(main())
```

```console
$ python run.py
[env] robot listening on ws://127.0.0.1:43991
{"status": "completed", "elapsed_s": 2.0, "steps": 20, "parts": {"arm": {"frame": "base", "pose": {"x": 0.5, "y": 0.0}, "gap": {"pos_mm": 0.0}}, "gripper": {"grip": 0.0}}}
{"status": "ended", "elapsed_s": 0.9, "steps": 9, "parts": {"arm": {"frame": "base", "pose": {"x": 0.5, "y": 0.0}}, "gripper": {"grip": 0.97, "gap": 0.03}}}
[env] result: success=True total_reward=0.000
reward: 1.0
```

With `HUD_API_KEY` set, the same run also streams its state, requests and video to a trace on [hud.ai](https://hud.ai). The [quickstart guide](https://docs.rua.hud.ai/start/quickstart) walks through each step.

## Let an LLM drive the robot

`DirectControl` gives an LLM one `move(keyframes, note)` tool. Each keyframe has a time `t` in seconds and targets for body parts such as `arm` and `gripper`. Every call is checked before it plays, and the reply carries the measured state and camera frames.

The [examples](https://github.com/hud-evals/rua/tree/main/examples) run a MuJoCo sim of the YAM arm. Save one call as `calls.json`:

```json
[{"keyframes": [{"t": 1.5, "arm": {"y": 0.1, "z": 0.08}}, {"t": 2.5, "gripper": 1.0}],
  "note": "move the hand left and down, then close the gripper"}]
```

```bash
pip install "rua[yam]"
python examples/yam_scripted.py calls.json out/   # writes replies.txt and camera PNGs
python examples/yam_llm.py claude-sonnet-4-6      # one LLM episode on HUD, needs HUD_API_KEY
```

A call that would break a joint limit or move too fast is vetoed with the reason, and nothing moves. On a machine with no display, set `MUJOCO_GL=egl`. See the [direct control guide](https://docs.rua.hud.ai/guides/direct-control) for spaces, units and settings.

> **Known limitation: the image horizon is Claude only.**
> `create_direct_agent` keeps only the camera images of the most recent turns (`image_turns`, 10 by default).
> OpenAI agents keep context server-side, so today they do NOT get the image memory limit and behave differently; fixing that needs a hud-python change.
> `create_direct_agent` raises `ValueError` for any other agent type unless `image_turns=None`, so the difference is never silent.

## Documentation

The full docs live at **[docs.rua.hud.ai](https://docs.rua.hud.ai)**, with their source in [`docs/`](https://github.com/hud-evals/rua/tree/main/docs):

- [Concepts](https://docs.rua.hud.ai/start/concepts): the sim process, the wire, and the control interfaces.
- [Guides](https://docs.rua.hud.ai/guides/serving-a-gym-env): serving a gym env, writing a bridge, direct and code control, recording traces, the rua-bench interface.
- [Reference](https://docs.rua.hud.ai/reference/interface): every public class, function and wire format.
- [Embodiment catalog](https://docs.rua.hud.ai/catalog): robot classes and the parts each one exposes.

rua is in alpha (version 0.2). rua runs robot-use agents that drive a robot through tools or code. It does not run robot policies itself. Interfaces may still change between minor versions.

## Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/hud-evals/rua/blob/main/CONTRIBUTING.md) for the dev setup, and [SECURITY.md](https://github.com/hud-evals/rua/blob/main/SECURITY.md) to report a vulnerability privately.

## License

Apache-2.0. See [LICENSE](https://github.com/hud-evals/rua/blob/main/LICENSE).
