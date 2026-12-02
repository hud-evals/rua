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

A robot-use agent (RUA) is a model that acts in the physical world through a robot: it looks at camera frames and joint state, and answers with motor commands. That model can be a robotics policy (a VLA such as OpenPI or a LeRobot checkpoint) or a frontier LLM that drives the robot through tools or code.

To measure and improve one, you need a world it can act in, reset and be graded in. For robots, that world is a simulator. rua is the layer between the simulator and the agent: it serves any gym-style sim as a [HUD](https://hud.ai) environment, lets a policy or an LLM drive it, and streams state, actions and camera video onto a replayable HUD trace.

```mermaid
flowchart LR
    subgraph AG["<b>agent</b>"]
        direction TB
        P["<b>policy</b><br/>RobotAgent"]
        L["<b>LLM</b><br/>tool calls or code"]
    end

    subgraph EN["<b>robot environment</b>"]
        direction TB
        DC["<b>DirectControl</b><br/>one move tool"]
        S["<b>simulator</b><br/>attach_gym / RobotBridge"]
        DC --> S
    end

    P <-->|"openpi/0 wire"| S
    L <-->|"mcp"| DC
    EN -->|"state, actions, video"| TR["<b>HUD trace</b>"]

    classDef node fill:#f4f0e8,stroke:#1a1511,stroke-width:1px,color:#1a1511;
    classDef sim fill:#f7e3ee,stroke:#1a1511,stroke-width:1px,color:#1a1511;
    class P,L,DC,TR node;
    class S sim;
    style AG fill:transparent,stroke:#a89a8c,stroke-width:1px;
    style EN fill:transparent,stroke:#a89a8c,stroke-width:1px;
```

## Features

- **Any simulator.** `attach_gym` serves a gym-style env, vectorized or not, as a HUD environment. The sim runs in its own process; `RobotBridge` is the base class for a custom one.
- **Robotics policies.** `RobotAgent` runs the control loop with action chunks. OpenPI and LeRobot policies are built in, and batching coalesces concurrent rollouts into one inference call.
- **LLMs as robot controllers.** `DirectControl` serves the robot as a single MCP `move` tool with timed keyframes, checked for speed, reach, joint limits and self-collision. `CodeControl` serves the same checked moves to an LLM that writes Python.
- **Embodiments.** A built-in model of the YAM arm with a MuJoCo sim, `ContractEmbodiment` for any robot described only by its contract, and `Composite` for robots with several arms.
- **Telemetry.** Every run lands on its HUD trace: numeric state, action chunks and per-camera H.264 video. Rollouts can also be saved as LeRobot v3 datasets.
- **Eval interface.** The small `Robot` / `Agent` / `run` interface used by [rua-bench](https://pypi.org/project/rua-bench/), the benchmark for robot-use agents.

## Install

```bash
pip install rua
```

rua needs Python 3.11 or 3.12. Optional extras: `pip install "rua[yam]"` adds MuJoCo for the YAM reference arm sim. To try an unreleased commit, install `"rua @ git+https://github.com/hud-evals/rua.git@<sha>"`.

## Quickstart

The smallest complete robot rollout: a one-dimensional sim, a HUD environment that serves it, and a scripted policy that drives it to a reward. It runs locally with no API key and no GPU.

**`sim.py`**, any object with gym's `reset` / `step` / `close`:

```python
import numpy as np
from gymnasium import spaces


class Reach1D:
    """A point on a line that must reach a goal."""

    metadata = {"render_fps": 10}
    action_space = spaces.Box(-0.1, 0.1, shape=(1,), dtype=np.float32)
    task_description = "move the point to the goal"

    def __init__(self, goal: float = 0.5):
        self.goal = goal

    def reset(self, seed=None, options=None):
        self.x = 0.0
        return self._obs(), {}

    def step(self, action):
        self.x += float(np.clip(action[0], -0.1, 0.1))
        reached = abs(self.x - self.goal) < 0.01
        return self._obs(), -abs(self.x - self.goal), reached, False, {"success": reached}

    def close(self):
        pass

    def _obs(self):
        return {"state": np.array([self.x, self.goal], dtype=np.float32)}


def make_env(goal: float = 0.5):
    return Reach1D(goal)
```

**`env.py`** serves the sim as a HUD environment with one task template:

```python
from hud import Environment

from rua.environment import attach_gym
from sim import make_env

env = Environment(name="reach")
sim = attach_gym(env, make_env)


@env.template()
async def reach(goal: float = 0.5):
    ep = await sim.reset(goal=goal)
    yield {"prompt": ep["prompt"]}
    yield await sim.result()
```

**`run.py`** drives it with a scripted policy:

```python
import asyncio

import numpy as np
from hud import Task
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.agents import Adapter, Model, RobotAgent


class StateAdapter(Adapter):
    def adapt_observation(self, obs, prompt):
        return np.asarray(obs["data"][self.state_key])[None]


class GoToGoal(Model):
    def infer(self, batch):
        x, goal = batch[0]
        step = np.clip((goal - x) / 5, -0.1, 0.1)
        return np.full((1, 5, 1), step, dtype=np.float32)  # 5-step action chunk


class ReachAgent(RobotAgent):
    max_steps = 100

    def __init__(self):
        super().__init__()
        self.model, self.adapter = GoToGoal(), StateAdapter()


async def main():
    task = Task(env="reach", id="reach", args={"goal": 0.5})
    trace = await rollout(task, ReachAgent(), runtime=LocalRuntime("env.py"))
    print("reward:", trace.reward)


asyncio.run(main())
```

```console
$ python run.py
[env] robot listening on ws://127.0.0.1:34811
[agent] episode started: 'move the point to the goal'
[agent] stopped at step 5
[env] result: success=True total_reward=-1.000
reward: 1.0
```

With `HUD_API_KEY` set, the same run also streams its state, actions and video to a trace on [hud.ai](https://hud.ai). The [quickstart guide](https://docs.rua.hud.ai/start/quickstart) walks through each step.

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

- [Concepts](https://docs.rua.hud.ai/start/concepts): the sim process, the wire, and the agent loop.
- [Guides](https://docs.rua.hud.ai/guides/serving-a-gym-env): serving a gym env, writing a bridge, running a policy, direct and code control, recording traces, the rua-bench interface.
- [Reference](https://docs.rua.hud.ai/reference/interface): every public class, function and wire format.
- [Embodiment catalog](https://docs.rua.hud.ai/catalog): robot classes and the parts each one exposes.

rua is in alpha (version 0.2). Interfaces may still change between minor versions.

## Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](https://github.com/hud-evals/rua/blob/main/CONTRIBUTING.md) for the dev setup, and [SECURITY.md](https://github.com/hud-evals/rua/blob/main/SECURITY.md) to report a vulnerability privately.

## License

Apache-2.0. See [LICENSE](https://github.com/hud-evals/rua/blob/main/LICENSE).
