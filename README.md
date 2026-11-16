# rua

The eval interface for [rua-bench](https://pypi.org/project/rua-bench/), a benchmark for robot-use agents (RUA): LLM agents that control a robot through tool calls.

`rua` is a helper for rua-bench. It defines how the agent under evaluation and a benchmark task talk to each other: the task's robot exposes tools and returns observations, the agent picks the next tool call, and `run` plays one episode. rua-bench then scores the episodes across a suite.

This is an early release. It defines the interface and the episode loop; the rua-bench tasks and model-backed agents will follow.

## Install

```bash
pip install rua
```

## Use

A task implements `Robot`:

```python
from rua import Action, Observation, Tool

class Slider:
    """A one-axis robot that must reach x = 3."""

    def tools(self):
        return [Tool("move_by", "Move along x", {"type": "object", "properties": {"dx": {"type": "number"}}})]

    def reset(self):
        self.x = 0.0
        return Observation(text="x=0.0")

    def step(self, action: Action):
        self.x += action.args["dx"]
        reached = self.x == 3.0
        return Observation(text=f"x={self.x}", done=reached, success=reached or None)
```

Run an agent against it. `ScriptedAgent` replays fixed actions; any object with an `act(observation, tools)` method works, including one that calls an LLM:

```python
from rua import ScriptedAgent, run

agent = ScriptedAgent([Action("move_by", {"dx": 1.0}), Action("move_by", {"dx": 2.0})])
trajectory = run(agent, Slider())

trajectory.success        # True
len(trajectory.steps)     # 2
trajectory.last.text      # "x=3.0"
```

An episode ends when the robot reports `done`, the agent returns `None`, or `max_steps` is reached. `run` raises `ValueError` if the agent calls a tool the robot does not offer.

## Scoring with rua-bench

Each trajectory becomes one rua-bench `Episode`:

```python
from rua_bench import Episode, Suite, score

suite = Suite("demo", ("slider",))
print(score(suite, [Episode("slider", trajectory.success)]))
```
