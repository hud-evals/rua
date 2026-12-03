---
name: rua
description: Turn a Gymnasium (gym-style) simulator env into a rua robot environment and let an LLM drive it with Direct Control, the `move` tool. Use when the user wants to serve a gym env with rua, write a rua `contract.json`, use `attach_gym`, `DirectControl` or `ContractEmbodiment`, run and check a robot episode, record rua traces on HUD, or fix a rua error.
---

# rua: serve a gym env and drive it with Direct Control

rua serves a robot simulator as a HUD environment, and Direct Control gives an LLM one tool, `move`: the agent
says where each body part should be and when, rua checks the move against the robot's limits, plays it on the
sim, and replies with what the robot did. This guide takes a plain gym env to a working `move` call.

This guide matches rua 0.2.4 and later. Docs: https://docs.rua.hud.ai. Source: https://github.com/hud-evals/rua.

## What you build

Next to the user's env file, in one directory, you add three files. You do not change the env itself.

| File | What it is |
|------|------------|
| `contract.json` | Describes the env's observations and, for Direct Control, what an action means. You write it by hand. |
| `env.py` | The HUD environment: `attach_gym`, `ContractEmbodiment`, `DirectControl`, and a task template. |
| `run.py` | A scripted agent that calls `move`, so you can check the whole path with no model and no API key. |

Work in that directory and run every command from it.

## 1. Install

rua needs Python 3.11 or 3.12. Use a fresh virtual environment.

```bash
uv venv -p 3.12 && uv pip install -p .venv/bin/python rua        # with uv (or "rua==0.2.4")
python3.12 -m venv .venv && .venv/bin/pip install rua             # without uv
.venv/bin/python -c "import rua.sim, rua.direct; print('ok')"
uv pip show -p .venv/bin/python rua                               # or: .venv/bin/pip show rua
```

The version must be 0.2.4 or later; to pin it, install `rua==0.2.4`. If `python -m venv` fails with
`ensurepip is not available`, use `uv`. Use `.venv/bin/python` for every command below, or activate the venv
with `source .venv/bin/activate`.

The `rua` 0.0.1 release on PyPI is an old eval-interface package without any of this: if `pip show` says 0.0.1,
install `rua>=0.2.4`. `pip install rua` brings `hud` and `gymnasium`. No GPU, API key or MuJoCo is needed.

## 2. Look at the env before you write anything

Run a few steps and write down what the env gives you. You need all of these for the contract:

```python
import numpy as np
from my_env import MyEnv            # the user's env or factory

env = MyEnv()
obs, info = env.reset(seed=0)
print("observation:", type(obs), obs if not isinstance(obs, dict) else {k: np.shape(v) for k, v in obs.items()})
print("action space:", env.action_space)          # shape, low, high
print("fps:", env.metadata.get("render_fps"))
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print("reward", reward, "terminated", terminated, "info", info)
```

Read `step` as well as the spaces: the action's meaning, units and how it becomes the robot's pose are in
there. Answer these:

1. **What does each action value mean?** Direct Control needs one of: an absolute end-effector position
   (`ee_abs`), a per-step change in it (`ee_del`), or absolute joint positions (`joint_pos`). The action must be
   in **metres in the robot's base frame** for the first two, and in **radians** for joints. If the env takes
   normalized values (for example `[-1, 1]` that the env scales), wrap the env in a small `gymnasium.Wrapper`
   that converts to metres, and serve the wrapper. Do not invent units in the contract.
2. **Which observation values are the robot's own pose?** Direct Control needs the current pose each tick, in
   the same layout as the action (same columns, same units), as absolute values even when the action is a
   delta. If the observation holds more than the pose (velocities, a goal), you slice the pose out with `state=`.
3. **How does the env report success?** rua reads `info["success"]`, `info["is_success"]` or
   `info["task_success"]`. Without one, the episode is graded on summed reward instead.
4. **What is the control rate?** The rate the env is stepped at, in Hz. rua reads `metadata["render_fps"]`,
   else defaults to 10.
5. **Is there a gripper?** A gripper is a column whose name contains `grip`, and you need its open and closed
   values.

## 3. Serve it with `attach_gym`

`attach_gym(env, target)` runs the gym env in its own sim process and publishes it as the environment's
`robot` capability. It needs only `reset`, `step` and `close` from the env.

The target is one of:

| Target | Example |
|--------|---------|
| A module-level factory or class | `attach_gym(env, make_env)` or `attach_gym(env, MyEnv)` |
| A gymnasium registry id | `attach_gym(env, "CartPole-v1")` |
| A constructed registry env | `attach_gym(env, gym.make("CartPole-v1"))` |

Only text crosses into the sim process, so a lambda, a nested function, or an env that was not made from the
registry raises `ValueError: attach_gym factory must be a module-level callable` (or `has no registry spec`).
Define the factory at module level in a file the sim process can import by path. A factory parameter with no
default and no `attach_gym(env, target, name=value)` default raises
`RuntimeError: env build args [...] have no default`: give it a default.

Arguments a template passes to `sim.reset(...)` are either **build args** (the factory's own parameters; a
change rebuilds the env) or **episodic args** (everything else: `seed` goes to `env.reset(seed=...)`, the rest
to `env.reset(options={...})`).

Observations: a dict observation is flattened to slash-separated keys (`{"obs": {"cam": ...}}` is `obs/cam`).
A non-dict observation is one feature named `obs`. Each leaf is a camera if it is channel-last with rank 3 and a
last dimension of 1, 3 or 4, state if it is numeric with rank 1 or less, and dropped otherwise. The sim reshapes
each action to the env's `action_space.shape`.

The prompt the agent sees is the env's `cfg.task_description`, `cfg.instruction`, `task_description` or
`instruction` (a non-empty string, first found). Otherwise it is a list of the task args, or `run the task`.
A docstring is not used. If the agent needs to know the goal and the env has no such attribute, do not edit the env: subclass it in a
file of its own next to it (the sim process imports the factory by path, so it cannot live in `env.py`) and
serve the subclass:

```python
class MyEnvWithPrompt(MyEnv):
    task_description = "Move the gripper to the target, then close it."
```

## 4. Write `contract.json`

`attach_gym` loads `contract.json` (resolved against the sim process's working directory, so pass an absolute
path) and skips its own probe. If the file does not exist, the sim builds the env once, derives a minimal
contract and **writes** it there. The derived contract names features and columns but cannot say what the action
means, so Direct Control rejects it. If you are unsure which observation keys the sim sees, derive one first:
serve the wire-only `env.py` from section 5 (no `contract.json` yet) and run `run.py` with an agent that does
nothing (`async def __call__(self, run): run.trace.content = "done"`). The sim prints
`[env] wrote .../contract.json`, and the file lists every observation feature and action column. Then rewrite it.

An existing `contract.json` always wins. If a derived file is in the way, overwrite it.

To fill it in from the env you inspected in section 2:

- `control_rate`: the env's step rate in Hz.
- Observation features: one per observation leaf, keyed by its flattened name. `names` has one entry per value,
  so the list is as long as that leaf's vector.
- Action `names`: one per column of `action_space`, in order, named for what the column is (`x`, `y`, `z`,
  `grip`, ...).
- Action `stats`: `min` is `action_space.low` and `max` is `action_space.high`, as lists with one value per column.
- Action `type`: from question 1 in section 2.

A complete contract for an env with the dict observation `{"hand": (3,), "goal": (3,)}` and an absolute hand
position action `[x, y, z]` in metres:

```json
{
  "control_rate": 10,
  "features": {
    "hand": {"role": "observation", "names": ["x", "y", "z"]},
    "goal": {"role": "observation", "names": ["goal_x", "goal_y", "goal_z"]},
    "action": {
      "role": "action",
      "type": "ee_abs",
      "names": ["x", "y", "z"],
      "stats": {"min": [-0.5, -0.5, -0.5], "max": [0.5, 0.5, 0.5]}
    }
  }
}
```

With a gripper the action has one more column, for example `"names": ["x", "y", "grip"]` with `0.0` and `1.0`
as the grip's `min` and `max`; then `ContractEmbodiment` also needs `gripper=` and a `grip` speed (section 5).
`gripper=(open, closed)` are the grip column's values for open and closed, normally its `min` and `max`.

For a `joint_pos` action, use `"type": "joint_pos"`, any `names` (`q1`, `q2`), and `stats` in radians:

```json
"action": {"role": "action", "type": "joint_pos", "names": ["q1", "q2"],
           "stats": {"min": [-2.0, -2.5], "max": [2.0, 2.5]}}
```

For a full pose action `[x, y, z, roll, pitch, yaw]`, name the rotation columns as an euler block, in the order
roll, pitch, yaw, with radian `stats`; bare `roll`, `pitch`, `yaw` are not recognised. The agent then sets
`roll`, `pitch` and `yaw` in `move`, in degrees:

```json
"action": {"role": "action", "type": "ee_abs",
           "names": ["x", "y", "z", "ee_euler.x", "ee_euler.y", "ee_euler.z"],
           "stats": {"min": [-0.6, -0.6, 0.0, -3.14, -1.5, -3.14], "max": [0.6, 0.6, 0.6, 3.14, 1.5, 3.14]}}
```

With a rotation, `max_speed` also needs `rotation` in rad/s, for example `{"position": 0.5, "rotation": 1.0}`; a
turn of 0.8 rad in 3 s peaks near 0.4 rad/s. The `<stem>` (`ee` here) is free but must be the same in all three
names.

A non-dict observation is one feature named `obs`, so its contract key is `obs`, as in
`"obs": {"role": "observation", "names": ["x", "y", "grip", "vx", "vy"]}`.

### Every field

A position-only arm is fine: `names` can be `["x", "y"]` with no `z`, or `["x", "y", "grip"]`. Units can mix: an
action's position columns are metres, and a `grip` column is a unitless 0 to 1.

Observation features are keyed by the name the sim gives them (`obs` for a non-dict observation, the flattened
leaf name for a dict). The action feature can have any key; exactly one feature has `"role": "action"`.

| Field | What it says | If it is wrong or missing |
|-------|--------------|---------------------------|
| `control_rate` | Control ticks per second: the rate the env is stepped at. Paces each `move` and times the trace. Top level. | `KeyError: 'control_rate'` when the environment starts. |
| `features` | Feature name to feature object. | Everything else reads from it. |
| `role` | `"observation"` or `"action"` on every feature. | A feature without `role` is a `KeyError: 'role'`; with no action feature the embodiment raises `StopIteration`. |
| `type` (action) | What an action value is: `ee_abs` (absolute end-effector position), `ee_del` (change in it per step), `joint_pos` (absolute joint positions, radians). | `ValueError: a contract embodiment serves the action kinds ['EE_ABS_POS', 'EE_ABS_POSE', 'EE_DEL_POS', 'EE_DEL_POSE', 'JOINT_ABS_POS'], not None`. A derived contract has no `type`, so it raises this. |
| `state_type` (action) | The exact kind: `EE_ABS_POSE`, `EE_ABS_POS`, `EE_DEL_POSE`, `EE_DEL_POS`, `JOINT_ABS_POS`. Wins over `type`. Optional. | Any other value raises the same `ValueError`. |
| `names` (action) | One name per action column, in order. `x`, `y`, `z` (also with a prefix or a `d`: `dx`, `ee.x`) are the hand position. A name containing `grip` is the gripper. A rotation is a quaternion block `<stem>.qx`, `.qy`, `.qz`, `.qw` (four in a row), or three in a row named `<stem>_euler.x/.y/.z` (roll, pitch, yaw in that order), `<stem>_rotvec.rx/.ry/.rz` or `<stem>_axis_angle.rx/.ry/.rz`. For `joint_pos`, any names; the joints become `j1`, `j2`, and so on. | A name that is none of these, such as the derived `act_0`, or a bare `roll`, `pitch`, `yaw`, raises `ValueError: the action has columns [...] with no standard dimension: pass dims=... to name the ones a call may set`. |
| `stats` or `limits` (action) | `{"min": [...], "max": [...]}`, one value per action column: the range the controller accepts. `limits` wins over `stats`. For `ee_del`, a position column's range is the per-step limit, and a `grip` column's range is still the grip's absolute range. | `KeyError: 'stats'` when both are absent. A `move` that names a value outside the range is refused with the maximum, and nothing moves. |
| `names` (observation) | Labels for each value, for the trace's plots. | Cosmetic. Use the action's names for the pose, so the trace lines up. |
| `type` (observation) | `rgb`, `bgr`, `gray` or `depth` marks a camera. | Only `rgb` cameras are returned to the agent as images. |
| `camera` (observation) | Where an `rgb` camera is: `{"mount": "world"\|"wrist"\|"head"..., "pose": 4x4, "description": "..."}`. Optional. | A bad object raises a `ValueError` naming the feature when `DirectControl` starts. |
| `robot_type`, `shape`, `order` | Labels and trace grouping. Optional. | None for Direct Control. |

A contract that holds one end effector is all `ContractEmbodiment` serves. Two end effectors in one action
raises `ValueError: a contract embodiment serves one end effector, not several`.

Some columns the agent should not set (a column named `aux`, a rotation you do not want driven): keep the rest
and hold them with `ContractEmbodiment(..., dims=["x", "y"])`. A column left out of `dims` holds its measured
value.

## 5. Write `env.py`

Wire only (no Direct Control), useful once to derive a contract:

```python
from pathlib import Path

from hud import Environment

from rua.sim import attach_gym
from reach_env import ReachEnv

env = Environment(name="reach")
sim = attach_gym(env, ReachEnv, contract=str(Path(__file__).parent / "contract.json"))


@env.template()
async def reach():
    ep = await sim.reset()
    yield {"prompt": ep["prompt"]}
    yield await sim.result()
```

With Direct Control. Add `DirectControl` and a `ContractEmbodiment`, built from the same contract file:

```python
import json
from pathlib import Path

from hud import Environment

from rua.direct import DirectControl
from rua.embodiments.contract import ContractEmbodiment
from rua.sim import attach_gym
from reach_env import ReachEnv

contract = Path(__file__).parent / "contract.json"
env = Environment(name="reach")
sim = attach_gym(env, ReachEnv, contract=str(contract))
embodiment = ContractEmbodiment(
    json.loads(contract.read_text()),
    state=lambda obs: obs["hand"],
    max_speed={"position": 0.5},
)
DirectControl(embodiment).attach(sim)


@env.template()
async def reach():
    ep = await sim.reset()
    yield {"prompt": ep["prompt"]}
    yield await sim.result()
```

For a `joint_pos` action, pass `max_speed={"joint": <rad/s>}` and `state=lambda obs: obs["q"]` returning the joint
angles in radians, the contract's units.

For an action with a grip column, also pass `gripper=(open, closed)` and add `"grip": <per second>` to
`max_speed`: `gripper=(0.0, 1.0)` and `max_speed={"position": 0.5, "grip": 2.0}`. The agent then also gets a
`gripper` part.

`attach_gym` registers start, publish and shutdown on the environment. `DirectControl(...).attach(sim)` adds the
`control` capability next to `robot`. Do not call `sim.start()` yourself.

### `ContractEmbodiment` arguments

| Argument | What to pass | If it is wrong or missing |
|----------|--------------|---------------------------|
| `contract` | The parsed contract. | See the table above. |
| `state=` | A function from the observation dict (arrays by feature name from the contract, as in `obs["hand"]`) to the robot's **current pose in the action's layout**: same columns, same order, same units as the action, one value per action column. | By default it takes the one observation that is as wide as the action. With none or several that wide it raises `ValueError: no single observation is as wide as the action (3): pass state=...`, as a tool error on the first `move`. A function that returns the wrong number of values raises `ValueError: state has 2 values, the action has 3`; a wrong key is `KeyError: 'nope'`. A delta contract (`ee_del`) always needs `state=` when no observation is as wide as the action. |
| `gripper=(open, closed)` | The action's values for a fully open and fully closed gripper, for example `(0.0, 1.0)`. | Required when a column name contains `grip`: `ValueError: the action has a grip column 'grip': pass gripper=(open, closed)`. |
| `max_speed={...}` | The fastest the env's controller can follow, by quantity: `position` in m/s, `rotation` in rad/s (only when the action has a rotation), `joint` in rad/s (only for `joint_pos`), `grip` per second (only when it has a grip column). | A missing quantity: `ValueError: max_speed needs ['grip'], got ['position']`. |
| `space=` | The arm's space. Leave it unset unless you want `ee_delta` (the agent gives changes from where the call started) for an end-effector contract. | `ValueError: a EE_ABS_POSE contract serves the arm in ('ee_abs', 'ee_delta'), not ...`. |
| `dims=` | The dimensions a call may name, by interface or contract name. | `ValueError: dims [...] name no dimension of the action`. |
| `base_from_native=` | A 4 by 4 rigid transform from the env's world frame to the robot's base frame, when the env's positions are not already in the base frame. | `ValueError: base_from_native must be 4 by 4` or `... must be a rigid transform`. |

Pick `max_speed` as the fastest the env's controller can follow. For an env that jumps to whatever pose it is
given, that is the speed you are willing to let the agent move at. A slower value makes the agent slow, and
a delta env's per-step limit caps it: a per-step limit of 0.05 m at 20 Hz allows at most 1 m/s, so choose a
`position` speed at or below that.

A delta contract (`ee_del`) changes nothing for the agent: it still gives absolute positions in metres, and rua
turns the path into per-step differences for the env. Its `grip` column is the grip's absolute value, not a
delta, and `state=` returns absolute positions plus the grip, for example `lambda obs: obs["obs"][:3]` for an
observation `[x, y, grip, vx, vy]` and the action `[dx, dy, grip]`.

What the agent can do follows from the contract: the arm's value is `x`, `y`, `z` (and `roll`, `pitch`, `yaw`
for a rotation) in metres and degrees in the robot's base frame, or `j1`, `j2`, ... in degrees for a `joint_pos`
action, and `gripper` is a bare number from 0 (open) to 1 (closed).

The names you gave the action columns do not appear to the agent: `dx` is still `x`, and an action with only
`x` and `y` columns gives an `arm` with only `x` and `y`. For `joint_pos` the keys are `j1` to `jN` in column
order whatever the contract named them, the joint values are degrees although the contract is in radians, and
a reply reports `"frame": "joint"` with `"joints"` and a `"gap"` in degrees instead of a `pose`.

## 6. Run an episode and check it

`run.py` is the scripted agent. It opens the `control` capability and calls `move` the way an LLM would:

```python
import asyncio

from hud import Task
from hud.agents.base import Agent
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

MOVES = [
    {"keyframes": [{"t": 2.0, "arm": {"x": 0.3, "y": 0.1, "z": 0.2}}], "note": "go to the goal"},
]


class Scripted(Agent):
    async def __call__(self, run):
        control = await run.client.open("control")
        print([tool.name for tool in await control.list_tools()])
        for move in MOVES:
            result = await control.call_tool("move", move)
            print(result.content[0].text)
        run.trace.content = "done"


async def main():
    task = Task(env="reach", id="reach")
    trace = await rollout(task, Scripted(), runtime=LocalRuntime("env.py"))
    print("reward:", trace.reward)


asyncio.run(main())
```

To see the prompt the agent gets, print `ep["prompt"]` in the template after `sim.reset()`.

`Task(env=..., id=...)`: `env` must equal the `name` of the `Environment`, and `id` the template's function
name. Edit `MOVES` to a path that solves the user's env, using the dimension names from section 5 (`arm` with
`x`, `y`, `z`; `gripper` with a number from 0 to 1). Parts named in one keyframe arrive together, so
`{"t": 3.0, "arm": {"x": 0.2, "y": 0.2}, "gripper": 1.0}` moves and closes in one call; a task that needs both
at once (at the target, closed) needs them in the same keyframe or in consecutive ones. Run it:

```bash
python run.py
```

It prints the tool names, one JSON reply per `move`, the env's result, and the reward:

```text
['move', 'done']
{"status": "ended", "elapsed_s": 1.7, "steps": 17, "parts": {"arm": {"frame": "base", "pose": {"x": 0.2818, "y": 0.0939, "z": 0.1878}, "gap": {"pos_mm": 22.7}}}}
[env] result: success=True total_reward=-3.541
reward: 1.0
```

The numbers depend on the env. This env ends the episode as soon as the hand is within 0.03 of the goal, so the
move stops short of its target and the reply says `ended`.

How to read it:

- A `move` that works replies `"status": "completed"`, and `parts` shows each part's measured pose and its `gap`
  to the target. `"status": "ended"` means the episode ended during that move: the env returned `terminated` or
  `truncated`, for example because the task succeeded. The move stops at that tick.
- `[env] result: success=True` is the env's grade. `reward` is the score: `1.0` or `0.0` when the env reported a
  success signal, and the summed env reward otherwise (so a run where the episode never ended can print a
  negative reward even though the `move`s worked).
- Other statuses: `refused` (bad call, nothing played), `vetoed` (too fast or outside the limits, nothing
  played), `cut_short` (the call hit `max_call_s`, 10 s by default).
- A `RuntimeWarning: 'rua.sim.gym' found in sys.modules...` line from the sim process, a `HudDeprecationWarning`, `step.emit` lines,
  and a `CancelledError` traceback from uvicorn at shutdown, are harmless noise.
- A tool error such as `Error calling tool 'move': ...` prints in the log and the run still ends with
  `reward: 0.0`. Search the output for `Error calling tool` and `rollout failed before launch` before you
  trust a reward.

Moves must be slow enough for `max_speed`. The speed check runs along the whole curve, so a move from rest to
rest peaks at 1.5 times its average speed. A too-fast move is vetoed, and the reply names the least time it
needs:

```text
"reason": "arm, keyframe 1: position moves too fast between t=0 s and t=2 s, peak 0.237 against a limit of 0.05 m/s. Give that segment at least 9.59 s instead of 2.00 s. ..."
```

Common refusals for a bad call: `keyframes/0/arm/x: 0.9 is greater than the maximum of 0.6` (outside `stats`),
`keyframes/0/arm: Additional properties are not allowed ('z' was unexpected)` (a dimension the contract does not
have), and `keyframe 2: t=1 must be above the previous keyframe's 2.` (`t` must increase).

Calling `done` with a `reason` ends the agent's moves: a later `move` is refused. A `max_ticks` task argument,
as in `sim.reset(max_ticks=200)`, ends the episode after that many ticks; the result then carries
`"ended_by": "max_ticks"`.

### Let a real LLM drive it

Replace `Scripted()` with a model from the HUD gateway. It needs `HUD_API_KEY`:

```python
from env import embodiment

from rua.direct import create_direct_agent

agent = create_direct_agent("claude-sonnet-4-6", spec=embodiment.spec(), cameras=1, max_turns=12)
```

`cameras` is the number of `rgb` camera features in the contract. An env with no camera needs
`cameras=0, image_turns=None` (the default `image_turns` fails with `max_tool_result_images: Input should be
greater than 0`).
The agent's system prompt covers the `move` tool, the parts and their ranges. Put the task's goal in the env's
`task_description` so the prompt carries it. Direct Control drives one env at a time, not a vectorized one.

## 7. Record traces

With `HUD_API_KEY` set in the process that runs the environment, every run streams to its HUD trace: numeric
state per tick (labelled by the contract's `names`), every `move` request and how it ended, and one video per
`rgb` camera. Nothing else to set up.

```bash
export HUD_API_KEY=your-key-here   # from hud.ai/project/api-keys
python run.py
```

With `HUD_API_KEY` unset, or `HUD_TELEMETRY_ENABLED=false`, the same code runs and reports nothing, so
everything above works offline. Label trace plots by editing `names` in `contract.json`. Plots label state from
observation features whose `names` match the vector's length.

## Common errors

| What you see | Cause and fix |
|--------------|---------------|
| `rollout failed before launch (provisioning): ValueError: ...` | `env.py` raised while it was being loaded, most often a `ContractEmbodiment` or contract error. The message after `ValueError:` is the cause; see the tables above. |
| `a contract embodiment serves the action kinds [...], not None` | The action feature has no `type`. Add `"type": "ee_abs"` (or `ee_del`, `joint_pos`). A derived contract has none. |
| `the action has columns [...] with no standard dimension: pass dims=...` | An action column is not named `x`, `y`, `z`, `grip`, a rotation block, or a joint. Rename it, or pass `dims=` to leave the column held. A bare `roll`, `pitch`, `yaw` is not recognized; use `<stem>_euler.x/.y/.z` or a quaternion block. |
| `KeyError: 'stats'` | The action has neither `stats` nor `limits`. Add `stats` with `min` and `max`. |
| `KeyError: 'control_rate'` | Add `control_rate` at the top level of the contract. |
| `the action has a grip column ...: pass gripper=(open, closed)` | Pass `gripper=(open, closed)` to `ContractEmbodiment`. |
| `max_speed needs [...], got [...]` | Add the named quantity to `max_speed`. |
| `Error calling tool 'move': no single observation is as wide as the action (N): pass state=...` | Pass `state=lambda obs: obs["<feature>"]` that returns the robot's pose in the action's layout. |
| `Error calling tool 'move': state has A values, the action has B` | `state=` returns the wrong width. Slice it to the action's columns, in order. |
| `Error calling tool 'move': 'name'` (a bare `KeyError`) | `state=` indexes a feature that is not in the observation. Use the names from the contract. |
| `attach_gym factory must be a module-level callable` | A lambda or nested function. Define it at module level in a file. |
| `attach_gym: ... has no registry spec` | The env was not made by `gymnasium.make`. Pass a module-level factory instead. |
| `env build args [...] have no default` | A factory parameter has no default. Give it one, or pass `attach_gym(env, target, name=value)`. |
| `ModuleNotFoundError` for the env's own module | The sim process imports the factory by path. Run from the env's directory, and keep helper modules next to it. |
| A move is `vetoed ... moves too fast` | Take longer, as the reply says. If the limit itself is too low for the env, raise `max_speed`. |
| A move is `refused` | The reply's `reason` names the key path or the keyframe. Fix the call. |
| `reward: 0.0` and `[env] result: success=False` | The moves played but the task did not succeed, or a tool error stopped the episode. Read the replies. |
| A negative reward with correct moves | The env gives no success signal, so the score is the summed reward. Put `success`, `is_success` or `task_success` in `info`. |
| `contract.json` changes have no effect | The wrong file is being read. The sim resolves a relative `contract=` against its own working directory: pass an absolute path, and note that an existing file always wins over the probe. |
| `unknown setting ...` | A name in `settings=` or a `RUA_DC_<NAME>` variable is not a setting. The error lists them. |

## Settings

Defaults suit most runs. Tune with `DirectControl(embodiment, settings={...})` or a `RUA_DC_<NAME>` variable:
`max_call_s` (10), `max_keyframes` (10), `notes` (on: `move` takes `note`, and the `done` tool is served),
`frame_history` (camera frames shown in a reply), `settle`, `path_density`, `observe`, `hindsight`,
`describe_cameras`. A name rua does not know raises `ValueError`.

## References

- Serving a gym env: https://docs.rua.hud.ai/guides/serving-a-gym-env
- Direct Control guide and reference: https://docs.rua.hud.ai/guides/direct-control, https://docs.rua.hud.ai/reference/direct-control
- Contract reference: https://docs.rua.hud.ai/reference/contract
- Recording traces: https://docs.rua.hud.ai/guides/recording-traces
