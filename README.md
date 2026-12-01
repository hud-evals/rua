# rua

The HUD robotics SDK and the eval interface for [rua-bench](https://pypi.org/project/rua-bench/), a benchmark for robot-use agents (RUA). `rua` holds robot agents, environments and telemetry for the [HUD](https://hud.ai) platform, plus the small interface rua-bench tasks and agents talk through.

This package replaces `hud-robotics-sdk`. The `hud_robotics` import name is gone; every module now lives under `rua` (see [Coming from hud_robotics](#coming-from-hud_robotics)).

## Install

```bash
pip install rua
```

`pip install rua` installs the latest release from PyPI. Releases before 0.2.0 differ: 0.0.1 holds only the eval interface. For an unreleased commit, install from GitHub (see [Development installs](#development-installs-private-repo)).

`rua` needs Python 3.11 or 3.12, the range `hud` supports, and `hud>=0.6.24,<0.7`, the first release with `register_client` and without the old in-tree robotics.

`DatasetWriter` records only when `lerobot[dataset]` is installed. Current lerobot needs `numpy>=2`, while `openpi-client` pins `numpy<2`, so install lerobot with a numpy override:

```bash
echo 'numpy>=2,<2.3' > numpy-override.txt
uv pip install --overrides numpy-override.txt rua "lerobot[dataset]"
```

## Development installs (private repo)

`hud-evals/rua` is private during development. Consumers pin a tag or commit and fetch it with a read-only GitHub token: a fine-grained personal access token (or GitHub App token) with **Contents: Read-only** on `hud-evals/rua` and nothing else.

The requirement is the same in `pyproject.toml`, `requirements.txt` and `pip install`:

```toml
dependencies = [
    "rua @ git+https://github.com/hud-evals/rua.git@<tag-or-sha>",
]
```

`rua @ git+https://github.com/hud-evals/rua@<tag-or-sha>` resolves to the same thing. Spell it with `.git` when you give git the token through `insteadOf`, as below. `insteadOf` matches by URL prefix, so a rule for `https://github.com/hud-evals/rua` would also rewrite `rua-envs` and `rua-synthetics` URLs to carry this token. A rule for `https://github.com/hud-evals/rua.git` matches only this repo.

The token goes to git, never into the requirement URL. pip and uv record the URL as written, so a token in it ends up in lock files, `direct_url.json` and logs.

### Locally

```bash
export RUA_GITHUB_TOKEN=...  # read-only token, from your password manager
git config --global \
  url."https://x-access-token:${RUA_GITHUB_TOKEN}@github.com/hud-evals/rua.git".insteadOf \
  "https://github.com/hud-evals/rua.git"
uv sync  # or: pip install "rua @ git+https://github.com/hud-evals/rua.git@<tag-or-sha>"
```

Or use `gh auth login` / a git credential helper that can read `hud-evals/rua`, and skip the rewrite.

### GitHub Actions

Store the token as a repository or organization secret named `RUA_GITHUB_TOKEN`, then rewrite the URL before anything installs:

```yaml
- name: Let git fetch hud-evals/rua
  env:
    RUA_GITHUB_TOKEN: ${{ secrets.RUA_GITHUB_TOKEN }}
  run: >-
    git config --global
    url."https://x-access-token:${RUA_GITHUB_TOKEN}@github.com/hud-evals/rua.git".insteadOf
    "https://github.com/hud-evals/rua.git"
- run: uv sync --locked  # or pip install -r requirements.txt
```

### Docker

Pass the token as a BuildKit secret, and give it to git through environment variables that only exist for the one `RUN` step. Nothing is written to a layer: not the token, not a `.gitconfig`.

```dockerfile
# syntax=docker/dockerfile:1
ARG RUA_REF=<tag-or-sha>
RUN --mount=type=secret,id=rua_github_token,required=true \
    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0="url.https://x-access-token:$(cat /run/secrets/rua_github_token)@github.com/hud-evals/rua.git.insteadOf" \
    GIT_CONFIG_VALUE_0="https://github.com/hud-evals/rua.git" \
    pip install --no-cache-dir "rua @ git+https://github.com/hud-evals/rua.git@${RUA_REF}"
```

Build with the secret:

```bash
docker build --secret id=rua_github_token,env=RUA_GITHUB_TOKEN .
```

In GitHub Actions, `docker/build-push-action` takes it as `secrets: rua_github_token=${{ secrets.RUA_GITHUB_TOKEN }}`. Never pass the token as a `--build-arg` or `ENV`: both are stored in the image.

## What HUD provides vs what rua adds

HUD is the only way this package talks to the HUD platform. It owns the `Environment`, tasks, the rollout engine, runtimes, `Capability` and `CapabilityClient`, client registration, the control-channel framing, the agent base class, and trace upload.

`rua` adds the robot runtime on top:

- `rua.agents` drives a `robot` env with a policy. `RobotAgent` runs an open-loop action-chunk queue. `Model` is the policy, with `RemoteModel` for an OpenPI policy server and `LeRobotModel` for a LeRobot policy. `Adapter` maps env spaces to policy spaces, with `OpenPIAdapter` and `LeRobotAdapter` built in. `BatchedAgent` and `BatchedModel` coalesce concurrent rollouts into one batched inference call. `DatasetWriter` records rollouts as a LeRobot v3 dataset.
- `rua.environment` serves a sim. `RobotBridge` runs in the sim process and speaks the `openpi/0` WebSocket wire plus a JSON-RPC control channel. `RobotEndpoint` is the env server's handle on that process, spawned or remote. `GymBridge`, `wrap`, and `attach_gym` serve any gym-style env, vectorized or not. `DirectControl` serves a robot's spaces as MCP motion tools, so an LLM can drive it (see below). `rua.environment.orientation` has the rotation helpers it uses.
- `rua.telemetry` records each run onto the HUD trace: numeric state, action chunks, and per-camera H.264 video (`TraceRecorder`, `JobRecorder`, `VideoStreamer`). Its steps carry the `hud.robot.step.v1` schema tag (`ROBOT_STEP_SCHEMA`) that the trace viewer reads.
- `rua.capabilities` holds the `openpi/0` codec, the `RobotClient` both sides share, and `robot_capability`, which builds the `openpi/0` manifest entry.
- `rua.interface` (re-exported from `rua`) is the rua-bench eval interface: `Robot`, `Agent`, `run` and the types they exchange.

Platform pieces import from `hud`. Robotics pieces import from `rua`.

## Use it with HUD

Importing `rua` (or any of its modules) registers `RobotClient` for the `openpi/0` protocol with `hud.clients.register_client`. After that, `run.client.open("robot")` returns this package's client.

To serve a gym-style sim, call `attach_gym(env, target, ...)`. It returns a `RobotEndpoint`:

```python
from hud import Environment

from rua.environment import attach_gym

env = Environment(name="libero")
sim = attach_gym(env, make_env, contract="contract.json")
```

## Direct control

`DirectControl` lets an LLM move a robot with timed keyframes. It serves one tool, `move(keyframes, note)`, beside the `robot` capability. Each keyframe has `t` (seconds from the call start) and names body parts, such as `arm` and `gripper`. The robot's `RobotSpec` fixes each part's space for the run: `ee_abs` (a hand pose), `ee_delta` (a pose change from the call start), `joint_abs`, `grip`, `base_vel`, or `base_abs`. A part is an object of its dimensions, a grip part is a bare number, and a null or a name left out holds its value from the previous keyframe. A position part the whole call leaves out keeps its last command, and a `base_vel` part the whole call leaves out ramps down to zero. A `base_vel` part also ramps down to zero after its last keyframe, and the call waits up to 1 s more for a lagging base to stop. Positions are in metres, angles in degrees, and grip runs from 0 (open) to 1 (closed). Roll, pitch and yaw are ROS RPY about the fixed base axes. `done(reason)` ends motion for the episode, and an optional `hindsight` tool collects what was hard.

A call is parsed against the measured state, checked for speed and acceleration, checked by the embodiment (reach, joint limits, self-collision and joint speed), played tick by tick, and answered with a JSON block of each part's measured state and gap to the target, then the camera frames. A call the embodiment refuses or vetoes sends no action row and says why in the same JSON reply, schema errors included. A call plays at most 10 s and the reply says when it was cut short.

```python
import os

from rua.embodiments.yam import YamEmbodiment
from rua.environment import DirectControl
from rua.environment.control import Settings

embodiment = YamEmbodiment("ee_abs")  # or "ee_delta", "joint_abs": the arm's space
DirectControl(embodiment, settings=Settings.from_env(os.environ)).attach(endpoint)
```

`Settings` holds the ablation factors, each with one default: `path_density`, `frame_history`, `frame_unit`, `max_call_s`, `max_keyframes`, `notes`, `hindsight` and `settle`. Each reads from a `RUA_DC_<NAME>` variable.

Every reply carries every camera at each `frame_history` offset, oldest first and ending with now. The default is now only, one image per camera, labelled `camera front, now:`. Set `RUA_DC_FRAME_HISTORY=-14,-7,0` (or `Settings(frame_history=(-14, -7, 0))`) to also show each camera 14 and 7 steps back, labelled `camera front at -0.93 s`, so the model sees the motion of the last move. An offset is a tick count, or seconds when `frame_unit` is `seconds`. A young episode pads with its oldest frame and labels it with its true age. Refusals and vetoes carry the same frames. With `settle` on, a call keeps holding its last setpoint until the arm is within tolerance (1 mm, 0.4 degrees for a wrist, 0.023 degrees for a joint), rests short for 1.5 s, or 3 s pass. The reply then says `At the target.`, `Stopped short; the arm is at rest.` or `Settle timed out.` The hold counts toward the call's 10 s cap. `examples/yam_scripted.py` plays a JSON list of calls on the YAM reference sim (`pip install "rua[yam]"`) and writes the replies, the action rows and the images.

A sim can report hidden state, such as an object's position, in `info["privileged"]`. `GymBridge` carries each entry as a `privileged/<name>` feature with `"role": "privileged"`. `RobotClient.get_observation()` leaves those features out, so a policy never reads them. `DirectControl` reads them with `get_observation(privileged=True)`, keeps them out of every reply, and records one `Tick(time_s, state, privileged)` per played tick in `control.recording`. `done` and `hindsight` write their text there too, and a new episode starts an empty recording. To grade from the recording, give an env template `grade(Task(instruction, success), control.recording)`. It returns `{"score": 1.0 or 0.0, "success": bool}` from `success(recording)`. `rua.embodiments.yam_sim.LIFT_TASK` is the reference task. It holds when the cube ends 5 cm above where it began.

This replaces the v0.1 contract-derived tools and the per-space tools after them. `wait`, the per-call budget text and the `dims`, `speed`, `max_step`, `tolerance`, `reference` and `use_*` arguments are gone.

### The agent and its image horizon

`rua.agents.create_direct_agent(model, *, spec, settings, cameras, max_turns, image_turns=10, **kwargs)` builds a HUD gateway agent (it needs `HUD_API_KEY`). Its system prompt is `overview(settings, spec)`, with `spec` from `embodiment.spec()`. The prompt covers the parts, keyframes and `t`, units and the frame, and what a reply shows. It names no budget, no turn count and no time limit. `max_turns` caps the model's turns and stays hidden from it.

The image horizon keeps the images of the `image_turns` most recent turns. A turn's images are `cameras` times the frames in `frame_history`, so the defaults with two cameras keep 20, and `frame_history=(-14, -7, 0)` keeps 60. Older images become a text stub. Every text block stays. Pass `image_turns=None` to keep every image.

> **Known limitation: the image horizon is Claude only.**
> OpenAI agents keep context server-side, so today they do NOT get the image memory limit and behave differently; fixing that needs a hud-python change.
> `create_direct_agent` raises `ValueError` for any other agent type unless `image_turns=None`, so the difference is never silent.
> `rua.agents.supports_image_turns(model)` says which case a model is in.

`examples/yam_llm.py` runs one `YamReach` episode with `create_direct_agent` (`--reference` picks the arm's space), then prints `success`, `turns` and the trace id. It needs `HUD_API_KEY`.

### Migrating from direct control v0.1

v0.1 derived everything from the contract inside `DirectControl(dims=..., reference=..., max_step=...)`. v0.2 splits that. `DirectControl(embodiment, settings=...)` plays calls and `Embodiment` knows the robot. A robot with no model of its own, known only by its contract, uses `rua.embodiments.contract.ContractEmbodiment`:

```python
ContractEmbodiment(
    contract,  # the robot contract, as published
    state=held_pose,  # v0.1's reference: observation state -> the action's layout
    base_from_native=world_to_base,  # 4 by 4, controller world frame -> ROS base frame
    gripper=(-1.0, 1.0),  # the controller's (open, closed) grip values
    max_speed={"position": 0.5, "rotation": math.pi, "joint": math.pi},
)
```

It serves an `arm` part (`ee_abs` or `ee_delta` for `EE_ABS_POSE`, `EE_ABS_POS`, `EE_DEL_POSE` and `EE_DEL_POS` contracts, and `joint_abs` with joints `j1` to `jN` for `JOINT_ABS_POS`) and, with `gripper=`, a `gripper` part. `space=` picks `ee_abs` or `ee_delta` for a hand-pose contract and defaults to the contract's own kind. Any other kind is refused when it is built, and the error lists these. `max_speed` caps the hand's speed and turn rate as norms, and each joint on its own. Set it to the robot's rated maximum or what its controller can track, whichever is lower, never a cautious comfort value; the 0.5 m/s above is only an example. A delta contract plays each step of the path as the difference from the step before, and a rotation as the world-frame change. It serves one end effector.

> **Known gap: no reach, collision or hand-space limit checks.** With no model of the robot, a contract embodiment checks only what the contract states (the controller's limits, and each joint's range in a joint space) and the speed limits it was given. It cannot veto an unreachable pose, a self-collision or a joint-limit crossing inside a hand move. A delta-only contract states no workspace, so absolute calls to it stay within 1 m of the base origin.

What changes for a caller:

- Delete `max_step`. Speed limits come from `max_speed` and from the agent's keyframe times.
- Delete `timeout`. Every call is cut at `Settings.max_call_s`, 10 s by default.
- Delete `notes`. Tool descriptions are generated, so put env facts in the task prompt.
- Delete turn budgets from system prompts. Use `create_direct_agent` from `rua.agents`.
- Angles are degrees in calls and the frame is the robot base frame. Pass `base_from_native` for a robot whose controller works in another frame.
- The `wait` tool is gone. A pause is a repeated pose at a later `t`.
- A subclass that overrode `_render` has no equivalent, since replies carry no extra feedback hook.

| Env in rua-envs | v0.1 call | v0.2 |
| --- | --- | --- |
| `libero` | `LiberoDirectControl` subclass with a grasp line, `dims`, `reference=held_pose`, `max_step` | `DirectControl(ContractEmbodiment(contract, state=held_pose, base_from_native=<world to base>, gripper=(-1, 1), max_speed=...))`. Drop the subclass and the grasp line |
| `robodojo` | `RoboDojoControl` subclass with `move_eef` and `give_up` | Not a v0.2 interface, because the sim plans the path. It stays on the v0.1 pin or owns its MCP server |
| `calvin`, `simpler`, `robocasa` | `dims`, `reference`, `max_step`, `timeout`, `notes` | `ContractEmbodiment` with `dims` where v0.1 had them. The timeout becomes the standard 10 s cut |
| `vlabench` | `reference`, `max_step`, `notes` in the world frame | `ContractEmbodiment` with a world to base transform and `gripper=(0, 0.04)` |
| `metaworld` | `reference=held_command`, `max_step`, 12 s timeout, `notes` | `ContractEmbodiment`, `gripper=(-1, 1)` |
| `robolab`, `assemblebench` | `max_step`, `notes`, `timeout`, joint control | `ContractEmbodiment` with a `joint_abs` arm |
| `embodiedswe` | `max_step`, `timeout`, `notes` | `ContractEmbodiment` for its action kind |
| `drawing` | `SpecControl` subclass whose notes come from the served spec | `ContractEmbodiment`. The spec's notes move into the task prompt |

The tests in rua-envs that construct `DirectControl` (`robocasa/test_arm.py`, `vlabench/test_direct_control.py`, `robolab/test_direct_control.py`, `embodiedswe/test_embodiedswe.py`, `libero/test_grasp_line.py`) move with their env. rua-envs pins rua at `fd8770c`, so nothing breaks until that pin moves.

## The rua-bench eval interface

A task implements `Robot`:

```python
from rua import Action, Observation, Tool


class Slider:
    """A one-axis robot that must reach x = 3."""

    def tools(self):
        schema = {"type": "object", "properties": {"dx": {"type": "number"}}}
        return [Tool("nudge", "Move along x", schema)]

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

agent = ScriptedAgent([Action("nudge", {"dx": 1.0}), Action("nudge", {"dx": 2.0})])
trajectory = run(agent, Slider())

trajectory.success  # True
len(trajectory.steps)  # 2
trajectory.last.text  # "x=3.0"
```

An episode ends when the robot reports `done`, the agent returns `None`, or `max_steps` is reached (no cap by default). `run` raises `ValueError` if the agent calls a tool the robot does not offer.

Each trajectory becomes one rua-bench `Episode`:

```python
from rua_bench import Episode, Suite, score

suite = Suite("demo", ("slider",))
print(score(suite, [Episode("slider", trajectory.success)]))
```

The interface is unchanged from `rua` 0.0.1, except that `import rua` now needs `hud` (it registers the robot client) and Python 3.11 or newer.

## Coming from hud_robotics

Rename the import; module paths and names are otherwise unchanged.

| `hud-robotics-sdk` (`hud_robotics`) | `rua` |
| --- | --- |
| `hud_robotics.agents` | `rua.agents` |
| `hud_robotics.environment` (and `.bridge`, `.control`, `.endpoint`, `.gym`, `.orientation`) | `rua.environment` (same submodules) |
| `hud_robotics.capabilities` | `rua.capabilities` |
| `hud_robotics.telemetry.recorder`, `.steps`, `.video` | `rua.telemetry.recorder`, `.steps`, `.video` |
| `python -m hud_robotics.environment.bridge` / `.gym` | `python -m rua.environment.bridge` / `.gym` |
| `hud-robotics-sdk @ git+https://github.com/hud-evals/hud-robotics-sdk@<sha>` | `rua @ git+https://github.com/hud-evals/rua.git@<tag-or-sha>` |

Coming from hud's own robot code: `Capability.robot` is `rua.capabilities.robot_capability`, `env.gym(target, ...)` is `rua.environment.attach_gym(env, target, ...)`, `hud.telemetry.robot.TraceRecorder` is `rua.telemetry.recorder.TraceRecorder`, and `ROBOT_STEP_SCHEMA` and `RobotStepSource` are in `rua.telemetry.steps`.

## Develop

```bash
uv sync
uv run pytest && uv run ruff check . && uv run ruff format --check .
```

`pytest -m e2e` runs the lerobot dataset tests. They skip when lerobot is not installed.

## Release

`.github/workflows/release.yml` builds and uploads to PyPI with trusted publishing when a `v*` tag is pushed or a GitHub release is published, never on a push to `main`. It checks that the tag matches `rua.__version__` and refuses to upload while any dependency is a direct URL.

To release: bump `__version__` in `src/rua/__init__.py`, merge to `main`, then push the tag (`git tag v0.2.0 && git push origin v0.2.0`). PyPI needs a trusted publisher for `hud-evals/rua`, workflow `release.yml`, environment `pypi`; the repo needs a GitHub environment named `pypi`.

## License

Apache-2.0. See [LICENSE](LICENSE).
