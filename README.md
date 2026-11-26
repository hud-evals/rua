# rua

The HUD robotics SDK and the eval interface for [rua-bench](https://pypi.org/project/rua-bench/), a benchmark for robot-use agents (RUA). `rua` holds robot agents, environments and telemetry for the [HUD](https://hud.ai) platform, plus the small interface rua-bench tasks and agents talk through.

This package replaces `hud-robotics-sdk`. The `hud_robotics` import name is gone; every module now lives under `rua` (see [Coming from hud_robotics](#coming-from-hud_robotics)).

## Install

```bash
pip install rua
```

PyPI carries `rua` from the first public release on. Until then, and for any unreleased commit, install from GitHub (see [Development installs](#development-installs-private-repo)).

`rua` needs Python 3.11 or 3.12, the range `hud` supports. It pins `hud` to the hud-python `main` commit that merged [hud-python #852](https://github.com/hud-evals/hud-python/pull/852), which removes robotics from hud and adds `register_client`. No hud release ships that yet. PyPI rejects git dependencies, so `hud` is repinned to the first release that does before `rua` is published.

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
- `rua.environment` serves a sim. `RobotBridge` runs in the sim process and speaks the `openpi/0` WebSocket wire plus a JSON-RPC control channel. `RobotEndpoint` is the env server's handle on that process, spawned or remote. `GymBridge`, `wrap`, and `attach_gym` serve any gym-style env, vectorized or not. `DirectControl` exposes a robot's action space as MCP motion tools, so an LLM can drive it (see [Direct control](#direct-control)). `rua.environment.orientation` has the rotation helpers it uses.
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

`DirectControl` (standard v0.2) lets an LLM drive the same `robot` capability through MCP tools. The contract's action mode picks one motion tool:

| Action (`state_type` / `type`) | Tool | The agent sets |
| --- | --- | --- |
| `EE_ABS_POSE`, `EE_ABS_POS` / `ee_abs` | `move_to` | hand position, wrist `roll`/`pitch`/`yaw`, gripper |
| `JOINT_ABS_POS` / `joint_pos` | `move_joints` | joint positions (the arm's posture), gripper |
| `EE_DEL_POSE`, `EE_DEL_POS` / `ee_del` | `move_by` | hand displacements, only for controllers that take nothing else (e.g. OSC delta) |

`DirectControl` refuses any other action mode when it starts. A `wait` tool holds the arm while the sim runs.

Each call moves in a straight line at a fixed designer speed (`speed`, 10% of a dimension's range per second), capped at `timeout` seconds. What happens next is set by `end`:

- `Arrival()` (default) holds the target until the arm settles, then reports whether it arrived. A motion past the cap is cut there. The next move starts from the commanded target.
- `Playout()` returns as soon as the motion has played, reports how far the arm is from the target, and refuses a motion past the cap. The dimensions the next move names start from where the arm is.

```python
from rua.environment import DirectControl
from rua.environment.control import Playout

DirectControl(notes="x points away from the robot base.").attach(sim)
DirectControl(end=Playout(), timeout=10.0, pre_check=lambda rows: None).attach(sim)
```

`pre_check` vetoes a move before it plays. `report_hook` adds reply lines from the call's `MoveReport`. The parts live in `rua.environment.control`: `modes`, `dimensions`, `motion` (path and timing), `ending` (`Arrival`, `Playout`) and `report`.

## The rua-bench eval interface

A task implements `Robot`:

```python
from rua import Action, Observation, Tool


class Slider:
    """A one-axis robot that must reach x = 3."""

    def tools(self):
        schema = {"type": "object", "properties": {"dx": {"type": "number"}}}
        return [Tool("move_by", "Move along x", schema)]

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

trajectory.success  # True
len(trajectory.steps)  # 2
trajectory.last.text  # "x=3.0"
```

An episode ends when the robot reports `done`, the agent returns `None`, or `max_steps` is reached. `run` raises `ValueError` if the agent calls a tool the robot does not offer.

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

`.github/workflows/release.yml` builds and uploads to PyPI with trusted publishing when a `v*` tag is pushed or a GitHub release is published, never on a push to `main`. It checks that the tag matches `rua.__version__` and refuses to upload while any dependency is a direct URL (the `hud` git pin above).

## License

Apache-2.0. See [LICENSE](LICENSE).
