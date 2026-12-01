"""What a robot run reports: its traces, their outcomes, and every tick as state and video.

Two producers report robot telemetry: ``wrap`` around a vectorized gym env, and
direct control streaming each played tick of a rollout. Each is run as a user runs it;
the cases assert what the platform recorded and the trace spans it can replay.
"""

from __future__ import annotations

import asyncio
import base64
import io
import itertools
import threading
from datetime import datetime
from typing import TYPE_CHECKING, Any, ClassVar, cast

import av
import numpy as np
import pytest
from hud import Task
from hud.agents.base import Agent
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from mcp.shared.exceptions import MCPError

from rua.embodiments.yam import YamEmbodiment
from rua.environment import DirectControl, GymBridge, wrap
from tests.conftest import ROBOT_STEP_SCHEMA, steps

from .sims import ScriptedLLM, arm_env, filled, move, yam_sim

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run, Trace
    from hud.capabilities import MCPClient
    from hud.types import ToolResult
    from numpy.typing import NDArray

    from tests.fixtures.services import FakeServices


class TwoArmSim:
    """Two envs: env 0 finishes on the second step (succeeding with a shaped reward of
    0.2), env 1 on the third (failing with a shaped reward of 5.0)."""

    num_envs = 2
    metadata: ClassVar[dict[str, int]] = {"render_fps": 10}
    DONES = ([False, False], [True, False], [False, True])

    def __init__(self) -> None:
        self.t = 0

    def observe(self) -> dict[str, Any]:
        return {
            "state": np.full((2, 3), self.t, dtype=np.float32),
            "cam": np.full((2, 16, 16, 3), self.t, dtype=np.uint8),
        }

    def reset(self, **kwargs: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        del kwargs
        return self.observe(), {}

    def step(self, action: Any) -> tuple[Any, ...]:
        del action
        done = np.array(self.DONES[self.t])
        self.t += 1
        info = {"success": np.array([True, False])}
        return self.observe(), np.array([0.2, 5.0]), done, np.array([False, False]), info

    def close(self) -> None:
        pass


def test_a_wrapped_vectorized_sim_reports_each_episode_as_its_own_trace(
    reporting: FakeServices,
) -> None:
    env = wrap(TwoArmSim(), contract=None)
    env.reset()
    for _ in TwoArmSim.DONES:
        env.step(np.zeros((2, 2)))
    env.close()

    entered = [
        r.path.split("/")[3] for r in reporting.requests("api", "POST", "/v2/trace/{id}/enter")
    ]
    labels = {trace_id: f"trace-{n}" for n, trace_id in enumerate(entered)}
    exits = {
        labels[r.path.split("/")[3]]: r.json
        for r in reporting.requests("api", "POST", "/v2/trace/{id}/exit")
    }
    spans: dict[str, list[dict[str, Any]]] = {label: [] for label in labels.values()}
    for upload in reporting.requests("telemetry", "POST", "/trace/{id}/telemetry-upload"):
        spans[labels[upload.path.split("/")[2].replace("-", "")]].extend(upload.json["telemetry"])
    observations = {
        trace: sum(span["name"] == "step.observation" for span in recorded)
        for trace, recorded in spans.items()
    }
    assert exits == {
        "trace-0": {
            "status": "completed",
            "reward": 1.0,
            "metadata": {"env_index": 0, "episode_index": 0, "seed": None, "success": True},
        },
        "trace-1": {
            "status": "completed",
            "reward": 0.0,
            "metadata": {"env_index": 1, "episode_index": 0, "seed": None, "success": False},
        },
        "trace-2": {
            "status": "completed",
            "reward": 0.2,
            "metadata": {"env_index": 0, "episode_index": 1, "seed": None},
        },
    }
    assert observations == {"trace-0": 1, "trace-1": 2, "trace-2": 1}


def frames_in(segments: list[dict[str, Any]]) -> dict[str, int]:
    """How many frames each camera's recorded MP4 segments decode to."""
    counts: dict[str, int] = {}
    for camera in sorted({segment["camera"] for segment in segments}):
        mp4 = b"".join(
            base64.b64decode(segment["segment"]["data"])
            for segment in segments
            if segment["camera"] == camera
        )
        with av.open(io.BytesIO(mp4), mode="r") as container:
            counts[camera] = sum(1 for _ in container.decode(video=0))
    return counts


def recorded(trace: Trace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The trace's observation steps and video segments, in order."""
    payloads = steps(trace.trace_id, schema=ROBOT_STEP_SCHEMA)
    return (
        [p for p in payloads if p.get("source") == "observation"],
        [p for p in payloads if p.get("source") == "video_segment"],
    )


async def test_every_played_tick_streams_to_the_trace_as_state_and_one_video_per_camera(
    tmp_path: Path,
) -> None:
    sim = yam_sim(tmp_path)
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 1.0, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, DirectControl(YamEmbodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    starts = [datetime.fromisoformat(obs["started_at"]) for obs in observations]
    ticks = 2 * 15
    # The opening scene, then one observation and one frame per tick of both moves:
    # the recording keeps every frame however far the encoder falls behind.
    assert frames_in(segments) == {"observation/front": 1 + ticks, "observation/wrist": 1 + ticks}
    assert [obs["tick"] for obs in observations] == list(range(1 + ticks))
    assert observations[-1]["state"]
    # The viewer's clock is the stamps' span: the video's length, not the calls' latency.
    assert [(b - a).total_seconds() for a, b in itertools.pairwise(starts)] == pytest.approx(
        [1 / 15] * ticks, abs=1e-5
    )
    # Each call's body places it on the video.
    assert [(body["steps"], body["elapsed_s"]) for body in agent.bodies()] == [(15, 1.0)] * 2


async def test_a_reply_maps_each_call_to_its_ticks_on_the_video(tmp_path: Path) -> None:
    sim = yam_sim(tmp_path)
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 2.0, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, DirectControl(YamEmbodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    played = [body["steps"] for body in agent.bodies()]
    observations, _ = recorded(trace)
    assert played == [15, 30]
    assert len(observations) == 1 + sum(played)


def requests_in(trace: Trace) -> list[dict[str, Any]]:
    """The trace's inference steps: one per robot request, in order."""
    payloads = steps(trace.trace_id, schema=ROBOT_STEP_SCHEMA)
    return [p for p in payloads if p.get("source") == "inference"]


async def test_every_request_is_recorded_with_how_it_ended_and_the_ticks_it_played(
    tmp_path: Path,
) -> None:
    sim = yam_sim(tmp_path)
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 0.1, "arm": {"j1": -90}}),
        move({"t": 2.0, "arm": {"j1": -20}}),
        ("done", {"reason": "finished"}),
        move({"t": 1.0, "arm": {"j1": 0}}),
    )

    async with arm_env(sim, DirectControl(YamEmbodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    requests = requests_in(trace)
    assert [(r["tick"], r["status"], r["played"], r["chunk_length"]) for r in requests] == [
        (0, "completed", 15, 15),
        (15, "vetoed", 0, 0),
        (15, "completed", 30, 30),
        (45, "refused", 0, 0),
    ]
    assert [bool(r.get("reason")) for r in requests] == [False, True, False, True]
    # Each request spans its call, so it can be matched to the agent's tool call by time.
    for request in requests:
        assert request["started_at"] <= request["ended_at"]
    assert requests[0]["ended_at"] <= requests[1]["started_at"]


async def test_each_tick_records_the_measured_parts_and_what_the_agent_never_saw(
    tmp_path: Path,
) -> None:
    sim = yam_sim(tmp_path)
    agent = ScriptedLLM(move({"t": 1.0, "arm": {"j1": 20}}))

    async with arm_env(sim, DirectControl(YamEmbodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, _ = recorded(trace)
    roles = {key: feature.get("role") for key, feature in observations[-1]["state"].items()}
    assert roles == {
        "observation/state": "state",
        "privileged/cube_pos": "privileged",
        "measured/arm": "measured",
        "measured/gripper": "measured",
    }
    arm = observations[-1]["state"]["measured/arm"]
    assert arm["names"] == ["j1", "j2", "j3", "j4", "j5", "j6"]
    assert arm["values"][0] == pytest.approx(np.radians(20), abs=np.radians(2))
    assert observations[-1]["state"]["privileged/cube_pos"]["names"] == ["x", "y", "z"]


async def test_an_episode_that_only_calls_done_still_records_the_opening_scene(
    tmp_path: Path,
) -> None:
    sim = yam_sim(tmp_path)
    agent = ScriptedLLM(("done", {"reason": "the cube is already lifted"}))

    async with arm_env(sim, DirectControl(YamEmbodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    assert [obs["tick"] for obs in observations] == [0]
    assert frames_in(segments) == {"observation/front": 1, "observation/wrist": 1}
    assert requests_in(trace) == []


class AbandonsMidMove(Agent):
    """Starts a long move, then fails once ``moving`` is set, leaving the move playing.

    The call stays open until the rollout closes its client, after grading has ended the episode.
    """

    def __init__(self, moving: threading.Event) -> None:
        super().__init__()
        self.moving = moving
        self.playing: asyncio.Task[ToolResult] | None = None

    async def __call__(self, run: Run) -> None:
        client = cast("MCPClient", await run.client.open("control"))
        schema = next(t for t in await client.list_tools() if t.name == "move").inputSchema
        arguments = filled(schema, {"keyframes": [{"t": 10.0, "arm": {"j1": 40}}], "note": "go"})
        self.playing = asyncio.create_task(client.call_tool("move", arguments))
        assert await asyncio.to_thread(self.moving.wait, 30)
        raise RuntimeError("the agent gave up")


async def test_ending_the_episode_mid_move_ends_the_recording_with_the_ticks_played(
    tmp_path: Path,
) -> None:
    moving = threading.Event()

    class StallsAfterThreeTicks(GymBridge):
        """A bridge that stops reporting observations after its third tick, so a move stalls.

        The sim plays a whole move in a second or so, so without the stall a move can finish
        before grading ends the episode.
        """

        stepped = 0

        def step(self, action: NDArray[Any]) -> Any:
            self.stepped += 1
            if self.stepped >= 3:
                moving.set()
            return super().step(action)

        def get_observation(self) -> Any:
            return None if self.stepped >= 3 else super().get_observation()

    sim = yam_sim(tmp_path, bridge=StallsAfterThreeTicks)
    agent = AbandonsMidMove(moving)

    async with arm_env(sim, DirectControl(YamEmbodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    # The move was still playing when the episode ended: its call ended with the client.
    assert agent.playing is not None
    with pytest.raises(MCPError, match="Connection closed"):
        await agent.playing
    observations, segments = recorded(trace)
    ticks = [obs["tick"] for obs in observations]
    assert trace.status == "error"
    # The opening scene and the ticks played until the episode ended, in order. Ticks
    # the sim plays after that are not recorded.
    assert ticks == list(range(len(ticks)))
    assert 3 <= len(ticks) <= 1 + sim.stepped
    assert set(frames_in(segments).values()) == {len(ticks)}


async def test_a_camera_the_encoder_cannot_encode_costs_the_video_not_the_rollout(
    tmp_path: Path,
) -> None:
    # A 1x1 frame is a valid image for the model but crops to nothing for H.264,
    # so the encoder dies on the first frame while the move keeps streaming ticks.
    sim = yam_sim(tmp_path, image_size=1)
    agent = ScriptedLLM(move({"t": 1.0, "arm": {"j1": 10}}))

    async with arm_env(sim, DirectControl(YamEmbodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    assert agent.bodies()[0]["steps"] == 15
    assert [obs["tick"] for obs in observations] == list(range(1 + 15))
    assert segments == []
