"""What a robot run reports: its traces, their outcomes, and every tick as state and video.

Direct control streams each played tick of a rollout. It is run as a user runs it; the
cases assert what the platform recorded and the trace spans it can replay.
"""

from __future__ import annotations

import asyncio
import base64
import io
import itertools
import json
import threading
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast

import av
import numpy as np
import pytest
from hud import Task
from hud.agents.base import Agent
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from hud.telemetry import flush
from mcp.shared.exceptions import MCPError

from rua.direct import DirectControl
from rua.sim import GymBridge
from rua.telemetry.recorder import TraceRecorder
from rua.telemetry.steps import StateFeature
from tests.conftest import ROBOT_STEP_SCHEMA, steps

from .cube_sim import CubeSim, cube_contract, cube_embodiment
from .sims import ScriptedLLM, arm_env, cube_sim, filled, move

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run, Trace
    from hud.capabilities import MCPClient
    from hud.types import ToolResult
    from numpy.typing import NDArray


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
    return recorded_by(trace.trace_id)


def recorded_by(trace_id: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payloads = steps(trace_id, schema=ROBOT_STEP_SCHEMA)
    return (
        [p for p in payloads if p.get("source") == "observation"],
        [p for p in payloads if p.get("source") == "video_segment"],
    )


async def test_every_played_tick_streams_to_the_trace_as_state_and_one_video_frame(
    tmp_path: Path,
) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 1.0, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    starts = [datetime.fromisoformat(obs["started_at"]) for obs in observations]
    ticks = 2 * 15
    # The opening scene, then one frame per tick of both moves: the sim runs below the video's
    # frame rate, so the recording keeps every frame however far the encoder falls behind.
    assert frames_in(segments) == {"observation/front": 1 + ticks, "observation/wrist": 1 + ticks}
    assert {segment["fps"] for segment in segments} == {15}
    assert [obs["tick"] for obs in observations] == list(range(1 + ticks))
    assert observations[-1]["state"]
    # The viewer's clock is the stamps' span: the video's length, not the calls' latency.
    assert [(b - a).total_seconds() for a, b in itertools.pairwise(starts)] == pytest.approx(
        [1 / 15] * ticks, abs=1e-5
    )
    # Each call's body places it on the video.
    assert [(body["steps"], body["elapsed_s"]) for body in agent.bodies()] == [(15, 1.0)] * 2


async def test_a_fast_sim_records_one_state_span_per_30_fps_video_frame(
    tmp_path: Path,
) -> None:
    contract = cube_contract("joint_abs")
    contract["control_rate"] = 100
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(contract))
    sim = GymBridge(lambda: CubeSim(reference="joint_abs"), contract=path)
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 0.55, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    assert [body["steps"] for body in agent.bodies()] == [100, 55]
    # Frame k is the first tick at or after k / 30 s, and carries that tick's state span. The
    # last move ends between two frames, so its final tick has a state span and no frame.
    frame_ticks = [-(-100 * k // 30) for k in range(47)]
    assert frames_in(segments) == {"observation/front": 47, "observation/wrist": 47}
    assert [obs["tick"] for obs in observations] == [*frame_ticks, 155]
    # A segment's fps counts ticks per second of video time: the viewer shows tick t at t / fps,
    # which must fall inside the frame that holds that tick.
    assert {segment["fps"] for segment in segments} == {100}
    for frame, tick in enumerate(frame_ticks):
        assert frame / 30 <= tick / 100 < (frame + 1) / 30
    for camera in {segment["camera"] for segment in segments}:
        mp4 = b"".join(
            base64.b64decode(segment["segment"]["data"])
            for segment in segments
            if segment["camera"] == camera
        )
        with av.open(io.BytesIO(mp4), mode="r") as container:
            stream = container.streams.video[0]
            assert stream.average_rate == 30
            assert float(stream.duration * stream.time_base) == pytest.approx(47 / 30, abs=0.04)


async def test_a_reply_maps_each_call_to_its_ticks_on_the_video(tmp_path: Path) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 2.0, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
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
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 0.1, "arm": {"j1": -90}}),
        move({"t": 2.0, "arm": {"j1": -20}}),
        ("done", {"reason": "finished"}),
        move({"t": 1.0, "arm": {"j1": 0}}),
    )

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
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
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(move({"t": 1.0, "arm": {"j1": 20}}))

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, _ = recorded(trace)
    roles = {key: feature.get("role") for key, feature in observations[-1]["state"].items()}
    arm = observations[-1]["state"]["measured/arm"]
    assert roles == {
        "observation/state": "state",
        "privileged/cube_pos": "privileged",
        "measured/arm": "measured",
        "measured/gripper": "measured",
    }
    assert arm["values"][0] == pytest.approx(np.radians(20), abs=np.radians(2))
    assert observations[0]["state"]["privileged/cube_pos"]["names"] == ["x", "y", "z"]
    assert observations[0]["state"]["measured/arm"]["names"] == ["j1", "j2", "j3"]


def test_a_measured_feature_that_repeats_another_features_values_is_left_out() -> None:
    recorder = TraceRecorder(trace_id=str(uuid.uuid4()), fps=10)
    joints = [
        [0.0] * 4,
        [0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 0.3, 0.5],
        [0.1, 0.2, 0.3, 0.6],
        [0.9] * 4,
    ]
    wrist = [[0.0, 0.0], [0.2, 0.3], [0.2, 0.3], [0.7, 0.3], [0.2, 0.3]]
    for tick, (values, held) in enumerate(zip(joints, wrist, strict=True)):
        recorder.record_observation(
            {"joints": np.array(values)},
            tick=tick,
            measured={
                "measured/wrist": StateFeature(names=["w1", "w2"], values=held, role="measured")
            },
        )
    recorder.close()
    flush()

    recorded_steps = steps(recorder.trace_id, schema=ROBOT_STEP_SCHEMA)
    # The wrist's first values are all equal, so it is not compared yet. Once its values differ
    # it is found to repeat the joints, left out while it does, and recorded again, for good,
    # when it stops.
    assert ["measured/wrist" in step["state"] for step in recorded_steps] == [
        True,
        False,
        False,
        True,
        True,
    ]
    named = [
        step for step in recorded_steps if step["state"].get("measured/wrist", {}).get("names")
    ]
    assert len(named) == 1
    assert recorded_steps[0]["state"]["joints"]["values"] == joints[0]


def test_each_video_frame_and_state_span_come_from_the_first_tick_at_its_time() -> None:
    recorder = TraceRecorder(trace_id=str(uuid.uuid4()), fps=100, video_fps=30)
    for tick in range(12):
        frame = np.full((16, 16, 3), 10 * tick, dtype=np.uint8)
        recorder.record_observation({"camera": frame, "joints": np.array([tick, 0])}, tick=tick)
    recorder.close()
    flush()

    observations, segments = recorded_by(recorder.trace_id)
    mp4 = b"".join(base64.b64decode(segment["segment"]["data"]) for segment in segments)
    with av.open(io.BytesIO(mp4), mode="r") as container:
        shown = [int(frame.to_ndarray(format="gray").mean()) for frame in container.decode(video=0)]
    assert shown == pytest.approx([0, 40, 70, 100], abs=4)
    # The state of the newest tick, 11, is held between frames and written when the recorder closes.
    assert [obs["tick"] for obs in observations] == [0, 4, 7, 10, 11]
    assert [obs["state"]["joints"]["values"][0] for obs in observations] == [0, 4, 7, 10, 11]


async def test_a_features_names_are_recorded_on_its_first_span_only(tmp_path: Path) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(move({"t": 1.0, "arm": {"j1": 20}}))

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, _ = recorded(trace)
    first, *rest = (obs["state"] for obs in observations)
    assert first["observation/state"]["names"] == ["j1", "j2", "j3", "grip"]
    assert first["privileged/cube_pos"]["names"] == ["x", "y", "z"]
    assert rest
    assert all(not feature["names"] for state in rest for feature in state.values())


async def test_state_and_action_values_are_recorded_as_shortest_float32(tmp_path: Path) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(move({"t": 1.0, "arm": {"j1": 20}}))

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, _ = recorded(trace)
    [request] = requests_in(trace)
    recorded_values = [
        value
        for obs in observations
        for feature in obs["state"].values()
        for value in feature["values"]
    ] + [value for row in request["chunk"] for value in row]
    assert recorded_values
    for value in recorded_values:
        assert value == float(str(np.float32(value)))
        assert len(repr(value)) <= 12


async def test_an_episode_that_only_calls_done_still_records_the_opening_scene(
    tmp_path: Path,
) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(("done", {"reason": "the cube is already lifted"}))

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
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

    sim = cube_sim(tmp_path, reference="joint_abs", bridge=StallsAfterThreeTicks)
    agent = AbandonsMidMove(moving)

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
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
    sim = cube_sim(tmp_path, reference="joint_abs", image_size=1)
    agent = ScriptedLLM(move({"t": 1.0, "arm": {"j1": 10}}))

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    assert agent.bodies()[0]["steps"] == 15
    assert [obs["tick"] for obs in observations] == list(range(1 + 15))
    assert segments == []
