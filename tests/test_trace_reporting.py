"""What a robot run reports: every tick as state and video, and every request as an action.

Direct control hands each played tick of an episode to its outbox, which the rollout polls and
exports as the trace's spans. The cases run as a user runs it and assert the outbox's records, the
spans they become, and the stamps a reply carries.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import threading
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import urlsplit

import av
import numpy as np
import pytest
from hud import Task
from hud.agents.base import Agent
from hud.capabilities import MCPClient
from hud.environment.utils import read_frame, send_frame
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from mcp.shared.exceptions import MCPError

from rua.direct import DirectControl
from rua.sim import GymBridge
from rua.telemetry.recorder import TraceRecorder
from tests.conftest import ROBOT_STEP_SCHEMA, steps

from .cube_sim import CubeSim, cube_contract, cube_embodiment
from .sims import NATIVE, ScriptedLLM, arm_env, cube_sim, filled, move, served

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run, Trace
    from hud.capabilities import Capability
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


def ticks_of(observations: list[dict[str, Any]], rate: int = 15) -> list[int]:
    """The control tick each observation step's ``t`` stamps."""
    return [round(obs["t"] * rate / 1_000_000) for obs in observations]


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
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        move({"t": 1.0, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"), settings=NATIVE)) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    ticks = 2 * 15
    # The opening scene, then one observation and one frame per tick of both moves:
    # the recording keeps every frame however far the encoder falls behind.
    assert frames_in(segments) == {"observation/front": 1 + ticks, "observation/wrist": 1 + ticks}
    assert [obs["t"] for obs in observations] == [k * 1_000_000 // 15 for k in range(1 + ticks)]
    assert observations[-1]["state"]
    # Each call's body places it on the video, and its stamp says which video time it played,
    # from the last call's end, so the first call's clip opens on the reset scene, and of which
    # cameras.
    assert [(body["steps"], body["elapsed_s"]) for body in agent.bodies()] == [(15, 1.0)] * 2
    cameras = ["observation/front", "observation/wrist"]
    assert [result.meta["hud/video"] for result in agent.results if result.meta] == [
        {"t0": 0, "t1": 1_066_666, "fps": 15, "cameras": cameras},
        {"t0": 1_066_666, "t1": 2_066_666, "fps": 15, "cameras": cameras},
    ]
    # A flush closes each camera's fragment at every call's end, so a call's video is whole
    # fragments, and the camera's fragments tile the video.
    front = [s for s in segments if s["camera"] == "observation/front" and s["index"]]
    assert [(s["t0"], s["t1"]) for s in front] == [(0, 1_066_666), (1_066_666, 2_066_666)]
    # One clock: each move's action, stamp, observations and joined fragments share its span.
    stamps = [result.meta["hud/video"] for result in agent.results if result.meta]
    for action, stamp in zip(requests_in(trace), stamps, strict=True):
        span = (stamp["t0"], stamp["t1"])
        assert (action["t0"], action["t1"]) == span
        inside = [obs for obs in observations if span[0] <= obs["t"] < span[1]]
        assert len(inside) == 16 - stamps.index(stamp)
        for camera in ("observation/front", "observation/wrist"):
            joined = [
                s
                for s in segments
                if s["camera"] == camera and s["index"] and s["t0"] < span[1] and s["t1"] > span[0]
            ]
            assert (joined[0]["t0"], joined[-1]["t1"]) == span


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
    # Frame k and its state span come from the tick nearest k / 30 s. The last move ends between
    # two frames, so its final tick has a state span and no frame.
    frame_ticks = [(2 * k * 100 + 30) // 60 for k in range(47)]
    assert frames_in(segments) == {"observation/front": 47, "observation/wrist": 47}
    assert ticks_of(observations, 100) == [*frame_ticks, 155]
    for frame, tick in enumerate(frame_ticks):
        assert abs(tick / 100 - frame / 30) <= 1 / 200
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


def test_each_video_frame_and_state_span_come_from_the_tick_nearest_its_time() -> None:
    records: list[tuple[str, dict[str, Any]]] = []
    recorder = TraceRecorder(outbox=lambda *record: records.append(record), fps=100, video_fps=30)
    for tick in range(12):
        frame = np.full((16, 16, 3), 10 * tick, dtype=np.uint8)
        recorder.record_observation({"camera": frame, "joints": np.array([tick, 0])}, tick=tick)
    recorder.close()

    observations = [payload for name, payload in records if name == "observation"]
    segments = [payload for name, payload in records if name == "video_segment"]
    mp4 = b"".join(base64.b64decode(segment["segment"]["data"]) for segment in segments)
    with av.open(io.BytesIO(mp4), mode="r") as container:
        shown = [int(frame.to_ndarray(format="gray").mean()) for frame in container.decode(video=0)]
    assert shown == pytest.approx([0, 30, 70, 100], abs=4)
    # The newest tick, 11, falls between frames: its state is held and written on close.
    assert ticks_of(observations, 100) == [0, 3, 7, 10, 11]
    assert [obs["state"]["joints"]["values"][0] for obs in observations] == [0, 3, 7, 10, 11]


def test_a_tick_gap_repeats_the_last_frame_so_the_video_keeps_sim_time() -> None:
    records: list[tuple[str, dict[str, Any]]] = []
    recorder = TraceRecorder(outbox=lambda *record: records.append(record), fps=10, video_fps=10)
    for tick in [0, 1, 2, 6]:
        frame = np.full((16, 16, 3), 30 * tick, dtype=np.uint8)
        recorder.record_observation({"camera": frame}, tick=tick)
    recorder.close()

    segments = [payload for name, payload in records if name == "video_segment"]
    mp4 = b"".join(base64.b64decode(segment["segment"]["data"]) for segment in segments)
    with av.open(io.BytesIO(mp4), mode="r") as container:
        shown = [int(frame.to_ndarray(format="gray").mean()) for frame in container.decode(video=0)]
    assert shown == pytest.approx([0, 30, 60, 60, 60, 60, 180], abs=4)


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
    """The trace's action steps: one per robot request, in order."""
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
    assert [(r["name"], r["t0"], r["t1"], r["status"]) for r in requests] == [
        ("move", 0, 1_066_666, "completed"),
        ("move", 1_066_666, 1_066_666, "vetoed"),
        ("move", 1_066_666, 3_066_666, "completed"),
        ("move", 3_066_666, 3_066_666, "refused"),
    ]
    assert [bool(r.get("reason")) for r in requests] == [False, True, False, True]
    assert [len(r["chunk"]) for r in requests] == [15, 0, 30, 0]
    assert requests[0]["names"] and len(requests[0]["chunk"][0]) == len(requests[0]["names"])
    # Each request spans its call, so it can be matched to the agent's tool call by time.
    for request in requests:
        assert request["started_at"] <= request["ended_at"]
    assert requests[0]["ended_at"] <= requests[1]["started_at"]


async def test_two_tries_are_one_recording_with_continuous_time_and_one_init_per_camera(
    tmp_path: Path,
) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        ("reset", {}),
        move({"t": 1.0, "arm": {"j1": -20}}),
    )
    control = DirectControl(cube_embodiment("joint_abs"), settings={"tries": 2})

    async with arm_env(sim, control) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    times = [obs["t"] for obs in observations]
    assert times == sorted(set(times))
    # The reset's scene is the next tick, and each action starts where the last one ended.
    actions = requests_in(trace)
    assert [a["name"] for a in actions] == ["move", "reset", "move"]
    assert [a["t0"] for a in actions[1:]] == [a["t1"] for a in actions[:-1]]
    stamps = [result.meta["hud/video"] for result in agent.results if result.meta]
    assert [(s["t0"], s["t1"]) for s in stamps] == [(a["t0"], a["t1"]) for a in actions]
    shown = [c.meta["hud/video"]["t"] for c in agent.results[1].content if c.type == "image"]
    assert all(actions[1]["t0"] <= t < actions[1]["t1"] for t in shown) and shown
    assert frames_in(segments) == dict.fromkeys(("observation/front", "observation/wrist"), 32)
    inits = [s["camera"] for s in segments if s["index"] == 0]
    assert sorted(inits) == ["observation/front", "observation/wrist"]


async def test_each_tick_records_the_measured_parts_and_what_the_agent_never_saw(
    tmp_path: Path,
) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(move({"t": 1.0, "arm": {"j1": 20}}))

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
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
    assert arm["names"] == ["j1", "j2", "j3"]
    assert arm["values"][0] == pytest.approx(np.radians(20), abs=np.radians(2))
    assert observations[-1]["state"]["privileged/cube_pos"]["names"] == ["x", "y", "z"]


async def test_an_episode_that_only_calls_done_still_records_the_opening_scene(
    tmp_path: Path,
) -> None:
    sim = cube_sim(tmp_path, reference="joint_abs")
    agent = ScriptedLLM(("done", {"reason": "the cube is already lifted"}))

    async with arm_env(sim, DirectControl(cube_embodiment("joint_abs"))) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    observations, segments = recorded(trace)
    assert [obs["t"] for obs in observations] == [0]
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
    ticks = ticks_of(observations)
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
    assert ticks_of(observations) == list(range(1 + 15))
    assert segments == []


class Rollout:
    """A rollout's side of the observations capability: one connection that asks and reads."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader, self.writer = reader, writer

    @classmethod
    async def connect(cls, capability: Capability) -> Rollout:
        url = urlsplit(capability.url)
        return cls(*await asyncio.open_connection(url.hostname, url.port, limit=2**28))

    async def records(self, method: str) -> list[dict[str, Any]]:
        params = {"observation": "step"}
        await send_frame(
            self.writer, {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        )
        reply = await read_frame(self.reader, max_bytes=2**28)
        assert reply is not None
        return reply["result"]["records"]


async def move_once(tools: Capability) -> ToolResult:
    client = await MCPClient.connect(tools)
    try:
        schema = next(t for t in await client.list_tools() if t.name == "move").inputSchema
        name, arguments = move({"t": 1.0, "arm": {"j1": 20}})
        return await client.call_tool(name, filled(schema, arguments))
    finally:
        await client.close()


async def test_the_stream_starts_at_the_reset_and_closing_it_returns_the_video_tails(
    tmp_path: Path,
) -> None:
    async with served(tmp_path) as (observations, _, _):
        assert observations.params == {"observations": {"step": ROBOT_STEP_SCHEMA}}
        rollout = await Rollout.connect(observations)

        assert await rollout.records("open") == []
        # The opening scene was recorded before anyone opened the stream, with no tool call.
        [scene] = await rollout.records("poll")
        assert (scene["name"], scene["payload"]["t"]) == ("observation", 0)
        assert await rollout.records("poll") == []
        tails = await rollout.records("close")

    assert sorted((r["payload"]["camera"], r["payload"]["index"]) for r in tails) == [
        ("observation/front", 0),
        ("observation/front", 1),
        ("observation/wrist", 0),
        ("observation/wrist", 1),
    ]


async def test_without_video_native_a_move_is_stamped_and_fragments_stay_fixed(
    tmp_path: Path,
) -> None:
    async with served(tmp_path) as (observations, tools, _):
        rollout = await Rollout.connect(observations)
        await rollout.records("open")
        result = await move_once(tools)
        records = await rollout.records("poll")

    assert result.meta is not None
    cameras = ["observation/front", "observation/wrist"]
    assert result.meta["hud/video"] == {"t0": 0, "t1": 1_066_666, "fps": 15, "cameras": cameras}
    assert [c.meta for c in result.content if c.type == "image"] == [
        {"hud/video": {"camera": camera, "t": 1_000_000}} for camera in cameras
    ]
    assert "video_segment" not in [r["name"] for r in records]


async def test_a_full_outbox_drops_what_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("rua.direct.control.OUTBOX_BYTES", 10_000)
    async with served(tmp_path) as (observations, tools, _):
        await move_once(tools)
        records = await (await Rollout.connect(observations)).records("poll")

    assert [r["name"] for r in records].count("video_segment") < 4
    assert "the observations outbox is full" in caplog.text
