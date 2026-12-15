"""What rua's video stream does with hud 0.6: the observer, and the clips agents send.

The cube-left fixture is a cube pushed left for 2 s, cut by rua's own encoder into an init segment
and two fragments (0 to 1 s, 1 s to 2.07 s). The model clients are doubles; nothing is networked.
"""

from __future__ import annotations

import base64
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import pytest
from hud import Task
from hud.agents import GeminiAgent, OpenAIAgent
from hud.agents.openai_compatible.agent import OpenAIChatRunState
from hud.agents.types import GeminiConfig, OpenAIConfig
from hud.capabilities import MCPClient
from hud.eval.file_tracking import ObservationBuffer, ObservedRecord, observation_observer
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from hud.types import ImageContent, TextContent, ToolCall, ToolResult, VideoContent

from rua.direct import DirectControl
from rua.direct.chat_agent import IMAGE_STUB, ChatHorizonAgent, ChatHorizonConfig
from tests.conftest import ROBOT_STEP_SCHEMA, spans, steps

from .cube_sim import cube_embodiment
from .sims import NATIVE, arm_env, cube_sim, filled, move, served

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.capabilities import Capability

FIXTURE = Path(__file__).parent / "fixtures" / "video" / "cube-left"
FILES = [(FIXTURE / name).read_bytes() for name in ("init.mp4", "fragment-1.m4s", "fragment-2.m4s")]
SPANS = [(0, 0), (0, 1_000_000), (1_000_000, 2_066_666)]
STAMP = {"t0": 0, "t1": 1_000_000, "fps": 30}


def mp4(*indices: int) -> bytes:
    return b"".join(FILES[index] for index in indices)


async def clipped(agent_class: type, config: type, **stamp: Any) -> tuple[Any, ToolResult]:
    """An agent with a model client that must never be called, and a stamped result it clipped."""
    agent = agent_class(config(model="m", model_client=SimpleNamespace(), video_clips=True))
    image_meta = {"hud/video": {"camera": "observation/front", "t": 1_000_000}}
    result = ToolResult(
        content=[
            TextContent(type="text", text="ok"),
            ImageContent(type="image", data="aW1n", mimeType="image/jpeg", meta=image_meta),
        ],
        meta={"hud/video": {**STAMP, **stamp}},
    )
    buffer = ObservationBuffer()
    for index, (t0, t1) in enumerate(SPANS):
        data = base64.b64encode(FILES[index]).decode()
        payload = {"camera": "observation/front", "index": index, "t0": t0, "t1": t1}
        buffer.add(ObservedRecord("step.video_segment", {**payload, "segment": {"data": data}}))
    await agent._append_clip(SimpleNamespace(observations=buffer), result)  # noqa: SLF001
    return agent, result


@asynccontextmanager
async def observing(tmp_path: Path, buffer: ObservationBuffer) -> AsyncGenerator[Any]:
    """A served episode a rollout observes into ``buffer``; yields the trace id and the tools."""
    trace_id = str(uuid4())
    control = DirectControl(cube_embodiment("joint_abs"), settings=NATIVE)
    async with served(tmp_path, control) as (observations, tools, _):
        capabilities: list[Capability] = [observations, tools]
        by_name = {capability.name: capability for capability in capabilities}
        dialled = SimpleNamespace(
            manifest=SimpleNamespace(bindings=capabilities), binding=by_name.__getitem__
        )
        client = await MCPClient.connect(tools)
        try:
            async with observation_observer(dialled, trace_id, buffer):
                yield trace_id, client
        finally:
            await client.close()


async def test_a_moves_stamps_survive_the_wire_and_its_video_reaches_the_trace_at_once(
    tmp_path: Path,
) -> None:
    buffer = ObservationBuffer()
    async with observing(tmp_path, buffer) as (trace_id, client):
        schema = next(t for t in await client.list_tools() if t.name == "move").inputSchema
        name, arguments = move({"t": 1.0, "arm": {"j1": 20}})
        result = await client.call_tool(name, filled(schema, arguments))
        started = time.monotonic()
        assert await buffer.wait_for(
            lambda records: any(
                r.name == "step.video_segment" and r.payload["t1"] for r in records
            ),
            timeout=10,
        )
        assert time.monotonic() - started < 1.0

    assert result.meta is not None
    cameras = ["observation/front", "observation/wrist"]
    assert result.meta["hud/video"] == {"t0": 0, "t1": 1_066_666, "fps": 15, "cameras": cameras}
    images = [block for block in result.content if isinstance(block, ImageContent)]
    assert [block.meta for block in images] == [
        {"hud/video": {"camera": camera, "t": 1_000_000}} for camera in cameras
    ]
    wire = json.loads(result.model_dump_json(by_alias=True))
    assert ToolResult.model_validate(wire) == result
    exported = spans(trace_id)
    assert {s["name"] for s in exported} == {
        "step.observation",
        "step.inference",
        "step.video_segment",
    }
    assert all(s["attributes"]["hud.schema"] == ROBOT_STEP_SCHEMA for s in exported)
    assert len(steps(trace_id, schema=ROBOT_STEP_SCHEMA)) == len(buffer.records)


@pytest.mark.parametrize(
    ("stamp", "joined"),
    [
        ({"t0": 0, "t1": 900_000}, (0, 1)),
        ({"t0": 500_000, "t1": 1_500_000}, (0, 1, 2)),
        ({"t0": 1_200_000, "t1": 2_000_000}, (0, 2)),
    ],
)
async def test_the_clip_is_the_init_and_exactly_the_fragments_inside_the_stamp(
    stamp: dict[str, int], joined: tuple[int, ...]
) -> None:
    _, result = await clipped(OpenAIAgent, OpenAIConfig, **stamp)

    [clip] = [block for block in result.content if isinstance(block, VideoContent)]
    assert base64.b64decode(clip.data) == mp4(*joined)
    assert clip.meta == {"hud/video": {**STAMP, **stamp, "camera": "observation/front"}}


async def test_kimi_and_gemini_on_openrouter_get_the_clip_as_a_video_url_and_forget_old_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = OpenAIChatRunState(messages=[{"role": "user", "content": "go"}])
    for call_id in ("old", "new"):
        agent, result = await clipped(ChatHorizonAgent, ChatHorizonConfig, t1=1_000_000)
        agent.config.image_turns = 1
        call = ToolCall(id=call_id, name="move", arguments={})
        state.messages.extend(agent._format_result(call, result, state))  # noqa: SLF001

    [url] = [p for p in state.messages[2]["content"] if p["type"] == "video_url"]
    assert (
        url["video_url"]["url"] == "data:video/mp4;base64," + base64.b64encode(mp4(0, 1)).decode()
    )

    async def answer(*_: Any, **__: Any) -> None:
        return None

    monkeypatch.setattr("hud.agents.openai_compatible.agent.OpenAIChatAgent.get_response", answer)
    await agent.get_response(state)

    assert {ref["tool_call_id"] for ref in state.observed} == {"new"}
    assert [p.get("text") for p in state.messages[2]["content"][1:]] == [IMAGE_STUB] * 2
    assert state.messages[4]["content"][2]["type"] == "video_url"


@pytest.mark.parametrize(("fps", "sent"), [(30, 24), (15, 15)])
async def test_gemini_gets_the_clip_as_an_inline_video_part_with_fps_capped_at_24(
    fps: int, sent: int
) -> None:
    agent, result = await clipped(GeminiAgent, GeminiConfig, fps=fps)

    content = agent._format_result(ToolCall(id="c", name="move", arguments={}), result, None)  # type: ignore[arg-type]  # noqa: SLF001

    video = content.parts[-1]
    assert (video.inline_data.mime_type, video.inline_data.data) == ("video/mp4", mp4(0, 1))
    assert video.video_metadata.fps == sent


class FakeOpenAI:
    """The Responses and Files APIs as far as ``OpenAIAgent`` uses them: one move, then done."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.uploads: list[tuple[str, bytes, str]] = []
        self.deleted: list[str] = []
        self.files = SimpleNamespace(create=self._upload, delete=self.deleted.append)
        self.responses = SimpleNamespace(create=self._respond)

    async def _upload(self, *, file: tuple[str, bytes, str], purpose: str) -> Any:
        assert purpose == "user_data"
        self.uploads.append(file)
        return SimpleNamespace(id=f"file-{len(self.uploads)}")

    async def _respond(self, **request: Any) -> Any:
        self.requests.append(request)
        output = []
        if len(self.requests) == 1:
            tool = next(t for t in request["tools"] if t.get("name") == "move")
            arguments = filled(tool["parameters"], move({"t": 1.0, "arm": {"j1": 20}})[1])
            output = [
                SimpleNamespace(
                    type="function_call",
                    call_id="c1",
                    name="move",
                    arguments=json.dumps(arguments),
                )
            ]
        return SimpleNamespace(
            id="r", model="m", output=output, usage=None, incomplete_details=None
        )


async def test_astra_uploads_each_cameras_clip_and_reads_it_with_video_read_then_deletes_it(
    tmp_path: Path,
) -> None:
    client = FakeOpenAI()
    agent = OpenAIAgent(OpenAIConfig(model="astra", model_client=client, video_clips=True))

    control = DirectControl(cube_embodiment("joint_abs"), settings=NATIVE)
    async with arm_env(cube_sim(tmp_path, reference="joint_abs"), control) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    assert [(name, mime, data[4:8]) for name, data, mime in client.uploads] == [
        ("clip.mp4", "video/mp4", b"ftyp")
    ] * 2
    first, second = client.requests
    assert {"type": "video_read", "execution": "server"} in first["tools"]
    parts = [p for item in second["input"] for p in item.get("content", []) if isinstance(p, dict)]
    for file_id in ("file-1", "file-2"):
        assert {"type": "input_video_reference", "execution": "server", "file_id": file_id} in parts
    assert client.deleted == ["file-1", "file-2"]
