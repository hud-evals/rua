"""What rua's video does with hud 0.6: the env records it to the trace, and cuts the clips agents
send.

The cube-left fixture is a cube pushed left for 2 s, cut by rua's own encoder into an init segment
and two fragments (0 to 1 s, 1 s to 2.07 s). The model clients are doubles; nothing is networked.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import av
import pytest
from hud.agents import GeminiAgent
from hud.agents.openai_compatible.agent import OpenAIChatRunState
from hud.agents.types import GeminiConfig
from hud.capabilities import MCPClient
from hud.telemetry.context import set_trace_context
from hud.types import (
    ImageContent,
    TextContent,
    ToolCall,
    ToolResult,
    VideoContent,
    VideoSegmentStep,
)

from rua.direct import DirectControl
from rua.direct.chat_agent import IMAGE_STUB, ChatHorizonAgent, ChatHorizonConfig
from rua.telemetry.video import Tape
from tests.conftest import ROBOT_STEP_SCHEMA, spans

from .cube_sim import cube_embodiment
from .sims import NATIVE, filled, move, served

FIXTURE = Path(__file__).parent / "fixtures" / "video" / "cube-left"
FILES = [(FIXTURE / name).read_bytes() for name in ("init.mp4", "fragment-1.m4s", "fragment-2.m4s")]
SPANS = [(0, 0), (0, 1_000_000), (1_000_000, 2_066_666)]
STAMP = {"t0": 0, "t1": 1_000_000, "fps": 30}
CAMERAS = ["observation/front", "observation/wrist"]


def mp4(*indices: int) -> bytes:
    return b"".join(FILES[index] for index in indices)


def frames(clip: bytes) -> int:
    with av.open(io.BytesIO(clip), mode="r") as container:
        return sum(1 for _ in container.decode(video=0))


def clip_result(**stamp: Any) -> ToolResult:
    """A move's result as hud's MCP client hands it to an agent: a stamped image and clip."""
    image_meta = {"hud/video": {"camera": "observation/front", "t": 1_000_000}}
    clip_meta = {"hud/video": {**STAMP, **stamp, "camera": "observation/front"}}
    return ToolResult(
        content=[
            TextContent(type="text", text="ok"),
            ImageContent(type="image", data="aW1n", mimeType="image/jpeg", meta=image_meta),
            VideoContent(
                type="video",
                data=base64.b64encode(mp4(0, 1)).decode(),
                mimeType="video/mp4",
                meta=clip_meta,
            ),
        ],
        meta={"hud/video": {**STAMP, **stamp}},
    )


async def test_a_video_native_move_returns_each_cameras_clip_and_records_to_the_trace(
    tmp_path: Path,
) -> None:
    trace_id = str(uuid4())
    control = DirectControl(cube_embodiment("joint_abs"), settings=NATIVE)
    with set_trace_context(trace_id):
        async with served(tmp_path, control) as (tools, _):
            client = await MCPClient.connect(tools)
            try:
                schema = next(t for t in await client.list_tools() if t.name == "move").inputSchema
                name, arguments = move({"t": 1.0, "arm": {"j1": 20}})
                result = await client.call_tool(name, filled(schema, arguments))
            finally:
                await client.close()

    played = {"t0": 0, "t1": 1_066_666, "fps": 15}
    assert tools.params["telemetry"] is True
    assert result.meta is not None
    assert result.meta["hud/video"] == {**played, "cameras": CAMERAS}
    clips = [block for block in result.content if isinstance(block, VideoContent)]
    assert [clip.meta for clip in clips] == [
        {"hud/video": {**played, "camera": camera}} for camera in CAMERAS
    ]
    assert [frames(base64.b64decode(clip.data)) for clip in clips] == [16, 16]
    wire = json.loads(result.model_dump_json(by_alias=True))
    assert ToolResult.model_validate(wire) == result
    exported = {(s["name"], s["attributes"]["hud.schema"]) for s in spans(trace_id)}
    assert exported == {
        ("step.observation", ROBOT_STEP_SCHEMA),
        ("step.inference", ROBOT_STEP_SCHEMA),
        ("step.video_segment", VideoSegmentStep.schema_tag),
    }


@pytest.mark.parametrize(
    ("stamp", "joined"),
    [
        ({"t0": 0, "t1": 900_000}, (0, 1)),
        ({"t0": 500_000, "t1": 1_500_000}, (0, 1, 2)),
        ({"t0": 1_200_000, "t1": 2_000_000}, (0, 2)),
    ],
)
def test_the_clip_is_the_init_and_exactly_the_fragments_inside_the_stamp(
    stamp: dict[str, int], joined: tuple[int, ...]
) -> None:
    tape = Tape()
    for index, (t0, t1) in enumerate(SPANS):
        data = base64.b64encode(FILES[index]).decode()
        segment = VideoContent(type="video", data=data, mimeType="video/mp4")
        tape.keep(VideoSegmentStep(camera="front", index=index, t0=t0, t1=t1, segment=segment))

    assert tape.clip("front", stamp["t0"], stamp["t1"]) == mp4(*joined)


async def test_kimi_and_gemini_on_openrouter_get_the_clip_as_a_video_url_and_forget_old_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = ChatHorizonAgent(
        ChatHorizonConfig(model="m", model_client=SimpleNamespace(), video_clips=True)
    )
    agent.config.image_turns = 1
    state = OpenAIChatRunState(messages=[{"role": "user", "content": "go"}])
    for call_id in ("old", "new"):
        call = ToolCall(id=call_id, name="move", arguments={})
        state.messages.extend(agent._format_result(call, clip_result(), state))  # noqa: SLF001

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
    agent = GeminiAgent(GeminiConfig(model="m", model_client=SimpleNamespace(), video_clips=True))

    call = ToolCall(id="c", name="move", arguments={})
    content = agent._format_result(call, clip_result(fps=fps), None)  # type: ignore[arg-type]  # noqa: SLF001

    video = content.parts[-1]
    assert (video.inline_data.mime_type, video.inline_data.data) == ("video/mp4", mp4(0, 1))
    assert video.video_metadata.fps == sent
