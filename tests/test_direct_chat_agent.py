"""The direct-control agent for ``openai_compatible`` models: every camera, and a bounded history.

A fake chat-completions client plays a fixed script of tool calls against the cube sim, so the
requests the agent builds are the real ones and no model is called.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from hud import Task as HudTask
from hud.agents.openai_compatible.agent import OpenAIChatAgent, OpenAIChatRunState
from hud.agents.types import OpenAIChatConfig
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from hud.types import ImageContent, TextContent, ToolCall, ToolResult
from openai.types.chat import ChatCompletion

from rua.direct import (
    OVERVIEW_SEPARATOR,
    SETTINGS,
    DirectControl,
    create_direct_agent,
    overview,
    read_settings,
    supports_image_turns,
)
from rua.direct.chat_agent import IMAGE_STUB, ChatHorizonAgent, drop_old_images

from .cube_sim import LIFT_TASK, cube_embodiment
from .sims import arm_env, cube_sim, filled

if TYPE_CHECKING:
    from pathlib import Path

CAMERAS = 2
TURNS = 15
CATALOG = {"kimi-test": "openai_compatible", "claude-test": "claude"}


@pytest.fixture(autouse=True)
def gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve(model: str) -> SimpleNamespace:
        return SimpleNamespace(sdk_agent_type=CATALOG[model], model_name=model)

    monkeypatch.setattr("hud.agents.settings.api_key", "test-key")
    monkeypatch.setattr("rua.direct.agent.hud_settings.api_key", "test-key")
    monkeypatch.setattr("hud.agents.resolve_gateway_model", resolve)
    monkeypatch.setattr("rua.direct.agent.resolve_gateway_model", resolve)


class FakeChat:
    """Calls ``move`` ``TURNS`` times, then answers in text. Keeps every request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **request: Any) -> ChatCompletion:
        self.requests.append(copy.deepcopy(request))
        turn = len(self.requests)
        if turn > TURNS:
            return self.completion({"content": "Done."}, "stop")
        tool = next(
            t["function"]
            for t in request["extra_body"]["tools"]
            if t["function"]["name"].endswith("move")
        )
        side = 4.0 if turn % 2 else -4.0
        arguments = filled(
            tool["parameters"],
            {"keyframes": [{"t": 0.5, "arm": {"j1": side}}], "note": f"turn {turn}"},
        )
        call = {
            "id": f"call_{turn}",
            "type": "function",
            "function": {"name": tool["name"], "arguments": json.dumps(arguments)},
        }
        return self.completion({"content": None, "tool_calls": [call]}, "tool_calls")

    @staticmethod
    def completion(message: dict[str, Any], reason: str) -> ChatCompletion:
        return ChatCompletion.model_validate(
            {
                "id": "chatcmpl",
                "object": "chat.completion",
                "created": 0,
                "model": "fake",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": reason,
                        "message": {"role": "assistant", **message},
                    }
                ],
            }
        )


def parts_in(request: dict[str, Any]) -> list[list[dict[str, Any]]]:
    return [
        message["content"]
        for message in request["messages"]
        if isinstance(message.get("content"), list)
    ]


def images_in(request: dict[str, Any]) -> int:
    return sum(part["type"] == "image_url" for parts in parts_in(request) for part in parts)


def stubs_in(request: dict[str, Any]) -> int:
    return sum(part.get("text") == IMAGE_STUB for parts in parts_in(request) for part in parts)


def replies_with_images(request: dict[str, Any]) -> list[int]:
    counts = [sum(part["type"] == "image_url" for part in parts) for parts in parts_in(request)]
    return [count for count in counts if count]


async def play(tmp_path: Path, agent_factory: Any) -> FakeChat:
    fake = FakeChat()
    embodiment = cube_embodiment("joint_abs")
    agent = agent_factory(embodiment, fake)
    control = DirectControl(embodiment, settings=SETTINGS)
    async with arm_env(cube_sim(tmp_path, reference="joint_abs"), control, LIFT_TASK) as env:
        await rollout(HudTask(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
    return fake


def horizon_agent(image_turns: int | None) -> Any:
    def build(embodiment: Any, fake: FakeChat) -> ChatHorizonAgent:
        agent = create_direct_agent(
            "kimi-test",
            spec=embodiment.spec(),
            settings=SETTINGS,
            cameras=CAMERAS,
            max_turns=TURNS + 5,
            image_turns=image_turns,
            model_client=fake,
        )
        assert isinstance(agent, ChatHorizonAgent)
        return agent

    return build


def stock_agent(embodiment: Any, fake: FakeChat) -> OpenAIChatAgent:
    return OpenAIChatAgent(
        OpenAIChatConfig(model="kimi-test", max_steps=TURNS + 5, model_client=fake)
    )


async def test_hud_alone_sends_one_image_per_reply_and_never_drops_one(tmp_path: Path) -> None:
    fake = await play(tmp_path, stock_agent)

    assert replies_with_images(fake.requests[TURNS]) == [1] * TURNS


async def test_every_camera_reaches_the_model_on_every_reply(tmp_path: Path) -> None:
    fake = await play(tmp_path, horizon_agent(None))

    assert replies_with_images(fake.requests[TURNS]) == [CAMERAS] * TURNS
    assert images_in(fake.requests[TURNS]) == TURNS * CAMERAS


async def test_a_request_holds_the_images_of_the_ten_latest_replies_and_stubs_the_rest(
    tmp_path: Path,
) -> None:
    fake = await play(tmp_path, horizon_agent(10))

    assert len(fake.requests) == TURNS + 1
    assert [images_in(r) for r in fake.requests[1:11]] == [CAMERAS * n for n in range(1, 11)]
    assert max(images_in(r) for r in fake.requests) == 10 * CAMERAS
    last = fake.requests[TURNS]
    assert replies_with_images(last) == [CAMERAS] * 10
    assert stubs_in(last) == (TURNS - 10) * CAMERAS
    assert (
        sum("completed" in str(m["content"]) for m in last["messages"] if m["role"] == "tool")
        == TURNS
    )


async def test_the_request_stays_bounded_however_long_the_episode_runs(tmp_path: Path) -> None:
    short = await play(tmp_path, horizon_agent(3))

    sizes = [len(json.dumps(r["messages"])) for r in short.requests]
    assert max(images_in(r) for r in short.requests) == 3 * CAMERAS
    assert sizes[-1] < sizes[8] * 1.5


def test_a_tool_result_with_three_cameras_sends_three_images_and_records_each_as_seen() -> None:
    agent = create_direct_agent(
        "kimi-test",
        spec=cube_embodiment("joint_abs").spec(),
        settings=SETTINGS,
        cameras=3,
        max_turns=5,
    )
    result = ToolResult(
        content=[
            TextContent(type="text", text='{"status": "completed"}'),
            *(
                ImageContent(
                    type="image",
                    data=f"D{i}",
                    mimeType="image/png",
                    meta={"hud/video": {"camera": f"observation/c{i}", "t": 500_000}},
                )
                for i in range(3)
            ),
        ]
    )
    state = OpenAIChatRunState()

    tool, user = agent._format_result(  # noqa: SLF001
        ToolCall(id="c1", name="move", arguments={}), result, state
    )

    urls = [p["image_url"]["url"] for p in user["content"] if p["type"] == "image_url"]
    assert urls == [f"data:image/png;base64,D{i}" for i in range(3)]
    assert tool["tool_call_id"] == "c1"
    assert state.observed == [
        {
            "tool_call_id": "c1",
            "index": i + 1,
            "kind": "image",
            "camera": f"observation/c{i}",
            "t": 500_000,
        }
        for i in range(3)
    ]


def test_the_horizon_leaves_the_prompt_and_the_initial_images_alone() -> None:
    messages: list[Any] = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
        {"role": "assistant", "content": None},
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "t"},
                {"type": "image_url", "image_url": {"url": "y"}},
            ],
        },
    ]

    drop_old_images(messages, 1)

    assert messages[0]["content"][0]["type"] == "image_url"
    assert messages[3]["content"][1]["type"] == "image_url"


def test_an_openai_compatible_model_takes_an_image_horizon() -> None:
    assert supports_image_turns("kimi-test")
    agent = create_direct_agent(
        "kimi-test",
        spec=cube_embodiment("joint_abs").spec(),
        settings=SETTINGS,
        cameras=3,
        max_turns=7,
        image_turns=4,
    )

    assert agent.config.image_turns == 4
    assert agent.config.max_steps == 7
    assert agent.config.gateway
    assert agent.config.model == "kimi-test"


def test_an_openai_compatible_model_is_refused_a_zero_horizon() -> None:
    with pytest.raises(ValueError, match="image_turns must be at least 1"):
        create_direct_agent(
            "kimi-test",
            spec=cube_embodiment("joint_abs").spec(),
            settings=SETTINGS,
            cameras=3,
            max_turns=7,
            image_turns=0,
        )


async def test_the_chat_model_gets_no_system_message_and_one_fused_first_user_message(
    tmp_path: Path,
) -> None:
    fake = await play(tmp_path, horizon_agent(10))

    expected = (
        overview(SETTINGS, cube_embodiment("joint_abs").spec(), max_turns=TURNS + 5)
        + OVERVIEW_SEPARATOR
        + LIFT_TASK.instruction
    )
    for request in fake.requests:
        assert [m["role"] for m in request["messages"]].count("system") == 0
        first = request["messages"][0]
        assert first["role"] == "user"
        text = first["content"]
        assert (text if isinstance(text, str) else text[0]["text"]) == expected


async def test_the_system_placement_sends_the_overview_as_the_system_message(
    tmp_path: Path,
) -> None:
    settings = read_settings({"overview_placement": "system"}, {})
    fake = FakeChat()
    embodiment = cube_embodiment("joint_abs")
    agent = create_direct_agent(
        "kimi-test",
        spec=embodiment.spec(),
        settings=settings,
        cameras=CAMERAS,
        max_turns=TURNS + 5,
        model_client=fake,
    )
    control = DirectControl(embodiment, settings=settings)
    async with arm_env(cube_sim(tmp_path, reference="joint_abs"), control, LIFT_TASK) as env:
        await rollout(HudTask(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    expected = overview(settings, embodiment.spec(), max_turns=TURNS + 5)
    for request in fake.requests:
        system, first = request["messages"][:2]
        assert (system["role"], system["content"]) == ("system", expected)
        text = first["content"]
        assert first["role"] == "user"
        assert (text if isinstance(text, str) else text[0]["text"]) == LIFT_TASK.instruction
