"""``video_native``: the clip of each move goes to the model, and only a model that takes video."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from hud.agents import GeminiAgent

from rua.code import create_code_agent
from rua.direct import SETTINGS, create_direct_agent, read_settings
from rua.direct.chat_agent import ChatHorizonAgent
from rua.direct.tools import describe

from .cube_sim import cube_embodiment

SPEC = cube_embodiment("joint_abs").spec()
ON = {"video_native": True}
CATALOG = {
    "kimi-test": ("openai_compatible", ["text", "image", "video"]),
    "gemini-test": ("gemini", ["text", "image", "video", "audio"]),
    "astra-test": ("openai", ["text", "image", "video"]),
    "text-test": ("openai_compatible", ["text", "image"]),
    "claude-test": ("claude", ["text", "image"]),
}


@pytest.fixture(autouse=True)
def gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve(model: str) -> SimpleNamespace:
        return SimpleNamespace(
            id=model, sdk_agent_type=CATALOG[model][0], model_name=model, name=model
        )

    class Platform:
        @classmethod
        def from_settings(cls) -> Platform:
            return cls()

        def get(self, path: str) -> dict[str, Any]:
            return {"metadata": {"input_types": CATALOG[path.removeprefix("/models/")][1]}}

    monkeypatch.setattr("hud.agents.settings.api_key", "test-key")
    monkeypatch.setattr("rua.direct.agent.hud_settings.api_key", "test-key")
    monkeypatch.setattr("hud.agents.resolve_gateway_model", resolve)
    monkeypatch.setattr("rua.direct.agent.resolve_gateway_model", resolve)
    monkeypatch.setattr("rua.direct.agent.PlatformClient", Platform)


def build(model: str, settings: dict[str, Any] | None = None) -> Any:
    return create_direct_agent(
        model, spec=SPEC, cameras=2, max_turns=5, image_turns=None, settings=settings
    )


def test_video_native_is_off_unless_asked_for() -> None:
    clip = "A video clip of the move follows its reply."
    assert SETTINGS["video_native"] is False
    assert read_settings(environ={"RUA_DC_VIDEO_NATIVE": "1"})["video_native"] is True
    assert build("kimi-test").config.video_clips is False
    assert clip not in describe(SPEC, SETTINGS, cameras="")
    assert clip in describe(SPEC, read_settings(ON), cameras="")


@pytest.mark.parametrize(
    ("model", "agent_class"),
    [("kimi-test", ChatHorizonAgent), ("gemini-test", GeminiAgent)],
)
def test_a_model_that_takes_video_gets_the_clips(model: str, agent_class: type) -> None:
    agent = build(model, ON)

    assert isinstance(agent, agent_class)
    assert agent.config.video_clips is True


@pytest.mark.parametrize(
    "model", ["text-test", "claude-test", "claude", "openai_compatible", "astra-test"]
)
def test_a_model_without_video_input_is_refused_before_the_first_move(model: str) -> None:
    with pytest.raises(ValueError, match="video"):
        build(model, ON)


@pytest.mark.parametrize("model", ["kimi-test", "gemini-test"])
def test_code_control_sends_clips_to_a_model_that_takes_video(model: str) -> None:
    agent = create_code_agent(model, spec=SPEC, settings=ON, max_turns=5, images_kept=None)

    assert agent.config.video_clips is True


@pytest.mark.parametrize("model", ["text-test", "astra-test"])
def test_code_control_refuses_video_native_for_a_model_without_video_input(model: str) -> None:
    with pytest.raises(ValueError, match="video"):
        create_code_agent(model, spec=SPEC, settings=ON, max_turns=5, images_kept=None)
