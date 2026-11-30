"""The direct-control skill: opt-in, appended to the prompt, and about the interface only."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from rua.agents import create_direct_agent, overview
from rua.agents.skills import HERE, skill_text
from rua.embodiments.yam import YamEmbodiment
from rua.environment.control import Settings

pytestmark = pytest.mark.yam

SPEC = YamEmbodiment().spec()
TASK_WORDS = re.compile(
    r"\b(cube|bowl|plate|drawer|cabinet|stove|knob|mug|banana|block|bottle|conveyor|pick up)\b",
    re.IGNORECASE,
)


@pytest.fixture(autouse=True)
def gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    def resolve(model: str) -> SimpleNamespace:
        return SimpleNamespace(sdk_agent_type="claude", model_name=model)

    monkeypatch.setattr("hud.agents.settings.api_key", "test-key")
    monkeypatch.setattr("hud.agents.resolve_gateway_model", resolve)
    monkeypatch.setattr("rua.agents.direct.resolve_gateway_model", resolve)


def build(**kwargs: object):
    return create_direct_agent(
        "claude-test", spec=SPEC, settings=Settings(), cameras=2, max_turns=5, **kwargs
    )


def test_the_skill_is_off_unless_asked_for() -> None:
    assert build().config.system_prompt == overview(Settings(), SPEC)


def test_the_skill_follows_the_overview_without_its_front_matter() -> None:
    prompt = build(skill=True).config.system_prompt
    body = skill_text("direct-control")

    assert prompt == f"{overview(Settings(), SPEC)}\n\n{body}"
    assert body.startswith("# Operating a robot with `move`")
    assert "name: direct-control" not in prompt


def test_the_skill_names_no_task_object_or_number_from_a_benchmark() -> None:
    body = skill_text("direct-control")

    assert TASK_WORDS.search(body) is None
    assert (
        (HERE / "direct-control" / "SKILL.md").read_text().startswith("---\nname: direct-control")
    )
