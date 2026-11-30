"""The Code Control skill: opt-in, appended to the prompt, and about the interface only."""

from __future__ import annotations

import re

import pytest

from rua.agents.code import SKILL, create_code_agent, overview, skill_text
from rua.embodiments.yam import YamEmbodiment
from rua.environment.code import CodeSettings

from .test_direct_agent import gateway  # noqa: F401

pytestmark = pytest.mark.yam

SPEC = YamEmbodiment().spec()
TASK_WORDS = re.compile(
    r"\b(cube|bowl|plate|drawer|cabinet|stove|knob|mug|banana|block|bottle|conveyor|pick up)\b",
    re.IGNORECASE,
)


def build(**kwargs: object):
    return create_code_agent(
        "claude-test", spec=SPEC, settings=CodeSettings(), max_turns=5, **kwargs
    )


def test_the_skill_is_off_unless_asked_for() -> None:
    assert build().config.system_prompt == overview(CodeSettings(), SPEC)


def test_the_skill_follows_the_overview_without_its_front_matter() -> None:
    prompt = build(skill=True).config.system_prompt

    assert prompt == f"{overview(CodeSettings(), SPEC)}\n\n{skill_text()}"
    assert skill_text().startswith("# Operating a robot with Python cells")
    assert "name: code-control" not in prompt


def test_the_skill_names_no_task_and_only_calls_that_exist() -> None:
    body = skill_text()

    assert TASK_WORDS.search(body) is None
    assert SKILL.read_text().startswith("---\nname: code-control")
    for call in ("robot.observe()", "robot.spec", "robot.move", "robot.MoveError", "show"):
        assert call in body
