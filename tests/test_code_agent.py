"""The Code Control agent: its prompt, its image limit, and what a Claude model is sent.

A fake Anthropic client plays a fixed script of ``rua cell`` commands in ``bash`` against the
cube sim, so the requests the agent builds are the real ones and no model is called.
"""

from __future__ import annotations

import copy
import re
from typing import TYPE_CHECKING, Any

import pytest
from anthropic import Omit
from anthropic.types.beta import BetaTextBlock, BetaToolUseBlock

from rua.code import CodeControl, read_code_settings
from rua.code.agent import create_code_agent, overview
from rua.code.control import manual_text
from rua.direct import DirectControl, fuse_prompt
from rua.direct.agent import OPENAI_LIMITATION
from rua.direct.agent import overview as direct_overview
from rua.direct.rotation import GIMBAL_LOCK

from .code_rig import CodeWorld, code_env
from .cube_sim import LIFT_TASK, cube_embodiment
from .test_direct_agent import FakeAnthropic, Stream, gateway  # noqa: F401

if TYPE_CHECKING:
    from pathlib import Path

SPEC = cube_embodiment().spec()
CELLS = [
    "front = robot.observe().cameras['front']\nshow(front, 'start')",
    "robot.move([{'t': 3.0, 'arm': {'x': 0.35, 'y': 0.0, 'z': 0.15, 'roll': 180, 'pitch': 0, "
    "'yaw': 0}, 'gripper': 0.0}])",
    "robot.move([{'t': 2.0, 'arm': {'z': 0.02}}])\nrobot.move([{'t': 1.0, 'gripper': 1.0}])\n"
    "robot.move([{'t': 2.0, 'arm': {'z': 0.12}}])",
]


class CellAnthropic(FakeAnthropic):
    """Runs ``CELLS`` with ``rua cell`` in ``bash``, then answers in text. Keeps every request."""

    def stream(self, **request: Any) -> Stream:
        self.requests.append(copy.deepcopy(request))
        turn = len(self.requests)
        if turn > len(CELLS):
            return Stream(self.message([BetaTextBlock(type="text", text="Done.")], "end_turn"))
        tool = next(t for t in request["tools"] if t["name"].endswith("bash"))
        call = BetaToolUseBlock(
            type="tool_use",
            id=f"call_{turn}",
            name=tool["name"],
            input={"command": f"rua cell <<'PY'\n{CELLS[turn - 1]}\nPY"},
        )
        return Stream(self.message([call], "tool_use"))


def test_a_claude_agent_keeps_the_last_ten_images() -> None:
    agent = create_code_agent("claude-test", spec=SPEC, settings={}, max_turns=30)

    assert agent.config.max_tool_result_images == 10
    assert agent.config.max_steps == 30
    assert agent.overview == overview(read_code_settings({}, {}), SPEC)
    assert agent.config.thinking == {"type": "adaptive"}


def test_the_prompt_carries_the_manual_of_the_calls_that_are_on() -> None:
    settings = read_code_settings({}, {})
    prompt = create_code_agent("claude-test", spec=SPEC, settings={}, max_turns=5).overview

    assert prompt is not None
    assert manual_text(settings).strip() in prompt
    assert "robot.preview" in prompt
    assert "robot.step" not in prompt
    assert prompt.endswith(manual_text(settings).strip())


def test_a_call_that_is_switched_on_has_its_manual_in_the_prompt() -> None:
    prompt = create_code_agent(
        "claude-test", spec=SPEC, settings={"step": True}, max_turns=5
    ).overview

    assert prompt is not None
    assert "robot.step(targets)" in prompt


def test_the_image_limit_never_passes_the_claude_request_limit() -> None:
    agent = create_code_agent("claude-test", spec=SPEC, settings={}, max_turns=5, images_kept=150)

    assert agent.config.max_tool_result_images == 100


def test_no_image_limit_leaves_it_unset() -> None:
    agent = create_code_agent("claude-test", spec=SPEC, settings={}, max_turns=5, images_kept=None)

    assert agent.config.max_tool_result_images is None


def test_an_openai_agent_is_refused_an_image_limit_and_told_why() -> None:
    with pytest.raises(ValueError, match="server-side") as refused:
        create_code_agent("gpt-test", spec=SPEC, settings={}, max_turns=5)

    assert OPENAI_LIMITATION in str(refused.value)
    assert "images_kept=None" in str(refused.value)
    agent = create_code_agent("gpt-test", spec=SPEC, settings={}, max_turns=5, images_kept=None)
    assert agent.config.max_steps == 5


async def test_a_model_writes_cells_and_lifts_the_cube(tmp_path: Path) -> None:
    fake = CellAnthropic()
    agent = create_code_agent(
        "claude-test", spec=SPEC, settings={}, max_turns=10, model_client=fake
    )
    world = CodeWorld()
    async with code_env(world, tmp_path, task=LIFT_TASK) as run:
        trace = await run.play(agent)

    assert trace.reward == 1.0
    names = {tool["name"].rsplit("__", 1)[-1] for tool in fake.requests[0]["tools"]}
    assert names == {"done", "bash", "str_replace_based_edit_tool"}
    assert isinstance(fake.requests[0].get("system", Omit()), Omit)
    first = fake.requests[0]["messages"][0]["content"][0]["text"]
    assert first == fuse_prompt(agent.overview, LIFT_TASK.instruction)
    assert manual_text(read_code_settings({}, {})).strip() in first
    served = str(fake.requests[0]["tools"]) + first
    assert "MANUAL.md" in served
    assert not re.search(
        r"budget|\bturns?\b(?! along)|calls in this episode", served.replace(GIMBAL_LOCK, ""), re.I
    )
    assert "image images/001.png: start" in str(fake.requests[1]["messages"])


def test_the_overview_has_the_sections_of_direct_controls() -> None:
    settings = read_code_settings({}, {})
    headings = ["How you command the robot", "Holding and pausing", "Replies", "How to move"]
    headings.append("This robot")

    def sections_of(prompt: str) -> list[str]:
        firsts = [paragraph.split("\n")[0] for paragraph in prompt.split("\n\n")]
        return [first for first in firsts if first in headings]

    assert sections_of(overview(settings, SPEC)) == headings
    assert sections_of(direct_overview(settings, SPEC, max_turns=5)) == headings


def test_the_system_placement_sets_the_overview_as_the_system_prompt() -> None:
    settings = read_code_settings({"overview_placement": "system"}, {})

    agent = create_code_agent("claude-test", spec=SPEC, settings=settings, max_turns=30)

    assert agent.config.system_prompt == overview(settings, SPEC)
    assert not hasattr(agent, "overview")


async def test_the_envs_prompt_carries_the_overview_once_for_an_agent_that_adds_it(
    tmp_path: Path,
) -> None:
    fake = CellAnthropic()
    settings = {"rotation": "euler"}
    agent = create_code_agent(
        "claude-test", spec=SPEC, settings=settings, max_turns=10, model_client=fake
    )
    async with code_env(CodeWorld(), tmp_path, settings=settings) as run:
        await run.play(agent)

    first = fake.requests[0]["messages"][0]["content"][0]["text"]
    assert first.startswith(fuse_prompt(agent.overview, ""))
    assert first.count(agent.overview) == 1


def test_the_task_prompt_has_the_overview_in_front_unless_it_goes_in_the_system_prompt() -> None:
    settings = read_code_settings({}, {})
    code = CodeControl(cube_embodiment(), settings=settings)
    system = CodeControl(cube_embodiment(), settings={"overview_placement": "system"})

    assert code.task_prompt("Lift.") == fuse_prompt(overview(settings, SPEC), "Lift.")
    assert system.task_prompt("Lift.") == "Lift."
    assert DirectControl(cube_embodiment()).task_prompt("Lift.") == "Lift."
