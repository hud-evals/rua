"""The agent side of Code Control: the system prompt and a language-model agent to match.

The tool descriptions carry the interface and ``MANUAL.md`` in the workspace documents every
call. The prompt here is the overview and the robot spec. It names no budget, no turn count and
no time limit, because the interface hides them from the agent.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from hud.agents import create_agent
from hud.types import AgentType

from rua.agents.direct import _agent_type, _unsupported
from rua.environment.control.tools import MEANING, frames_text, motion_text, part_lines

if TYPE_CHECKING:
    from hud.agents import GatewayAgent

    from rua.environment.code.settings import CodeSettings
    from rua.environment.control import RobotSpec


SKILL = Path(__file__).parents[1] / "environment" / "code" / "skill" / "SKILL.md"


def skill_text() -> str:
    """The ``code-control`` skill without its front matter: how to operate the interface."""
    text = SKILL.read_text()
    return text.split("\n---\n", 1)[1].strip() if text.startswith("---\n") else text.strip()


def overview(settings: CodeSettings, spec: RobotSpec) -> str:
    """The system prompt: the tools, the robot spec, what a reply shows."""
    spaces = list(dict.fromkeys(part.space for part in spec.parts))
    paragraphs = [
        "You control a robot by writing Python. The tool `python` runs a cell in a kernel that "
        "lives for this episode, so names, imports and files carry from one cell to the next. "
        "In the kernel, `robot` is the robot, `np` is numpy and `show(image)` puts an image in "
        "the reply. The file `MANUAL.md` in the working directory documents every call.",
        "`robot.move(keyframes)` moves the robot and returns when the motion has ended. A call "
        "carries a list of keyframes. Each keyframe has a time `t`, in seconds from the start of "
        f"the call, and names the parts it moves. {motion_text(spec)} A call that is refused or "
        "vetoed raises, the robot does not move, and the reason says why. Read the reason and "
        "move again. `robot.observe()` returns the state and the cameras and moves nothing.",
        "Spaces: " + "; ".join(f"{space} is {MEANING[space]}" for space in spaces) + ".",
        "This robot's parts, with each dimension's range and unit:\n" + "\n".join(part_lines(spec)),
        frames_text(spec),
        "A reply has what the cell printed, its error, the value of its last expression, and a "
        "JSON body with the robot's state. Images appear only when a cell shows them, so look "
        "at the cameras with `show` before you decide where to move. The tool `view_image` shows "
        "a saved image again.",
    ]
    if settings.hybrid:
        paragraphs.append(
            "The tool `move` is also yours. It takes the keyframes `robot.move` takes and moves "
            "the robot the same way, and its reply has the robot's state and what the cameras "
            "see. Use it for a motion that needs no code, and `python` for the rest. Each one "
            "starts where the other stopped. A `move` that is refused or vetoed comes back as a "
            "reply with its reason, and the robot does not move."
        )
    if settings.control.notes:
        paragraphs.append(
            "Give each cell a short note saying what you see and why you chose it. When the "
            "task is finished, call `done` with a short reason. Moves are refused after that."
        )
    if settings.control.hindsight:
        paragraphs.append(
            "After the task, call `hindsight` once to report what was difficult and what did "
            "not work."
        )
    return "\n\n".join(paragraphs)


def create_code_agent(
    model: str,
    *,
    spec: RobotSpec,
    settings: CodeSettings,
    max_turns: int,
    images_kept: int | None = 10,
    skill: bool = False,
    **kwargs: Any,
) -> GatewayAgent:
    """A HUD gateway agent with the Code Control prompt and a turn cap.

    ``max_turns`` caps the model's turns. The prompt never mentions it. ``images_kept`` keeps
    that many of the most recent images and replaces older ones with a text stub, and every
    text block stays. Older images come back through ``view_image``. Pass ``None`` to keep every
    image.

    .. warning::

       **OpenAI agents keep context server-side, so today they do NOT get the image memory
       limit and behave differently; fixing that needs a hud-python change.** The limit
       applies to Claude agents only. For any other agent type this raises ``ValueError``
       unless ``images_kept`` is ``None``, so the difference is never silent.

    ``skill`` appends the ``code-control`` skill (``environment/code/skill/SKILL.md``) to the
    system prompt: how to operate the interface, with nothing about any task. It is off by
    default so a run can be compared with and without it.

    ``kwargs`` go to ``hud.agents.create_agent``. The agent needs ``HUD_API_KEY``.
    """
    if images_kept is not None and images_kept < 1:
        raise ValueError("images_kept must be at least 1, or None to keep every image")
    agent_type = _agent_type(model)
    prompt = overview(settings, spec)
    if skill:
        prompt = f"{prompt}\n\n{skill_text()}"
    options: dict[str, Any] = {"system_prompt": prompt, "max_steps": max_turns}
    if images_kept is not None:
        if agent_type is not AgentType.CLAUDE:
            raise ValueError(_unsupported(model, agent_type).replace("image_turns", "images_kept"))
        options["max_tool_result_images"] = images_kept
        options["thinking"] = {"type": "adaptive"}
    return create_agent(model, **{**options, **kwargs})
