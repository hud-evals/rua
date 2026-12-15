"""The agent side of Code Control: the overview and a language-model agent to match.

The tool descriptions carry the interface, and the shell and file tools come from the agent's
harness. The prompt here is the overview, with the same sections as Direct Control's, the robot
spec and the manual of every call that is switched on, the same text as ``MANUAL.md`` in the
workspace.
It names no budget, no turn count and no time limit, because the interface hides them from the
agent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hud.agents import create_agent
from hud.types import AgentType

from rua.code.control import manual_text
from rua.code.settings import read_code_settings
from rua.direct import rotation
from rua.direct.agent import (
    CLAUDE_MAX_IMAGES,
    _agent_type,
    _check_video,
    _unsupported,
    sections,
)
from rua.direct.fused import build_with_overview
from rua.direct.tools import frames_text, part_lines, path_text, tries_text

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud.agents import GatewayAgent

    from rua.direct import RobotSpec, Settings


def overview(settings: Settings, spec: RobotSpec) -> str:
    """The overview: the tools, Direct Control's sections on commanding, replies and how to move,
    the robot spec and the manual."""
    motion = path_text(spec) if settings["path_density"] == "keyframes" else ""
    paragraphs = [
        "You control a robot by writing Python. The tool `python` runs a cell in a kernel that "
        "lives for this episode, so names, imports and files carry from one cell to the next. "
        "In the kernel, `robot` is the robot, `np` is numpy and `show(image)` puts an image in "
        "the reply. Your shell and file tools work in the same working directory, where "
        "`rua cell -c CODE` or `rua cell file.py` runs a cell in the same kernel. The manual of "
        "every call follows at the end of this message, and the same text is in the file "
        "`MANUAL.md` in the working directory.",
        " ".join(
            [
                "`robot.move(keyframes)` moves the robot and returns when the motion has ended. "
                "`robot.observe()` returns the state and the cameras and moves nothing.",
                *([motion] if motion else []),
            ]
        ),
        *sections(
            settings,
            spec,
            "A cell's reply has what it printed, its error, the value of its last expression, "
            "and a JSON body with the robot's state. Images appear only when a cell shows them, "
            "so look at the cameras with `show` before you decide where to move. "
            "`show(Image.open(path))` shows a saved image again. `robot.move` returns a status "
            "and each part's measured state, and raises `robot.Refused` or `robot.Vetoed` "
            "instead of returning those two statuses.",
            cameras=False,
        ),
        "This robot\nIts parts, with each dimension's range and unit:\n"
        + "\n".join(part_lines(spec, settings["rotation"]))
        + "\n"
        + frames_text(spec, settings),
    ]
    if settings["hybrid"]:
        paragraphs.append(
            "The tool `move` is also yours. It takes the keyframes `robot.move` takes and moves "
            "the robot the same way, and its reply has the robot's state and what the cameras "
            "see. Use it for a motion that needs no code, and `python` for the rest. Each one "
            "starts where the other stopped. A `move` that is refused or vetoed comes back as a "
            "reply with its reason, and the robot does not move."
        )
    if settings["notes"]:
        paragraphs.append(
            "Give each cell a short note saying what you see and why you chose it. When the "
            "task is finished, call `done` with a short reason. Moves are refused after that."
        )
    if settings["tries"] > 1:
        paragraphs.append(
            tries_text(settings["tries"]) + " The kernel, its variables and its files stay."
        )
    paragraphs.append(manual_text(settings).strip())
    return "\n\n".join(paragraphs)


def create_code_agent(
    model: str,
    *,
    spec: RobotSpec,
    settings: Mapping[str, Any] | None = None,
    max_turns: int,
    images_kept: int | None = 10,
    **kwargs: Any,
) -> GatewayAgent:
    """A HUD gateway agent with the Code Control overview and a turn cap.

    The ``overview_placement`` setting says where the overview goes. ``user``, the default, sends
    no system prompt: the first user message is the overview, ``OVERVIEW_SEPARATOR`` and the task
    prompt (see ``rua.direct.fused``). ``system`` sends the overview as the system prompt.
    The endpoint's ``reset`` already puts the overview in front of the task prompt it returns
    (``CodeControl.task_prompt``), and the agent does not add it again.

    ``max_turns`` caps the model's turns. The prompt never mentions it. ``images_kept`` keeps
    that many of the most recent images and replaces older ones with a text stub, and every
    text block stays. ``show(Image.open(path))`` brings an older image back. The limit never exceeds
    ``CLAUDE_MAX_IMAGES``. Pass ``None`` to keep every image.

    .. warning::

       **OpenAI agents keep context server-side, so today they do NOT get the image memory
       limit and behave differently; fixing that needs a hud-python change.** The limit
       applies to Claude agents only. For any other agent type this raises ``ValueError``
       unless ``images_kept`` is ``None``, so the difference is never silent.

    With ``video_native`` on, the agent gets a clip of what each ``python`` cell and ``move``
    call played after its reply, and a model that takes no video raises ``ValueError`` here.

    ``kwargs`` go to ``hud.agents.create_agent``. The agent needs ``HUD_API_KEY``.
    """
    if images_kept is not None and images_kept < 1:
        raise ValueError("images_kept must be at least 1, or None to keep every image")
    agent_type = _agent_type(model)
    settings = read_code_settings(settings)
    rotation.check(spec, settings["rotation"])
    options: dict[str, Any] = {
        "max_steps": max_turns,
    }
    if settings["video_native"]:
        _check_video(model)
        options["video_clips"] = True
    if images_kept is not None:
        if agent_type is not AgentType.CLAUDE:
            raise ValueError(_unsupported(model, agent_type).replace("image_turns", "images_kept"))
        options["max_tool_result_images"] = min(images_kept, CLAUDE_MAX_IMAGES)
        options["thinking"] = {"type": "adaptive"}
    return build_with_overview(
        settings,
        overview(settings, spec),
        lambda placed: create_agent(model, **{**placed, **options, **kwargs}),
    )
