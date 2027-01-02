"""The agent side of Code Control: the overview and a language-model agent to match.

The agent's shell and file tools come from the workspace's ``shell`` capability. The prompt here
is the overview, with the same sections as Direct Control's, the robot spec and the manual of
every call that is switched on, the same text as ``MANUAL.md`` in the workspace.
It names no budget, no turn count and no time limit, because the interface hides them from the
agent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hud.agents import create_agent

from rua.code.control import manual_text
from rua.code.settings import read_code_settings
from rua.direct import rotation
from rua.direct.agent import check_video, sections
from rua.direct.fused import build_with_overview
from rua.direct.tools import REAL_TIME, frames_text, part_lines, path_text, tries_text

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud.agents import GatewayAgent

    from rua.direct import RobotSpec, Settings


def overview(settings: Settings, spec: RobotSpec, *, real_time: bool = False) -> str:
    """The overview: the tools, Direct Control's sections on commanding, replies and how to move,
    the robot spec and the manual. ``real_time`` adds that time runs on between calls."""
    motion = path_text(spec) if settings["path_density"] == "keyframes" else ""
    paragraphs = [
        "You control a robot by writing and running Python in your shell. `rua cell file.py` or "
        "`rua cell -c CODE` runs a cell in a kernel that lives for this episode, so names, "
        "imports and files carry from one cell to the next. In the kernel, `robot` is the robot, "
        "`np` is numpy and `show(image)` saves an image to look at. A script gets the same "
        "names with `import rua; robot = rua.connect()` and `rua.show`. The manual of "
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
            "a JSON body with the robot's state and the path of each image it showed. "
            "`show(image)` saves the image as a PNG and prints its path; open that file with "
            "your file viewer to see it, and look at the cameras before you decide where to "
            "move. `robot.move` returns a status "
            "and each part's measured state, and raises `robot.Refused` or `robot.Vetoed` "
            "instead of returning those two statuses.",
            cameras=False,
        ),
        "This robot\nIts parts, with each dimension's range and unit:\n"
        + "\n".join(part_lines(spec, settings["rotation"]))
        + "\n"
        + frames_text(spec, settings),
    ]
    if real_time:
        paragraphs.append(REAL_TIME)
    if settings["hybrid"]:
        paragraphs.append(
            "The tool `move` is also yours. It takes the keyframes `robot.move` takes and moves "
            "the robot the same way, and its reply has the robot's state and what the cameras "
            "see. Use it for a motion that needs no code, and code for the rest. Each one "
            "starts where the other stopped. A `move` that is refused or vetoed comes back as a "
            "reply with its reason, and the robot does not move."
        )
    if settings["notes"]:
        paragraphs.append(
            "When the task is finished, call `done` with a short reason. Moves are refused after "
            "that."
        )
    if settings["max_tries"] > 1:
        paragraphs.append(
            tries_text(settings["max_tries"]) + " The kernel, its variables and its files stay."
        )
    paragraphs.append(manual_text(settings).strip())
    return "\n\n".join(paragraphs)


def create_code_agent(
    model: str,
    *,
    spec: RobotSpec,
    settings: Mapping[str, Any] | None = None,
    max_turns: int,
    real_time: bool = False,
    **kwargs: Any,
) -> GatewayAgent:
    """A HUD gateway agent with the Code Control overview and a turn cap.

    The ``overview_placement`` setting says where the overview goes. ``user``, the default, sends
    no system prompt: the first user message is the overview, ``OVERVIEW_SEPARATOR`` and the task
    prompt (see ``rua.direct.fused``). ``system`` sends the overview as the system prompt.
    The endpoint's ``reset`` already puts the overview in front of the task prompt it returns
    (``CodeControl.task_prompt``), and the agent does not add it again.

    ``real_time`` says the sim keeps time running (the robot's contract has ``real_time``), so the
    overview carries the same sentence as the endpoint's ``reset`` prompt.

    ``max_turns`` caps the model's turns. The prompt never mentions it. How many images stay in
    the model's context is the agent's own setting, as for any harness.

    With ``video_native`` on, each hybrid ``move`` reply carries a clip, and a model that takes no
    video raises ``ValueError``.

    ``kwargs`` go to ``hud.agents.create_agent``. The agent needs ``HUD_API_KEY``.
    """
    settings = read_code_settings(settings)
    rotation.check(spec, settings["rotation"])
    options: dict[str, Any] = {"max_steps": max_turns}
    if settings["video_native"]:
        check_video(model)
        options["video_clips"] = True
    return build_with_overview(
        settings,
        overview(settings, spec, real_time=real_time),
        lambda placed: create_agent(model, **{**placed, **options, **kwargs}),
    )
