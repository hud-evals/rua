"""The agent side of direct control: the system prompt and a language-model agent to match.

The tool description carries the keyframe rules and an example. The prompt here is the overview
and the robot spec. It names no budget, no turn count and no time limit, because the interface
hides them from the agent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hud.agents import create_agent
from hud.types import AgentType
from hud.utils.gateway import resolve_gateway_model

from rua.direct import rotation
from rua.direct.settings import MAX_OBSERVED, read_settings
from rua.direct.tools import MEANING, frames_text, motion_text, part_lines

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud.agents import GatewayAgent

    from rua.direct import RobotSpec, Settings

CLAUDE_MAX_IMAGES = 100

OPENAI_LIMITATION = (
    "OpenAI agents keep context server-side, so today they do NOT get the image memory limit "
    "and behave differently; fixing that needs a hud-python change."
)


def overview(settings: Settings, spec: RobotSpec) -> str:
    """The system prompt: the one tool, the parts and spaces, the robot spec, what a reply shows."""
    spaces = list(dict.fromkeys(part.space for part in spec.parts))
    paragraphs = [
        "You control a robot through one tool, `move`. Each call moves the robot, then shows you "
        "the result. A call names body parts and gives numbers for each. The numbers of a part "
        "are always in the one space its line below states, so a call never names a space.",
        _path(settings, spec),
        "Spaces: " + "; ".join(f"{space} is {MEANING[space]}" for space in spaces) + ".",
        "This robot's parts, with each dimension's range and unit:\n"
        + "\n".join(part_lines(spec, settings["rotation"])),
        frames_text(spec, settings),
        _reply(settings),
        "A call that is refused or vetoed does not move the robot, and its reply says why. Read "
        "the reason and plan again.",
    ]
    if settings["notes"]:
        paragraphs.append(
            "Give each call a short note saying what you see and why you chose it. When the "
            "task is finished, call `done` with a short reason. Moves are refused after that."
        )
    if settings["hindsight"]:
        paragraphs.append(
            "After the task, call `hindsight` once to report what was difficult and what did "
            "not work."
        )
    return "\n\n".join(paragraphs)


def create_direct_agent(
    model: str,
    *,
    spec: RobotSpec,
    cameras: int,
    max_turns: int,
    image_turns: int | None = 10,
    settings: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> GatewayAgent:
    """A HUD gateway agent with the direct-control prompt, a turn cap and an image horizon.

    ``max_turns`` caps the model's turns. The prompt never mentions it. ``image_turns`` keeps
    the images of that many recent turns and replaces older ones with a text stub. Every text
    block stays. The limit counts images, as many as ``image_turns`` replies carry at most:
    ``cameras`` times the ``frame_history`` frames plus, with ``observe`` on, a snapshot of every
    camera for each of up to five observed keyframes. Replies with fewer snapshots leave room
    for the images of older turns. The limit never exceeds ``CLAUDE_MAX_IMAGES``, the most
    images Anthropic accepts in one request, so a longer horizon keeps the newest images only.
    Pass ``None`` to keep every image.

    ``settings`` are the interface settings, resolved by ``read_settings``: pass the ones the env's
    ``DirectControl`` gets, so the prompt matches the tool.

    .. warning::

       **OpenAI agents keep context server-side, so today they do NOT get the image memory
       limit and behave differently; fixing that needs a hud-python change.** The image horizon
       applies to Claude agents only. For any other agent type this raises ``ValueError`` unless
       ``image_turns`` is ``None``, so the difference is never silent.

    ``kwargs`` go to ``hud.agents.create_agent``. The agent needs ``HUD_API_KEY``.
    """
    if image_turns is not None and image_turns < 1:
        raise ValueError("image_turns must be at least 1, or None to keep every image")
    agent_type = _agent_type(model)
    settings = read_settings(settings)
    rotation.check(spec, settings["rotation"])
    options: dict[str, Any] = {"system_prompt": overview(settings, spec), "max_steps": max_turns}
    if image_turns is not None:
        if agent_type is not AgentType.CLAUDE:
            raise ValueError(_unsupported(model, agent_type))
        per_reply = cameras * (
            len(settings["frame_history"]) + (MAX_OBSERVED if settings["observe"] else 0)
        )
        options["max_tool_result_images"] = min(image_turns * per_reply, CLAUDE_MAX_IMAGES)
        options["thinking"] = {"type": "adaptive"}
    return create_agent(model, **{**options, **kwargs})


def supports_image_turns(model: str) -> bool:
    """Whether ``create_direct_agent`` takes an ``image_turns`` limit for ``model``."""
    return _agent_type(model) is AgentType.CLAUDE


def _agent_type(model: str) -> AgentType:
    if model in {member.value for member in AgentType}:
        return AgentType(model)
    return AgentType(resolve_gateway_model(model).sdk_agent_type)


def _unsupported(model: str, agent_type: AgentType) -> str:
    detail = (
        OPENAI_LIMITATION
        if agent_type is AgentType.OPENAI
        else f"hud has no image memory limit for {agent_type.value} agents."
    )
    return (
        f"image_turns applies to Claude agents only, and {model!r} is not one (agent type "
        f"{agent_type.value}). {detail} Pass image_turns=None to build it without an image limit."
    )


def _path(settings: Settings, spec: RobotSpec) -> str:
    if settings["path_density"] == "per_tick":
        return (
            "A call carries a list of rows. Each row is one control step, played in order. "
            f"{motion_text(spec, 'row')} The robot may end a call short of its target."
        )
    return (
        "A call carries a list of keyframes. Each keyframe has a time `t`, in seconds from the "
        "start of the call, and names the parts it moves. Everything named in one keyframe "
        f"arrives together at `t`. {motion_text(spec)} Repeat a value at a later `t` to pause. "
        "You set the speed through `t`. A call that asks for more speed or acceleration than "
        "the robot can give is vetoed, and the reply names the least time that works. The "
        "robot may end a call short of its target."
    )


def _reply(settings: Settings) -> str:
    cameras = (
        "every camera now"
        if len(settings["frame_history"]) == 1
        else "every camera at several recent moments, oldest first and ending with now"
    )
    return (
        "Every reply is JSON with each part's measured state and, for the parts the call named, "
        f"the gap to the target. It is followed by {cameras}. Look at the frames and the "
        "measured state, then choose the next call from where the robot is."
        + (
            " A keyframe with observe set to true adds a snapshot of every camera at its t, "
            "captioned with that t."
            if settings["observe"]
            else ""
        )
    )
