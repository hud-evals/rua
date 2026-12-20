"""The agent side of direct control: the overview and a language-model agent to match.

The tool description carries the keyframe rules and an example. The prompt here is the overview,
how to move, the robot spec and the number of calls the agent has.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from hud.agents import create_agent
from hud.settings import settings as hud_settings
from hud.types import AgentType
from hud.utils.exceptions import HudAuthenticationError
from hud.utils.gateway import resolve_gateway_model
from hud.utils.platform import PlatformClient

from rua.direct import rotation
from rua.direct.chat_agent import ChatHorizonAgent, ChatHorizonConfig
from rua.direct.fused import build_with_overview
from rua.direct.settings import MAX_OBSERVED, read_settings
from rua.direct.spaces import SPACES
from rua.direct.tools import (
    TAKES,
    example_text,
    frames_text,
    motion_text,
    part_lines,
    reply_images,
    space_groups,
    tries_text,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud.agents import GatewayAgent

    from rua.direct import RobotSpec, Settings

CLAUDE_MAX_IMAGES = 100

OPENAI_LIMITATION = (
    "OpenAI agents keep context server-side, so today they do NOT get the image memory limit "
    "and behave differently; fixing that needs a hud-python change."
)

_POSTURE = (
    "Each move starts from the arm's current posture. From some postures a pose can't be "
    "reached in a straight line, even though the arm could hold it in another posture. Such a "
    "move is refused before it plays, and the refusal says how close the hand can get. When "
    "trying to change posture, for example to reach a pose the current posture can't, some "
    "changes need large swings."
)

_VALUES: dict[str, str] = {
    "ee_abs": "a pose",
    "ee_delta": "an offset",
    "joint_abs": "joint values",
    "grip": "a closure",
    "base_vel": "a velocity",
    "base_abs": "a base pose",
}


def overview(settings: Settings, spec: RobotSpec, *, max_turns: int) -> str:
    """The overview, by default the start of the first user message: the tool, how each part is
    commanded, what a reply says, how to move, the robot spec and the number of calls."""
    robot = f" named {spec.name}" if spec.name else ""
    observe = (
        " A keyframe with observe set to true adds a snapshot of every camera at its t, "
        "captioned with that t."
        if settings["observe"]
        else ""
    )
    paragraphs = [
        f"You are controlling a robot{robot} through tool calls. You move it with `move`. Each "
        f"reply tells you where every part is and shows {reply_images(settings)}, taken when the "
        "move ended. Look at the part positions and the images, then choose the next call from "
        "where the robot really is." + observe,
        *sections(
            settings,
            spec,
            "Each reply gives a status, then each part's measured state, then the camera images.",
        ),
    ]
    if settings["notes"]:
        paragraphs.append("Give each call a short note: what you see and why you chose this move.")
    if settings["max_tries"] > 1:
        paragraphs.append(tries_text(settings["max_tries"]))
    paragraphs.append(
        "This robot\nIts parts, with each dimension's range and unit:\n"
        + "\n".join(part_lines(spec, settings["rotation"]))
        + "\n"
        + frames_text(spec, settings)
    )
    ending = f"You have up to {max_turns} calls in this episode."
    if settings["notes"]:
        ending += (
            " When fresh images show every part of the task done, call `done` with a short "
            "reason. It ends the episode, and no move is accepted after it."
        )
    paragraphs.append(ending)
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
) -> GatewayAgent | ChatHorizonAgent:
    """A HUD gateway agent with the direct-control overview, a turn cap and an image horizon.

    The ``overview_placement`` setting says where the overview goes. ``user``, the default, sends
    no system prompt: the first user message is the overview, ``OVERVIEW_SEPARATOR`` and the task
    prompt (see ``rua.direct.fused``). ``system`` sends the overview as the system prompt.

    ``max_turns`` caps the model's turns, and the prompt states it. ``image_turns`` keeps
    the images of that many recent turns and replaces older ones with a text stub. Every text
    block stays. The limit counts images, as many as ``image_turns`` replies carry at most:
    ``cameras`` times the ``frame_history`` frames plus, with ``observe`` on, a snapshot of every
    camera for each of up to five observed keyframes. Replies with fewer snapshots leave room
    for the images of older turns. The limit never exceeds ``CLAUDE_MAX_IMAGES``, the most
    images Anthropic accepts in one request, so a longer horizon keeps the newest images only.
    Pass ``None`` to keep every image.

    ``settings`` are the interface settings, resolved by ``read_settings``: pass the ones the env's
    ``DirectControl`` gets, so the prompt matches the tool. With ``video_native`` on, each move's
    reply carries a clip, and a model that takes no video raises ``ValueError``.

    The horizon applies to Claude and ``openai_compatible`` agents. A Claude agent counts
    images; an ``openai_compatible`` agent counts the replies that carry images, so it keeps
    the images of the ``image_turns`` most recent replies and sends every camera of each. For
    any other agent type this raises ``ValueError`` unless ``image_turns`` is ``None``, so the
    difference is never silent.

    ``kwargs`` go to ``hud.agents.create_agent``. The agent needs ``HUD_API_KEY``.
    """
    if image_turns is not None and image_turns < 1:
        raise ValueError("image_turns must be at least 1, or None to keep every image")
    agent_type = _agent_type(model)
    settings = read_settings(settings)
    rotation.check(spec, settings["rotation"])
    options: dict[str, Any] = {"max_steps": max_turns}
    if settings["video_native"]:
        check_video(model)
        options["video_clips"] = True
    text = overview(settings, spec, max_turns=max_turns)
    if agent_type is AgentType.OPENAI_COMPATIBLE:
        return build_with_overview(
            settings,
            text,
            lambda placed: _chat_agent(
                model, {**placed, **options, "image_turns": image_turns, **kwargs}
            ),
        )
    if image_turns is not None:
        if agent_type is not AgentType.CLAUDE:
            raise ValueError(_unsupported(model, agent_type, "Claude and openai_compatible agents"))
        per_reply = cameras * (
            len(settings["frame_history"]) + (MAX_OBSERVED if settings["observe"] else 0)
        )
        options["max_tool_result_images"] = min(image_turns * per_reply, CLAUDE_MAX_IMAGES)
        options["thinking"] = {"type": "adaptive"}
    return build_with_overview(
        settings, text, lambda placed: create_agent(model, **{**placed, **options, **kwargs})
    )


def supports_image_turns(model: str) -> bool:
    """Whether ``create_direct_agent`` takes an ``image_turns`` limit for ``model``."""
    return _agent_type(model) in {AgentType.CLAUDE, AgentType.OPENAI_COMPATIBLE}


def _chat_agent(model: str, options: dict[str, Any]) -> ChatHorizonAgent:
    if not hud_settings.api_key:
        raise HudAuthenticationError("HUD_API_KEY is required to create a gateway agent")
    if model not in {member.value for member in AgentType}:
        options.setdefault("model", resolve_gateway_model(model).model_name)
    return ChatHorizonAgent(ChatHorizonConfig.model_validate({**options, "gateway": True}))


def check_video(model: str) -> None:
    """Raise ``ValueError`` unless ``model`` is a catalog model that takes video input."""
    if model in {member.value for member in AgentType}:
        raise ValueError(f"video_native needs a catalog model that takes video, not {model!r}")
    row = PlatformClient.from_settings().get(f"/models/{resolve_gateway_model(model).id}")
    if "video" not in (row.get("metadata") or {}).get("input_types", []):
        raise ValueError(f"video_native is on, and {model!r} does not take video input")


def _agent_type(model: str) -> AgentType:
    if model in {member.value for member in AgentType}:
        return AgentType(model)
    return AgentType(resolve_gateway_model(model).sdk_agent_type)


def _unsupported(model: str, agent_type: AgentType, supported: str = "Claude agents") -> str:
    detail = (
        OPENAI_LIMITATION
        if agent_type is AgentType.OPENAI
        else f"hud has no image memory limit for {agent_type.value} agents."
    )
    return (
        f"image_turns applies to {supported} only, and {model!r} is not one (agent type "
        f"{agent_type.value}). {detail} Pass image_turns=None to build it without an image limit."
    )


def sections(settings: Settings, spec: RobotSpec, reply: str, *, cameras: bool = True) -> list[str]:
    """The overview's sections Direct and Code Control share, in order: how each part is
    commanded, a call's path, posture, holding and pausing, replies, which ``reply`` opens, and
    how to move. ``cameras`` says whether a move's reply shows the cameras."""
    step = "keyframe" if settings["path_density"] == "keyframes" else "row"
    commanded = [
        "How you command the robot",
        "The robot is a set of parts. Each part is always commanded the same way, so a call "
        "gives only numbers, never a choice of how to command:",
        *(
            f"- {_names(names)} (marked {space}) take {TAKES[space]}"
            for space, names in space_groups(spec).items()
        ),
    ]
    return [
        "\n".join(commanded),
        _path(settings, spec, step),
        *([_POSTURE] if {"ee_abs", "ee_delta"} & space_groups(spec).keys() else []),
        "Holding and pausing\n" + _holding(settings, spec, cameras=cameras),
        "Replies\n" + _replies(settings, spec, step, reply),
        "How to move\n" + _how_to_move(step),
    ]


def _names(names: list[str]) -> str:
    return " and ".join(names) if len(names) < 3 else ", ".join(names[:-1]) + f" and {names[-1]}"


def _path(settings: Settings, spec: RobotSpec, step: str) -> str:
    spaces = space_groups(spec)
    if settings["path_density"] == "per_tick":
        return (
            "A call is a list of rows. Each row is one control step, played in order. "
            f"{motion_text(spec, step)} The robot may end a call short of its target."
        )
    values = ", ".join(f"{_VALUES[space]} for {_names(names)}" for space, names in spaces.items())
    straight = (
        ", and a hand moves in straight lines: from where it is now to the first keyframe's "
        "pose, then on to each next one"
        if {"ee_abs", "ee_delta"} & spaces.keys()
        else ""
    )
    return (
        f"A call is a list of keyframes: up to {settings['max_keyframes']}, covering at most "
        f"{settings['max_call_s']:g} s. A keyframe has a time t, in seconds after the call "
        f"starts, and the values for the parts it names: {values}. Every part a keyframe names "
        f"reaches that keyframe's values at its t{straight}. Position parts come to rest at the "
        f"last keyframe. {example_text(spec, settings)} Time sets speed: the same distance over "
        "more time is a slower move."
    )


def _holding(settings: Settings, spec: RobotSpec, *, cameras: bool) -> str:
    spaces = space_groups(spec)
    examples = []
    if "grip" in spaces:
        examples.append("a closed grip you don't mention would stay closed")
    if "ee_abs" in spaces:
        examples.append("a hand given only z would move straight up or down")
    text = "Anything you leave out stays where it was last commanded."
    if examples:
        text += f" For example, {', and '.join(examples)}."
    text += " The world is paused between calls: time passes only while a call plays."
    moving = any(SPACES[part.space].velocity for part in spec.parts)
    if settings["path_density"] == "keyframes":
        text += (
            ' To pause, send a keyframe that names nothing: [{"t": 2}] holds every position part '
            f"still for 2 s{', then shows you the cameras' if cameras else ''}. Inside a call, a "
            "part that a keyframe leaves out stays at its previous value through that keyframe's "
            "time."
        )
    else:
        text += (
            " To pause, send rows that name nothing. Inside a call, a part that a row leaves "
            "out stays at its previous value through that row."
        )
    if moving:
        text += " A velocity part keeps moving while you pause: command 0 to stop it."
    return text


def _replies(settings: Settings, spec: RobotSpec, step: str, reply: str) -> str:
    spaces = space_groups(spec)
    detail = []
    if "ee_abs" in spaces or "ee_delta" in spaces:
        detail.append("millimetres (pos_mm) and degrees (rot_deg) for a hand")
    if "joint_abs" in spaces:
        detail.append("max_deg (degrees) and worst (the joint that missed most) for joints")
    if "grip" in spaces:
        detail.append("a number for a grip")
    gap = "how far it ended from the call's last " + step
    gap += f": {', '.join(detail)}" if detail else ""
    limit = f"{settings['max_call_s']:g}"
    lines = [
        f"{reply} For each part the call named, gap is {gap}. It is a size, not a direction.",
        "- completed: the call played.",
    ]
    posed = "ee_abs" in spaces or "ee_delta" in spaces
    if "joint_abs" in spaces:
        lines[1] += (
            " A joint held back by the table, an object or another arm shows in the gap, "
            "and the status stays completed."
        )
    if posed:
        lines.append(
            "- stopped_short: the call played, but a hand ended well short of its target. "
            "Something stopped it, such as the table, an object or another arm. When it missed in "
            "position, most_along in its gap is the axis with the largest miss; rot_deg shows "
            "an orientation miss."
        )
    lines += [
        f"- cut_short: a call plays at most {limit} s, so {step}s past {limit} s are not played. "
        "The call stops there, and the gap says how far each part is from the last "
        f"{step}.",
        "- ended: the episode is over and nothing more will move.",
        "- refused or vetoed: nothing moved, and the reason says what to change. Refused means "
        "the call itself was malformed, such as a value out of range. Vetoed means the robot "
        "can't do it as asked: a part too fast (the reason gives the least time that works)"
        + (
            ", or a pose it can't reach (the reason says how close the hand gets, and whether "
            "another arm posture reaches the target). Adjust the next call."
            if posed
            else ". Adjust the next call."
        ),
    ]
    return "\n".join(lines)


def _how_to_move(step: str) -> str:
    return "\n".join(
        (
            f"- In free space, away from objects, longer moves through several {step}s are fine.",
            "- Near objects and wherever contact is possible, move slower and look more often.",
            "- Especially near contact, look, and consider making the contact its own call.",
            "- After any contact (grasp, placement or release), look before the next step.",
            "- Take extra care with delicate moves: pours, tilts, insertions, turning a held "
            "object, and anything that could tip or knock something over. Consider going slower "
            "and using several calls, looking after each.",
        )
    )
