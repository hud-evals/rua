"""Where the overview goes: the first user message (the default) or the system prompt.

The ``overview_placement`` setting is ``user`` or ``system``. With ``user`` the agent sends no
system prompt and the first user message is ``overview + OVERVIEW_SEPARATOR + task prompt``, for
every task and every agent type that drives a tool loop. With ``system`` the overview is the
system prompt and the task prompt is the first user message, unchanged. Nothing else the model
sees changes. A task prompt that already starts with the overview, as Code Control's env reset
returns it, is sent as it is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from hud.agents.tool_agent import ToolAgent
from hud.types import PromptMessage, TextContent

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from hud.agents.types import AgentConfig

OVERVIEW_SEPARATOR = "\n\n"

AgentT = TypeVar("AgentT", bound="ToolAgent[Any, Any]")


def fuse_prompt(overview: str, task_prompt: str) -> str:
    """The first user message: the overview, ``OVERVIEW_SEPARATOR`` and the task prompt."""
    return overview + OVERVIEW_SEPARATOR + task_prompt


class _OverviewInUserMessage:
    overview: str

    def __init__(self, config: AgentConfig, *, overview: str) -> None:
        super().__init__(config)  # ty: ignore[too-many-positional-arguments]
        self.overview = overview

    def _initial_messages(self, prompt: list[PromptMessage]) -> list[Any]:
        first = prompt[0] if prompt else None
        if first is None or first.role != "user" or not isinstance(first.content, TextContent):
            raise ValueError(
                "the task prompt must start with a user text message to carry the overview, "
                f"got {first!r}"
            )
        text = first.content.text
        if not text.startswith(fuse_prompt(self.overview, "")):
            text = fuse_prompt(self.overview, text)
        fused = PromptMessage(role="user", content=TextContent(type="text", text=text))
        return super()._initial_messages([fused, *prompt[1:]])  # ty: ignore[unresolved-attribute]


def build_with_overview(
    settings: Mapping[str, Any], overview: str, make: Callable[[dict[str, Any]], AgentT]
) -> AgentT:
    """The agent ``make`` builds, with ``overview`` where ``settings["overview_placement"]`` says.

    ``make`` gets the options the placement adds: the overview as ``system_prompt`` for ``system``,
    none for ``user``, where the agent is rebuilt to carry the overview in its first user message.
    """
    if settings["overview_placement"] == "system":
        return make({"system_prompt": overview})
    return overview_in_user_message(make({}), overview)


def overview_in_user_message(agent: AgentT, overview: str) -> AgentT:
    """``agent`` rebuilt so its first user message carries ``overview`` before the task prompt."""
    if not isinstance(agent, ToolAgent):
        raise ValueError(
            f"{type(agent).__name__} is not a tool-calling agent, so it has no first user "
            "message to carry the overview"
        )
    if agent.config.system_prompt:
        raise ValueError("the agent has a system prompt; nothing goes in the system prompt")
    kind = type(f"{type(agent).__name__}WithOverview", (_OverviewInUserMessage, type(agent)), {})
    return kind(agent.config, overview=overview)
