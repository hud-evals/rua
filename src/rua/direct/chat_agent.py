"""The OpenAI-compatible chat agent that sends every image a tool result holds and keeps a horizon.

hud's ``OpenAIChatAgent`` sends only the last image of a tool result and never drops an old
one, so a multi-camera reply reaches the model as one camera and a long episode ends in the
provider's request size limit. This subclass sends every image and replaces the images of
turns older than ``image_turns`` with a text stub, the same horizon a Claude agent gets.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from hud.agents.openai_compatible.agent import OpenAIChatAgent
from hud.agents.types import OpenAIChatConfig
from hud.types import ImageContent
from pydantic import Field

if TYPE_CHECKING:
    from hud.agents.tool_agent import RunState
    from hud.agents.types import AgentStep
    from hud.types import ToolCall, ToolResult
    from openai.types.chat import ChatCompletionMessageParam

IMAGE_STUB = "[Earlier tool-result image omitted by image-history policy.]"


class ChatHorizonConfig(OpenAIChatConfig):
    """``image_turns`` keeps the images of that many recent tool results; ``None`` keeps all."""

    image_turns: int | None = Field(default=None, gt=0)


class ChatHorizonAgent(OpenAIChatAgent):
    """An ``OpenAIChatAgent`` that shows the model every camera and a bounded image history."""

    config_cls = ChatHorizonConfig
    config: ChatHorizonConfig

    def _format_result(
        self,
        call: ToolCall,
        result: ToolResult,
        state: RunState[ChatCompletionMessageParam],
    ) -> ChatCompletionMessageParam | list[ChatCompletionMessageParam] | None:
        formatted = super()._format_result(call, result, state)
        images = [item for item in result.content if isinstance(item, ImageContent)]
        if not isinstance(formatted, list) or len(images) < 2:
            return formatted
        tool_message, user_message = formatted
        content = cast("list[dict[str, Any]]", user_message["content"])
        content[1:] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:{image.mimeType};base64,{image.data}"},
            }
            for image in images
        ]
        return [tool_message, user_message]

    async def get_response(
        self,
        state: RunState[ChatCompletionMessageParam],
        *,
        system_prompt: str | None = None,
        citations_enabled: bool = False,
    ) -> AgentStep:
        if self.config.image_turns is not None:
            drop_old_images(state.messages, self.config.image_turns)
        return await super().get_response(
            state, system_prompt=system_prompt, citations_enabled=citations_enabled
        )


def drop_old_images(messages: list[ChatCompletionMessageParam], turns: int) -> None:
    """Replace the images of all but the newest ``turns`` tool results with a text stub."""
    kept = 0
    for index in range(len(messages) - 1, 0, -1):
        message = messages[index]
        content = message.get("content")
        if (
            message["role"] != "user"
            or messages[index - 1]["role"] != "tool"
            or not isinstance(content, list)
        ):
            continue
        parts = cast("list[dict[str, Any]]", content)
        if not any(part.get("type") == "image_url" for part in parts):
            continue
        kept += 1
        if kept > turns:
            content[:] = [
                {"type": "text", "text": IMAGE_STUB} if part.get("type") == "image_url" else part
                for part in parts
            ]
