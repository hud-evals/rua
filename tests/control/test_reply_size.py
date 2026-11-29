"""A reply's images stay under the MCP client's 1 MiB SSE event cap, whatever the cameras show."""

from __future__ import annotations

import asyncio
import socket
from base64 import b64decode
from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np
import pytest
import uvicorn
from fastmcp import Client, Context, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from mcp.types import ImageContent, TextContent
from PIL import Image

from rua.environment.control import Outcome
from rua.environment.control.frames import Frame
from rua.environment.control.reply import IMAGE_BUDGET_BYTES, render

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

SSE_CAP = 1024 * 1024


def _noise(seed: int, side: int = 640) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (side, side, 3), dtype=np.uint8)


def _frames(count: int, side: int = 640) -> list[Frame]:
    return [Frame(f"cam{i % 3}", -0.1 * (i // 3), _noise(i, side)) for i in range(count)]


def _render(frames: list[Frame]) -> list[TextContent | ImageContent]:
    return render(Outcome("played", 3, 1.0), {}, frames, {})


def _images(content: list[TextContent | ImageContent]) -> list[ImageContent]:
    return [c for c in content if isinstance(c, ImageContent)]


def test_small_frames_stay_lossless_png() -> None:
    images = _images(_render(_frames(2, side=32)))
    assert [i.mime_type for i in images] == ["image/png"] * 2


def test_oversized_reply_keeps_every_frame_and_fits() -> None:
    frames = _frames(9)
    content = _render(frames)
    images = _images(content)
    assert len(images) == len(frames)
    assert sum(len(i.data) for i in images) <= IMAGE_BUDGET_BYTES
    captions = [c.text for c in content if isinstance(c, TextContent)][1:]
    assert captions == [
        f"camera {f.camera}, now:"
        if f.offset_s == 0
        else f"camera {f.camera} at {f.offset_s:.2f} s:"
        for f in frames
    ]


def test_every_frame_is_shrunk_by_the_same_factor() -> None:
    sizes = {Image.open(BytesIO(b64decode(i.data))).size for i in _images(_render(_frames(9)))}
    assert len(sizes) == 1


async def _ignore(progress: float, total: float | None, message: str | None) -> None:
    return None


@pytest.fixture
async def look_url() -> AsyncIterator[str]:
    """A live HTTP MCP server whose ``look`` tool replies with ``count`` frames."""
    server = FastMCP("reply-size")

    @server.tool
    async def look(count: int, ctx: Context) -> list[TextContent | ImageContent]:
        await ctx.report_progress(1, 2)  # progress makes the server answer as an SSE stream
        return _render(_frames(count))

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = uvicorn.Config(server.http_app(), host="127.0.0.1", port=port, log_level="warning")
    uvicorn_server = uvicorn.Server(config)
    task = asyncio.create_task(uvicorn_server.serve())
    while not uvicorn_server.started:  # noqa: ASYNC110  uvicorn exposes no startup event
        await asyncio.sleep(0.01)
    yield f"http://127.0.0.1:{port}/mcp"
    uvicorn_server.should_exit = True
    await task


@pytest.mark.parametrize("count", [3, 9, 18])
async def test_reply_reaches_a_default_mcp_client(look_url: str, count: int) -> None:
    transport = StreamableHttpTransport(look_url)
    assert transport.max_sse_event_size == SSE_CAP
    async with Client(transport) as client:
        result = await client.call_tool("look", {"count": count}, progress_handler=_ignore)
    assert len(_images(result.content)) == count
