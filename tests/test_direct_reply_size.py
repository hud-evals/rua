"""A reply with many camera frames reaches the agent whole, however long the call ran.

The MCP server streams a call that runs past 15 s as SSE, and the client drops an SSE event over
1 MiB. ``DirectControl`` answers every call as one JSON body, so the frames stay at full size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from rua.environment.control import Settings

from .sims import move
from .yam_rig import World, drive, pictures

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.yam

SSE_AFTER_S = "mcp.server._streamable_http_modern._SSE_PING_INTERVAL"
MIB = 1024 * 1024


async def test_a_long_call_returns_over_a_mebibyte_of_full_size_frames(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(SSE_AFTER_S, 0.01)  # every call is now one the server would stream

    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 2.0, "arm": {"j1": 20}}),
        settings=Settings(frame_history=(-14.0, -7.0, 0.0)),
        noise=True,
        reference="joint_abs",
    )

    (result,) = agent.results
    assert sum(len(block.data) for block in result.content if block.type == "image") > MIB
    frames = pictures(result)
    assert len(frames) == 6
    assert {image.shape for _, image in frames} == {(256, 256, 3)}
