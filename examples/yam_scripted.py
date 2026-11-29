"""Play a JSON list of direct-control calls on the YAM sim and keep what happened.

    uv run python examples/yam_scripted.py calls.json out/

``calls.json`` is a list of calls, each with a ``tool``, its ``waypoints`` and a ``note``.
Dimensions a keyframe leaves out go in as null. The run writes ``replies.txt`` (one reply per
call), ``actions.npy`` (every action row the sim was sent) and one PNG per returned image.
Settings come from ``RUA_DC_*`` variables. Set ``MUJOCO_GL=egl`` on a machine with no display.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from fastmcp import Client

from rua.embodiments.yam import YamEmbodiment
from rua.embodiments.yam_sim import YamReach, yam_contract
from rua.environment import DirectControl, GymBridge, RobotEndpoint
from rua.environment.control import Settings

if TYPE_CHECKING:
    from collections.abc import Mapping


class LoggedReach(YamReach):
    """``YamReach`` that keeps every action row it was sent."""

    def __init__(self) -> None:
        super().__init__()
        self.actions: list[np.ndarray] = []

    def step(self, action: Any) -> Any:
        self.actions.append(np.array(action, dtype=np.float64))
        return super().step(action)


class Played(NamedTuple):
    replies: list[str]
    actions: np.ndarray
    tools: dict[str, dict[str, Any]]


def fill(schema: dict[str, Any], call: dict[str, Any]) -> dict[str, Any]:
    """The call with every property its tool lists, unset ones null."""
    properties = schema["properties"]
    arguments = {name: call.get(name) for name in properties}
    if "waypoints" in properties and "waypoints" in call:
        keys = properties["waypoints"]["items"]["properties"]
        arguments["waypoints"] = [{key: w.get(key) for key in keys} for w in call["waypoints"]]
    return arguments


async def play(
    calls: list[dict[str, Any]], out: Path, environ: Mapping[str, str] | None = None
) -> Played:
    """Run ``calls`` on a fresh sim, write the files, and return what they hold."""
    out.mkdir(parents=True, exist_ok=True)
    contract = Path(tempfile.mkdtemp()) / "contract.json"
    contract.write_text(json.dumps(yam_contract()))
    env = LoggedReach()
    sim = GymBridge(lambda: env, contract=contract)
    await sim.start()
    server = await sim.serve_control()
    endpoint = RobotEndpoint.remote("127.0.0.1", server.sockets[0].getsockname()[1])
    control = DirectControl(
        YamEmbodiment(), settings=Settings.from_env(os.environ if environ is None else environ)
    )
    control.attach(endpoint)
    await endpoint.start()
    try:
        capability = next(c for c in await endpoint.capabilities() if c.name == "control")
        await endpoint.reset()
        replies, shown = [], 0
        async with Client(capability.url) as client:
            tools = {tool.name: tool.input_schema for tool in await client.list_tools()}
            for number, call in enumerate(calls, start=1):
                result = await client.call_tool(
                    call["tool"], fill(tools[call["tool"]], call), raise_on_error=False
                )
                text = []
                for block in result.content:
                    if block.type == "text":
                        text.append(block.text)
                    elif block.type == "image":
                        shown += 1
                        (out / f"call{number:02d}-image{shown:03d}.png").write_bytes(
                            base64.b64decode(block.data)
                        )
                replies.append("\n".join(text))
                timing = control.timing
                print(
                    f"call {number}: wall {timing.wall_s * 1e3:.0f} ms, "
                    f"overhead {timing.overhead_s * 1e3:.0f} ms",
                    flush=True,
                )
        (out / "replies.txt").write_text("\n\n".join(replies) + "\n")
        actions = np.array(env.actions).reshape(-1, 7)
        np.save(out / "actions.npy", actions)
        return Played(replies, actions, tools)
    finally:
        await endpoint.stop()
        server.close()
        await sim.stop()


def main() -> None:
    calls_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    asyncio.run(play(json.loads(calls_path.read_text()), out))


if __name__ == "__main__":
    main()
