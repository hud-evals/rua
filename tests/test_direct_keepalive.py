"""A model that thinks for about 5 s between calls keeps its direct-control session.

hud's MCP client retires an idle pooled connection after 5 s. If the server closed it first, a
call sent just before then goes out on a dead connection, and the session dies with it. A tunnel
delays the server's close on its way to the client, which opens that window. ``relay`` stands in
for the tunnel.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from hud.capabilities import Capability, MCPClient

from rua.direct import DirectControl
from rua.embodiments.contract import ContractEmbodiment

from .sims import Arm, contract, filled, move, sim_env

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from hud.types import ToolResult

LATENCY_S = 0.5  # one way, so a call fails when sent between 5 - 2 * LATENCY_S and 5 s idle
PAUSE_S = 4.5
SPEED = {"position": 0.5, "rotation": math.pi, "joint": math.pi, "grip": 2.0}


@asynccontextmanager
async def relay(url: str, latency_s: float) -> AsyncGenerator[str]:
    """``url`` behind a TCP hop that delivers every byte and every close ``latency_s`` late."""
    target = urlsplit(url)
    loop = asyncio.get_running_loop()

    async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        late: asyncio.Queue[tuple[float, bytes]] = asyncio.Queue()

        async def deliver() -> None:
            while chunk := await late.get():
                await asyncio.sleep(chunk[0] - loop.time())
                if not chunk[1]:
                    break
                writer.write(chunk[1])
                await writer.drain()
            writer.close()

        delivering = asyncio.create_task(deliver())
        with contextlib.suppress(ConnectionError):
            while data := await reader.read(65536):
                late.put_nowait((loop.time() + latency_s, data))
        late.put_nowait((loop.time() + latency_s, b""))
        with contextlib.suppress(ConnectionError):
            await delivering

    async def accept(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        up_reader, up_writer = await asyncio.open_connection(target.hostname, target.port)
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))

    server = await asyncio.start_server(accept, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield target._replace(netloc=f"127.0.0.1:{port}").geturl()
    finally:
        server.close()


async def test_a_call_after_a_pause_just_under_five_seconds_keeps_the_session() -> None:
    names = ["j1", "j2", "j3", "gripper"]
    sim = Arm(contract("joint_pos", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names))
    embodiment = ContractEmbodiment(sim.contract, gripper=(0.0, 1.0), max_speed=SPEED)
    async with sim_env(sim, "arm", control=DirectControl(embodiment)) as (_, endpoint):
        *_, tools = await endpoint.capabilities()
        await endpoint.reset()
        async with relay(tools.url, LATENCY_S) as url:
            client = await MCPClient.connect(Capability.mcp(name="control", url=url))
            try:
                schemas = {tool.name: tool.inputSchema for tool in await client.list_tools()}

                async def turn(degrees: float) -> ToolResult:
                    name, arguments = move({"t": 0.5, "arm": {"j1": degrees}})
                    return await client.call_tool(name, filled(schemas[name], arguments))

                first = await turn(10)
                await asyncio.sleep(PAUSE_S)
                second = await turn(20)
            finally:
                await client.close()

    assert not first.isError
    assert not second.isError
    assert math.isclose(sim.actions[-1][0], math.radians(20), abs_tol=1e-6)
