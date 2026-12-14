"""The sims robot scenarios run, the envs that serve them, and the agents that drive them.

A spawned sim re-imports its bridge class or env factory from this file by path,
so they live at module level. Each gym env reports, in its observation, the
shape of the last action ``step`` got.

``Arm`` is the direct-control sim: its observed state follows each
commanded action by a ``follow`` law, so one class plays every arm a settle
verdict is about. ``ScriptedLLM`` stands in for a tool-calling model.
"""

from __future__ import annotations

import inspect
import json
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from gymnasium.spaces import Box
from hud import Environment
from hud.agents.base import Agent
from hud.runtime import LocalRuntime

from rua.direct import DirectControl, grade
from rua.sim import GymBridge, RobotBridge, RobotEndpoint

from .cube_sim import CubeSim, cube_contract, cube_embodiment

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

    from hud import Run
    from hud.capabilities import Capability, MCPClient
    from hud.runtime import Provider
    from hud.types import ToolResult
    from numpy.typing import NDArray

    from rua.direct import Task

    from .cube_sim import Reference


@asynccontextmanager
async def sim_env(
    sim: RobotBridge, name: str, *, control: DirectControl | None = None
) -> AsyncGenerator[tuple[Environment, RobotEndpoint]]:
    """The docs' custom-bridge env for ``sim``, which this process serves, started.

    ``RobotEndpoint.remote`` attaches to a sim someone else runs; here that is
    the test, so the whole control plane is real without a spawned sim program.
    ``control`` adds direct control's motion tools. Each scenario declares the
    template it is about.
    """
    await sim.start()
    server = await sim.serve_control()
    env = Environment(name)
    endpoint = RobotEndpoint.remote("127.0.0.1", server.sockets[0].getsockname()[1]).attach(env)
    if control is not None:
        control.attach(endpoint)

    @env.initialize
    async def up() -> None:
        await endpoint.start()
        for capability in await endpoint.capabilities():
            env.add_capability(capability)

    @env.shutdown
    async def down() -> None:
        await endpoint.stop()

    try:
        await env.start()
        yield env, endpoint
    finally:
        await env.stop()
        server.close()
        await sim.stop()


def contract(
    action_type: str,
    low: list[float],
    high: list[float],
    names: list[str] | None = None,
    *,
    rate: float = 10,
) -> dict[str, Any]:
    """One camera, a state, and an action of ``action_type``. Default action is ``[x, grip]``."""
    labels = names or ["x", "grip"]
    return {
        "control_rate": rate,
        "features": {
            "observation/image": {"role": "observation", "type": "rgb"},
            "observation/state": {"role": "observation", "names": list(labels)},
            "action": {
                "role": "action",
                "type": action_type,
                "names": list(labels),
                "stats": {"min": low, "max": high},
            },
        },
    }


class Arm(RobotBridge):
    """An arm whose state becomes ``follow(arm, action)`` on every tick.

    It succeeds, which ends the episode, once ``done(state)`` holds. ``reads``
    maps the state to what the observation reports; ``side`` is the camera's.
    """

    def __init__(
        self,
        contract: dict[str, Any],
        home: list[float] | None = None,
        follow: Callable[[Arm, NDArray[np.float64]], NDArray[np.float64]] | None = None,
        *,
        done: Callable[[NDArray[np.float64]], bool] | None = None,
        reads: Callable[[NDArray[np.float64]], NDArray[np.float64]] | None = None,
        side: int = 8,
    ) -> None:
        super().__init__()
        self.contract = contract
        width = len(contract["features"]["action"]["names"])
        self.home = np.zeros(width) if home is None else np.asarray(home, dtype=np.float64)
        self.follow = follow or snap
        self.done = done
        self.reads = reads
        self.side = side
        self.state = self.home.copy()
        self.actions: list[NDArray[np.float64]] = []

    def reset(self, **task_args: Any) -> str:
        assert not task_args, (
            f"max_ticks and other direct-control args are not sim args: {task_args}"
        )
        self.state = self.home.copy()
        self.actions.clear()
        return "move x to 0.5, then close the gripper"

    def step(self, action: NDArray[Any]) -> None:
        target = np.asarray(action[0], dtype=np.float64)
        self.actions.append(target.copy())
        self.state = self.follow(self, target)
        self.success = self.done is not None and self.done(self.state)

    def get_observation(self) -> tuple[dict[str, NDArray[Any]], NDArray[Any]] | None:
        state = self.state if self.reads is None else self.reads(self.state)
        data = {
            "observation/image": np.zeros((1, self.side, self.side, 3), dtype=np.uint8),
            "observation/state": state[None].astype(np.float32),
        }
        return data, np.array([self.success])


def snap(arm: Arm, target: NDArray[np.float64]) -> NDArray[np.float64]:
    return target


def displace(arm: Arm, target: NDArray[np.float64]) -> NDArray[np.float64]:
    return arm.state + target


def lag(share: float) -> Callable[[Arm, NDArray[np.float64]], NDArray[np.float64]]:
    """Closes ``share`` of the gap to the command each tick."""
    return lambda arm, target: arm.state + share * (target - arm.state)


def still(noise: float) -> Callable[[Arm, NDArray[np.float64]], NDArray[np.float64]]:
    """Never moves; its sensor reads ``noise`` high then low on alternate ticks."""
    return lambda arm, target: arm.home + noise * (-1) ** len(arm.actions)


def offset(by: list[float]) -> Callable[[Arm, NDArray[np.float64]], NDArray[np.float64]]:
    """Settles a fixed offset, in action columns, away from every command."""
    return lambda arm, target: target + np.asarray(by)


def fingers(arm: Arm, target: NDArray[np.float64]) -> NDArray[np.float64]:
    """Two fingers close 5 cm per tick; the left one jams on an object at 0.3."""
    close = np.minimum(arm.state[1:] + 0.05, target[1:])
    close[0] = min(close[0], 0.3)
    return np.concatenate([arm.state[:1], close])


def reached(state: NDArray[np.float64]) -> bool:
    """The default task: hold ``x >= 0.5`` with the gripper closed."""
    return bool(state[0] >= 0.5 and state[1] >= 0.9)


class ScriptedLLM(Agent):
    """Stands in for a tool-calling LLM: plays fixed MCP calls, keeps their results.

    A call lists only the parts and dimensions it sets. The schema's other properties go in as
    null, as a strict-mode model sends them. A bare function runs between calls, and a coroutine
    function is awaited, so a model can think while a real-time sim runs on.
    """

    def __init__(self, *calls: tuple[str, dict[str, Any]] | Callable[[], Any]) -> None:
        super().__init__()
        self.calls = calls
        self.tools: set[str] = set()
        self.schemas: dict[str, dict[str, Any]] = {}
        self.descriptions: dict[str, str] = {}
        self.results: list[ToolResult] = []

    async def __call__(self, run: Run) -> None:
        client = cast("MCPClient", await run.client.open("control"))
        listed = await client.list_tools()
        self.tools = {tool.name for tool in listed}
        self.schemas = {tool.name: tool.inputSchema for tool in listed}
        self.descriptions = {tool.name: tool.description or "" for tool in listed}
        for call in self.calls:
            if callable(call):
                if inspect.isawaitable(done := call()):
                    await done
                continue
            name, arguments = call
            self.results.append(await client.call_tool(name, filled(self.schemas[name], arguments)))
        run.trace.content = "done"

    def replies(self) -> list[str]:
        """Each result's text."""
        return [
            "\n".join(block.text for block in result.content if block.type == "text")
            for result in self.results
        ]

    def bodies(self) -> list[dict[str, Any]]:
        """Each result's JSON body, its first text block."""
        return [
            json.loads(next(block.text for block in result.content if block.type == "text"))
            for result in self.results
        ]

    def images(self) -> list[int]:
        """How many images each result carries."""
        return [sum(block.type == "image" for block in result.content) for result in self.results]


def filled(schema: dict[str, Any], value: Any) -> Any:
    """``value`` with every property the schema lists at every depth, unset ones null."""
    if isinstance(value, dict) and "properties" in schema:
        return {name: filled(sub, value.get(name)) for name, sub in schema["properties"].items()}
    if isinstance(value, list) and "items" in schema:
        return [filled(schema["items"], item) for item in value]
    return value


def move(*keyframes: dict[str, Any], note: str | None = "moving") -> tuple[str, dict[str, Any]]:
    return "move", {"keyframes": list(keyframes), "note": note}


@asynccontextmanager
async def arm_env(
    sim: RobotBridge, control: DirectControl, task: Task | None = None
) -> AsyncGenerator[Environment]:
    """``sim`` with direct control attached, as the ``arm`` env whose ``reach`` is graded.

    The sim grades it, unless ``task`` is given: then the recording grades it.
    """
    async with sim_env(sim, "arm", control=control) as (env, endpoint):

        @env.template()
        async def reach(
            max_ticks: int | None = None, cube_xy: list[float] | None = None
        ) -> AsyncGenerator[Any, Any]:
            options = {"max_ticks": max_ticks, "cube_xy": cube_xy}
            ep = await endpoint.reset(**{k: v for k, v in options.items() if v is not None})
            yield {"prompt": task.instruction if task else ep["prompt"]}
            yield grade(task, control.recording) if task else await endpoint.result()

        yield env


NATIVE = {"video_native": True}


@asynccontextmanager
async def served(
    tmp_path: Path, control: DirectControl | None = None
) -> AsyncGenerator[tuple[Capability, Capability, RobotEndpoint]]:
    """The cube arm's observations and ``control`` capabilities, its episode just reset."""
    sim = cube_sim(tmp_path, reference="joint_abs")
    control = control or DirectControl(cube_embodiment("joint_abs"))
    async with sim_env(sim, "arm", control=control) as (_, endpoint):
        await endpoint.reset()
        named = {capability.name: capability for capability in await endpoint.capabilities()}
        yield named["control-observations"], named["control"], endpoint


EPISODE_TICKS = 3

# A minimal contract, exactly as documented: one camera, a state vector, an action.
STUB_CONTRACT = {
    "control_rate": 5,
    "features": {
        "observation/image": {"role": "observation", "type": "rgb"},
        "observation/state": {"role": "observation", "names": ["slot", "tick"]},
        "action": {"role": "action", "names": ["a0", "a1"]},
    },
}


class StubSim(RobotBridge):
    """Cameras and a 2-D state, terminating after ``EPISODE_TICKS`` ticks.

    Slot ``i``'s state carries ``i + 1``, and its grade is the sum of the actions
    that slot received, so with an echoing policy the grade names the slot the
    connection actually drove.
    """

    def __init__(
        self, num_envs: int = 1, *, contract: dict[str, Any] = STUB_CONTRACT, side: int = 16
    ) -> None:
        super().__init__()
        self.num_envs = num_envs
        self.contract = contract
        self.side = side
        self.tick = 0
        self.executed = np.zeros(num_envs)

    def reset(self, **task_args: Any) -> str:
        self.tick = 0
        self.executed[:] = 0.0
        return f"stub task: {task_args.get('goal', 'none')}"

    def step(self, action: NDArray[Any]) -> None:
        self.tick += 1
        self.executed += np.asarray(action)[:, 0]  # one row per slot

    def get_observation(self) -> tuple[dict[str, NDArray[Any]], NDArray[Any]]:
        slots = np.arange(1, self.num_envs + 1, dtype=np.float32)
        cameras = [
            name
            for name, feature in self.contract["features"].items()
            if feature.get("type") == "rgb"
        ]
        data: dict[str, NDArray[Any]] = {
            camera: np.full((self.num_envs, self.side, self.side, 3), self.tick, dtype=np.uint8)
            for camera in cameras
        }
        data["observation/state"] = np.stack(
            [slots, np.full(self.num_envs, self.tick, dtype=np.float32)], axis=1
        )
        return data, np.full(self.num_envs, self.tick >= EPISODE_TICKS)

    def result_slots(self) -> list[dict[str, Any]]:
        # Per-slot grades, never one batch-wide scalar: the token has to resolve.
        return [
            {"score": float(echoed), "success": bool(echoed), "total_reward": float(echoed)}
            for echoed in self.executed
        ]


@asynccontextmanager
async def stub_episode(sim: StubSim, name: str) -> AsyncGenerator[Provider]:
    """``sim`` as env ``name``, whose ``episode`` the sim grades, placed in this process."""
    async with sim_env(sim, name) as (env, endpoint):

        @env.template()
        async def episode(goal: str = "lift") -> AsyncGenerator[Any, Any]:
            ep = await endpoint.reset(goal=goal)
            yield {"prompt": ep["prompt"]}  # one slot: the token is optional
            yield await endpoint.result()

        yield LocalRuntime(env)


class Reach(RobotBridge):
    """A bridge with a constructor parameter; its contract is set after construction."""

    def __init__(self, *, use_delta: bool = False) -> None:
        super().__init__()
        self.use_delta = use_delta

    def reset(self, **task_args: Any) -> str:
        return f"reach with use_delta={self.use_delta}"

    def step(self, action: NDArray[Any]) -> None:
        del action

    def get_observation(self) -> tuple[dict[str, NDArray[Any]], NDArray[Any]]:
        return {"x": np.zeros((self.num_envs, 1), dtype=np.float32)}, np.zeros(self.num_envs, bool)


class PlainEnv:
    """A single gym env with a ``Box(2, 2)`` action space."""

    action_space = Box(-1.0, 1.0, shape=(2, 2), dtype=np.float32)

    def __init__(self) -> None:
        self.received: tuple[int, ...] = ()

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        return self.observation(), {}

    def step(self, action: NDArray[Any]) -> tuple[Any, ...]:
        self.received = np.shape(action)
        return self.observation(), 0.5, False, False, {}

    def observation(self) -> dict[str, NDArray[Any]]:
        return {
            "received": np.array(self.received or (0,), dtype=np.float32),
            "camera": np.zeros((4, 4, 3), dtype=np.uint8),
        }

    def close(self) -> None:
        pass


class HiddenEnv(PlainEnv):
    """``PlainEnv`` that reports the step count as hidden state in ``info["privileged"]``."""

    def __init__(self) -> None:
        super().__init__()
        self.steps = 0

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        self.steps = 0
        return self.observation(), {"privileged": {"count": np.array([0.0, 7.0])}}

    def step(self, action: NDArray[Any]) -> tuple[Any, ...]:
        self.steps += 1
        info = {"privileged": {"count": np.array([float(self.steps), 7.0])}}
        return self.observation(), 0.5, False, False, info


class VectorEnv:
    """``num_envs`` envs stepped together, exposing the per-env ``single_action_space``."""

    single_action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def __init__(self, num_envs: int) -> None:
        self.num_envs = num_envs
        self.action_space = Box(-1.0, 1.0, shape=(num_envs, 2), dtype=np.float32)
        self.received: tuple[int, ...] = ()

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None) -> Any:
        return self.observation(), {}

    def step(self, action: NDArray[Any]) -> tuple[Any, ...]:
        self.received = np.shape(action)
        rewards = np.full(self.num_envs, 0.25)
        done = np.zeros(self.num_envs, dtype=bool)
        return self.observation(), rewards, done, done, {}

    def observation(self) -> dict[str, NDArray[Any]]:
        received = np.array(self.received or (0, 0), dtype=np.float32)
        return {"received": np.tile(received, (self.num_envs, 1))}

    def close(self) -> None:
        pass


def plain_env() -> PlainEnv:
    return PlainEnv()


def hidden_env() -> HiddenEnv:
    return HiddenEnv()


def vector_env(**build: Any) -> VectorEnv:
    """A factory taking its build args as ``**kwargs``, like many registry wrappers."""
    return VectorEnv(int(build["num_envs"]))


def cube_sim(
    directory: Path,
    make: Callable[[], Any] | None = None,
    *,
    reference: Reference = "ee_abs",
    bridge: type[GymBridge] = GymBridge,
    **build: Any,
) -> GymBridge:
    """``CubeSim`` (or what ``make`` builds) as a gym bridge with the cube sim's wire contract."""
    path = directory / "contract.json"
    path.write_text(json.dumps(cube_contract(reference)))
    return bridge(make or (lambda: CubeSim(reference=reference, **build)), contract=path)
