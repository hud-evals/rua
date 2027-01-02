"""Serving a sim: what a sim process reports, and the shapes a gym env receives and returns.

``RobotEndpoint(bridge)`` and ``attach_gym(env, factory)`` both run the sim in a child
process; a ``GymBridge`` can also be served in this one. These scenarios drive
the sims in ``sims`` through the public surface: the endpoint's control calls,
the served env's ``robot`` binding, and ``RobotClient`` on the ``rua/0``
wire. A gym env reports in its observation the shape of the action it was
stepped with.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import websockets
from hud import Environment, Task
from hud.clients import connect
from hud.runtime import LocalRuntime

from rua.capabilities import RobotClient, robot_capability, unpackb
from rua.sim import GymBridge, RobotEndpoint, attach_gym

from .sims import Reach, hidden_env, plain_env, vector_env

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

CONTRACT = {"control_rate": 10, "features": {"action": {"role": "action", "names": ["a"]}}}


async def test_a_spawned_bridge_carries_its_declaration_into_the_child() -> None:
    declared = Reach(use_delta=True)
    declared.contract = CONTRACT
    declared.num_envs = 2
    declared.metadata = {"backend": "test"}
    endpoint = RobotEndpoint(declared)

    await endpoint.start()
    try:
        contract = await endpoint.contract()
        (robot,) = await endpoint.capabilities()
        first = await endpoint.reset()
        async with websockets.connect(robot.url) as socket:
            greeting = unpackb(await socket.recv())
    finally:
        await endpoint.stop()

    assert contract == CONTRACT
    assert robot.params["contract"] == CONTRACT
    assert first["prompt"] == "reach with use_delta=True"
    assert greeting == {"backend": "test", "claim_required": True}
    with pytest.raises(OSError):
        await websockets.connect(robot.url, open_timeout=5)


async def test_a_client_whose_sim_stops_raises_instead_of_waiting() -> None:
    declared = Reach(use_delta=True)
    declared.contract = CONTRACT
    declared.num_envs = 2
    endpoint = RobotEndpoint(declared)

    await endpoint.start()
    try:
        (robot,) = await endpoint.capabilities()
        claimed = await endpoint.reset()
        client = await RobotClient.connect(robot, token=claimed["token"])
        await client.get_observation()
    finally:
        await endpoint.stop()

    try:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="connection closed"):
                await asyncio.wait_for(client.get_observation(), timeout=10)
    finally:
        await client.close()


def gym_env(factory: Callable[..., Any], **defaults: Any) -> Environment:
    env = Environment("gym")
    sim = attach_gym(env, factory, contract=None, **defaults)

    @env.template()
    async def episode():
        claimed = await sim.reset()
        yield {"prompt": claimed["prompt"], "bindings": {"robot": {"token": claimed["token"]}}}
        yield await sim.result(token=claimed["token"])

    return env


async def step_once(env: Environment, action: list[float]) -> tuple[dict[str, Any], Any]:
    """Start ``episode`` on ``env``, play ``action`` once, and grade: the stepped observation
    and the grade."""
    async with (
        LocalRuntime(env)(Task(env=env.name, id="scenario")) as runtime,
        connect(runtime) as client,
    ):
        started = await client.start_task("episode")
        agent = await RobotClient.connect(
            client.binding("robot"), token=started["bindings"]["robot"]["token"]
        )
        try:
            await agent.get_observation()
            await agent.send_action(action)
            stepped = await agent.get_observation()
        finally:
            await agent.close()
        return stepped, await client.grade({"answer": "done"})


async def test_opening_the_robot_binding_returns_this_packages_client() -> None:
    env = gym_env(plain_env)
    async with (
        LocalRuntime(env)(Task(env=env.name, id="scenario")) as runtime,
        connect(runtime) as client,
    ):
        await client.start_task("episode")
        robot = await client.open("robot")
        assert isinstance(robot, RobotClient)
        await robot.get_observation()
        await robot.send_action([0.1, 0.2, 0.3, 0.4])
        stepped = await robot.get_observation()

    assert stepped["data"]["received"].tolist() == [2.0, 2.0]


async def test_a_flat_action_reaches_a_box_action_space_in_its_own_shape() -> None:
    stepped, graded = await step_once(gym_env(plain_env), [0.1, 0.2, 0.3, 0.4])

    assert stepped["data"]["received"].tolist() == [2.0, 2.0]
    assert float(stepped["reward"]) == 0.5
    assert stepped["terminated"] is False
    assert graded.items() >= {"score": 0.5, "success": False, "total_reward": 0.5}.items()


async def test_hidden_state_is_a_privileged_feature_only_a_privileged_read_returns() -> None:
    env = gym_env(hidden_env)
    async with (
        LocalRuntime(env)(Task(env=env.name, id="scenario")) as runtime,
        connect(runtime) as client,
    ):
        await client.start_task("episode")
        robot = await client.open("robot")
        assert isinstance(robot, RobotClient)
        await robot.get_observation()
        await robot.send_action([0.1, 0.2, 0.3, 0.4])
        seen = await robot.get_observation()
        await robot.send_action([0.1, 0.2, 0.3, 0.4])
        hidden = await robot.get_observation(privileged=True)

    assert robot.contract["features"]["privileged/count"]["role"] == "privileged"
    assert robot.contract["features"]["privileged/count"]["names"] == ["count_0", "count_1"]
    assert "privileged/count" not in seen["data"]
    assert hidden["data"]["privileged/count"].tolist() == [2.0, 7.0]
    assert "received" in hidden["data"]


async def test_a_vector_env_built_from_kwargs_gets_one_action_row_per_env() -> None:
    stepped, graded = await step_once(gym_env(vector_env, num_envs=2), [0.1, 0.2])

    assert stepped["data"]["received"].tolist() == [2.0, 2.0]
    assert float(stepped["reward"]) == 0.25
    assert graded.items() >= {"score": 0.25, "success": False, "total_reward": 0.25}.items()


class VectorAutoReset:
    """Two lockstep envs that reset inside ``step``; env 1 finishes on the first step.

    ``per_env`` reports the final observation as gymnasium vector envs do (one obs per env),
    otherwise as Isaac Lab does (an obs-shaped batch).
    """

    num_envs = 2
    action_space = SimpleNamespace(shape=(2, 1), dtype=np.float32)

    def __init__(self, per_env: bool) -> None:
        self.per_env = per_env
        self.ticks = np.zeros(2)

    def observe(self) -> dict[str, NDArray[Any]]:
        return {"state": self.ticks[:, None].astype(np.float32)}

    def reset(self, seed: int | None = None, options: Any = None) -> tuple[Any, dict[str, Any]]:
        self.ticks[:] = 0
        return self.observe(), {}

    def step(self, action: NDArray[Any]) -> tuple[Any, ...]:
        self.ticks += 1
        final = self.observe()
        done = np.array([False, True])
        self.ticks[done] = 0
        if self.per_env:
            final = np.array([None, {"state": final["state"][1]}], dtype=object)
        return self.observe(), np.zeros(2), np.zeros(2, dtype=bool), done, {"final_obs": final}

    def close(self) -> None:
        pass


@pytest.mark.parametrize("per_env", [False, True], ids=["batched-final-obs", "per-env-final-obs"])
async def test_a_finished_env_is_observed_on_the_frame_it_ended_on(per_env: bool) -> None:
    bridge = GymBridge(lambda: VectorAutoReset(per_env), contract=None)
    await bridge.start()
    control = await bridge.serve_control()
    endpoint = RobotEndpoint.remote("127.0.0.1", control.sockets[0].getsockname()[1])
    await endpoint.start()
    try:
        robot = robot_capability(url=bridge.url, contract=bridge.contract)
        tokens = [(await endpoint.reset())["token"] for _ in range(2)]
        agents = [await RobotClient.connect(robot, token=token) for token in tokens]
        try:
            for agent in agents:
                await agent.get_observation()
                await agent.send_action([0.0])
            observed = [await agent.get_observation() for agent in agents]
        finally:
            for agent in agents:
                await agent.close()
    finally:
        await endpoint.stop()
        control.close()
        await bridge.stop()

    assert [observation["terminated"] for observation in observed] == [False, True]
    # Env 1 was reset after its first tick; its observation is still that tick.
    assert [observation["data"]["state"].tolist() for observation in observed] == [[1.0], [1.0]]


@pytest.mark.parametrize(
    ("terminal_success", "reset_success", "score"),
    [(True, False, 1.0), (False, True, 0.0), (None, True, -0.25)],
)
def test_same_step_autoreset_grades_the_finished_episode(
    terminal_success: bool | None, reset_success: bool, score: float
) -> None:
    class Scored(VectorAutoReset):
        def step(self, action: NDArray[Any]) -> tuple[Any, ...]:
            obs, _, terminated, truncated, info = super().step(action)
            # Gymnasium returns the reset info at the top level for the finished slot.
            info["success"] = np.array([False, reset_success])
            info["_final_info"] = truncated
            info["final_info"] = {}
            if terminal_success is not None:
                info["final_info"]["is_success"] = np.array([False, terminal_success])
            return obs, np.full(2, -0.25), terminated, truncated, info

    bridge = GymBridge(lambda: Scored(per_env=True), contract=None)
    bridge.reset()
    bridge.step(np.zeros((2, 1)))
    assert bridge.result_slots()[1] == {
        "score": score,
        "success": bool(terminal_success),
        "total_reward": -0.25,
    }


def test_only_autoreset_slots_take_their_success_from_final_info() -> None:
    class Mixed(VectorAutoReset):
        def step(self, action: NDArray[Any]) -> tuple[Any, ...]:
            obs, reward, terminated, truncated, info = super().step(action)
            terminated[0] = True
            info["success"] = np.array([True, False])
            info["_final_info"] = truncated
            info["final_info"] = {"task_success": np.array([False, True])}
            return obs, reward, terminated, truncated, info

    bridge = GymBridge(lambda: Mixed(per_env=False), contract=None)
    bridge.reset()
    bridge.step(np.zeros((2, 1)))
    assert [slot["score"] for slot in bridge.result_slots()] == [1.0, 1.0]


async def test_the_robot_wire_negotiates_no_compression() -> None:
    declared = Reach(use_delta=True)
    declared.contract = CONTRACT
    declared.num_envs = 2
    endpoint = RobotEndpoint(declared)

    await endpoint.start()
    try:
        (robot,) = await endpoint.capabilities()
        claimed = await endpoint.reset()
        # A stock client offers permessage-deflate; the bridge must decline it.
        async with websockets.connect(robot.url) as offering:
            offered = offering.protocol.extensions
        client = await RobotClient.connect(robot, token=claimed["token"])
        negotiated = client._ws.protocol.extensions  # noqa: SLF001
        await client.close()
    finally:
        await endpoint.stop()

    assert offered == []
    assert negotiated == []
