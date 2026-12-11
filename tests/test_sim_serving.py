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


class Scripted:
    """``num_envs`` envs that play ``script``, one ``(done, info)`` per step; each step pays 1.

    ``term`` scripts Isaac Lab's ``termination_manager.get_term("success")`` instead, which
    some Isaac Lab versions keep across reset.
    """

    def __init__(self, num_envs: int, script: list[tuple[list[bool], Any]], isaac: bool = False):
        self.num_envs = num_envs
        self.action_space = SimpleNamespace(shape=(num_envs, 1), dtype=np.float32)
        self.script = iter(script)
        self.term = np.zeros(num_envs, dtype=bool)
        if isaac:
            self.termination_manager = SimpleNamespace(get_term=lambda name: self.term)

    def reset(self, seed: int | None = None, options: Any = None) -> tuple[Any, dict[str, Any]]:
        return {"x": np.zeros((self.num_envs, 1), dtype=np.float32)}, {}

    def step(self, action: NDArray[Any]) -> tuple[Any, ...]:
        done, info = next(self.script)
        if "term" in info:
            self.term = np.array(info.pop("term"))
        observation = {"x": np.zeros((self.num_envs, 1), dtype=np.float32)}
        rows = np.array(done)
        return observation, np.ones(self.num_envs), rows, np.zeros_like(rows), info

    def close(self) -> None:
        pass


def grades(env: Scripted, steps: int, *, resets: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    """Reset ``env``'s bridge, play ``steps`` steps (resetting again before each in ``resets``)
    and grade every slot."""
    bridge = GymBridge(lambda: env, contract=None)
    bridge.reset()
    for i in range(steps):
        if i in resets:
            bridge.reset()
        bridge.step(np.zeros((env.num_envs, 1), dtype=np.float32))
    return bridge.result_slots()


@pytest.mark.parametrize(("last", "score"), [(True, 1.0), (False, 0.0)])
def test_a_slot_graded_before_its_env_is_done_scores_its_latest_success(
    last: bool, score: float
) -> None:
    script = [([False], {"success": np.array([True])}), ([False], {"success": np.array([last])})]

    assert grades(Scripted(1, script), 2) == [
        {"score": score, "success": last, "total_reward": 2.0}
    ]


def test_a_slot_keeps_the_success_of_the_step_its_env_is_done_on() -> None:
    script = [
        ([False], {"success": np.array([True])}),
        ([True], {"success": np.array([False])}),
        ([False], {"success": np.array([True])}),
    ]

    assert grades(Scripted(1, script), 3)[0]["score"] == 0.0


def test_a_slot_takes_its_own_success_key_and_keeps_it_when_a_peer_reports() -> None:
    script = [
        ([False, False], {"success": np.array([True, False]), "_success": np.array([True, True])}),
        (
            [False, False],
            {
                "success": np.array([False, False]),
                "_success": np.array([False, False]),
                "is_success": np.array([False, True]),
                "_is_success": np.array([False, True]),
            },
        ),
    ]

    assert [slot["score"] for slot in grades(Scripted(2, script), 2)] == [1.0, 1.0]


def test_a_slot_with_no_success_this_episode_scores_its_reward_whatever_its_peers_did() -> None:
    finished = {"success": np.array([True, False]), "_success": np.array([True, False])}
    script = [([True, False], finished), *[([False, False], {})] * 3]
    bridge = GymBridge(lambda: Scripted(2, script), contract=None)
    bridge.reset()
    for _ in range(2):
        bridge.step(np.zeros((2, 1), dtype=np.float32))
    beside_a_success = [slot["score"] for slot in bridge.result_slots()]
    bridge.reset()
    for _ in range(2):
        bridge.step(np.zeros((2, 1), dtype=np.float32))

    assert beside_a_success == [1.0, 2.0]
    assert [slot["score"] for slot in bridge.result_slots()] == [2.0, 2.0]


def test_isaacs_success_term_counts_only_on_the_step_its_env_is_done() -> None:
    script = [([True], {"term": [True]}), ([False], {"term": [True]}), ([False], {"term": [True]})]

    assert grades(Scripted(1, script, isaac=True), 3, resets=(1,)) == [
        {"score": 0.0, "success": False, "total_reward": 2.0}
    ]


async def test_a_capped_episode_is_graded_by_its_success() -> None:
    script = [([False], {"success": np.array([False])})] * 2
    bridge = GymBridge(lambda: Scripted(1, script), contract=None)
    await bridge.start()
    control = await bridge.serve_control()
    endpoint = RobotEndpoint.remote("127.0.0.1", control.sockets[0].getsockname()[1])
    await endpoint.start()
    try:
        await endpoint.reset(max_ticks=2)
        agent = await RobotClient.connect(
            robot_capability(url=bridge.url, contract=bridge.contract)
        )
        try:
            await agent.get_observation()
            for _ in range(2):
                await agent.send_action([0.0])
                await agent.get_observation()
        finally:
            await agent.close()
        graded = await endpoint.result()
    finally:
        await endpoint.stop()
        control.close()
        await bridge.stop()

    assert graded == {
        "score": 0.0,
        "success": False,
        "total_reward": 2.0,
        "max_ticks": 2,
        "ended_by": "max_ticks",
    }
