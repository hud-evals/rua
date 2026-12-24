"""Real time: a bridge with ``real_time`` keeps sim time running while the agent thinks.

A bridge in this process serves its control channel and its ``rua/0`` WebSocket, as in
``test_slots``. Agents act the way a policy does (``RobotClient``) or the way a model does
through Direct Control. Cases assert the rows the sim was stepped with, when, and what each
connection and the trace saw.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hud import Task
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.capabilities import RobotClient, robot_capability
from rua.direct import DirectControl
from rua.direct.tools import REAL_TIME
from rua.embodiments.contract import ContractEmbodiment
from rua.sim import GymBridge, RobotBridge, RobotEndpoint
from rua.sim.bridge import HUD_STATE, _apply_declaration_state
from rua.sim.endpoint import _bridge_init_kwargs
from rua.sim.gym import gym_command

from .cube_sim import CubeSim, cube_contract, cube_embodiment
from .rig import pictures
from .sims import Arm, Reach, ScriptedLLM, StubSim, arm_env, contract, move
from .test_trace_reporting import frames_in, recorded

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from hud.capabilities import Capability
    from numpy.typing import NDArray

RATE = 50
PERIOD = 1 / RATE
SPEED = {"position": 0.5, "rotation": math.pi, "joint": math.pi, "grip": 2.0}


class Sim(RobotBridge):
    """``num_envs`` slots of a one-dimensional action at ``RATE`` Hz that keep time running.

    Records every batched step and its wall time. Every slot terminates after ``terminal_at``
    steps, and each step takes ``step_s`` seconds.
    """

    real_time = True

    def __init__(
        self, num_envs: int = 1, *, terminal_at: int | None = None, step_s: float = 0.0
    ) -> None:
        super().__init__()
        self.num_envs = num_envs
        self.terminal_at = terminal_at
        self.step_s = step_s
        self.contract = {
            "control_rate": RATE,
            "features": {"action": {"role": "action", "names": ["a"]}},
        }
        self.steps: list[list[float]] = []
        self.times: list[float] = []

    def reset(self, **task_args: Any) -> str:
        self.steps.clear()
        return "prompt"

    def step(self, action: NDArray[Any]) -> None:
        time.sleep(self.step_s)
        self.steps.append(np.asarray(action).reshape(-1).tolist())
        self.times.append(time.monotonic())

    def get_observation(self) -> tuple[dict[str, NDArray[Any]], NDArray[Any]]:
        done = self.terminal_at is not None and len(self.steps) >= self.terminal_at
        tick = np.full((self.num_envs, 1), len(self.steps), dtype=np.float32)
        return {"tick": tick}, np.full(self.num_envs, done)


class Frozen(Sim):
    real_time = False


@asynccontextmanager
async def serving(sim: Sim) -> AsyncGenerator[tuple[RobotEndpoint, Capability]]:
    """Serve ``sim``: a started endpoint on its control channel, and the ``robot`` capability."""
    await sim.start()
    control = await sim.serve_control()
    endpoint = RobotEndpoint.remote("127.0.0.1", control.sockets[0].getsockname()[1])
    await endpoint.start()
    try:
        yield endpoint, robot_capability(url=sim.url, contract=await endpoint.contract())
    finally:
        await endpoint.stop()
        control.close()
        await sim.stop()


async def act(robot: Capability, *actions: float) -> list[dict[str, Any]]:
    """Connect, send ``actions`` at once, and return the seed and one observation per action."""
    agent = await RobotClient.connect(robot)
    try:
        seen = [await agent.get_observation()]
        for value in actions:
            await agent.send_action([value])
        seen += [await asyncio.wait_for(agent.get_observation(), timeout=5) for _ in actions]
    finally:
        await agent.close()
    return seen


def ticks(seen: list[dict[str, Any]]) -> list[int]:
    return [obs["meta"]["tick"] for obs in seen]


async def test_nothing_steps_before_the_first_action_which_plays_on_arrival() -> None:
    sim = Sim()

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        agent = await RobotClient.connect(robot)
        try:
            seed = await agent.get_observation()
            await asyncio.sleep(10 * PERIOD)
            before = len(sim.steps)
            sent = time.monotonic()
            await agent.send_action([1.0])
            first = await agent.get_observation()
            waited = time.monotonic() - sent
        finally:
            await agent.close()

    assert (before, seed["meta"]["tick"], first["meta"]["tick"]) == (0, 0, 1)
    assert sim.steps[0] == [1.0]
    assert waited < PERIOD


async def test_queued_actions_play_in_order_then_the_last_one_holds() -> None:
    sim = Sim()

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        seen = await act(robot, 1.0, 2.0, 3.0)
        await asyncio.sleep(10 * PERIOD)
        steps = list(sim.steps)

    assert ticks(seen) == [0, 1, 2, 3]
    assert [obs["data"]["tick"].tolist() for obs in seen[1:]] == [[1.0], [2.0], [3.0]]
    assert steps[:3] == [[1.0], [2.0], [3.0]]
    assert len(steps) >= 3 + 5
    assert set(map(tuple, steps[3:])) == {(3.0,)}


async def test_hold_ticks_send_no_observation() -> None:
    sim = Sim()

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        agent = await RobotClient.connect(robot)
        try:
            await agent.get_observation()
            await agent.send_action([1.0])
            await agent.get_observation()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(agent.get_observation(), timeout=10 * PERIOD)
        finally:
            await agent.close()

    assert len(sim.steps) >= 5


async def test_time_runs_on_without_a_connection_and_the_next_one_sees_its_tick() -> None:
    sim = Sim()

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        await act(robot, 1.0)
        await asyncio.sleep(10 * PERIOD)
        (seed,) = await act(robot)
        played = len(sim.steps)

    assert seed["meta"]["tick"] >= 5
    assert played >= seed["meta"]["tick"]
    assert set(map(tuple, sim.steps)) == {(1.0,)}


async def test_max_ticks_counts_every_tick_as_the_episodes_time() -> None:
    sim = Sim()

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset(max_ticks=5)
        await act(robot, 1.0)
        await asyncio.sleep(15 * PERIOD)
        (seed,) = await act(robot)
        result = await endpoint.result()

    assert sim.steps == [[1.0]] * 5
    assert (seed["meta"]["tick"], seed["terminated"]) == (5, True)
    assert (result["max_ticks"], result["ended_by"]) == (5, "max_ticks")


async def test_an_ended_slot_stops_stepping_while_it_holds() -> None:
    sim = Sim(terminal_at=4)

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        await act(robot, 1.0)
        await asyncio.sleep(15 * PERIOD)

    assert sim.steps == [[1.0]] * 4


async def test_a_retry_stops_the_clock_until_the_next_action_and_a_result_stops_it() -> None:
    sim = Sim()

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        await act(robot, 1.0)
        await asyncio.sleep(5 * PERIOD)
        await endpoint.retry()
        await asyncio.sleep(10 * PERIOD)
        after_retry = len(sim.steps)
        seen = await act(robot, 2.0)
        await asyncio.sleep(5 * PERIOD)
        await endpoint.result()
        released = len(sim.steps)
        await asyncio.sleep(10 * PERIOD)

    assert after_retry == 0  # the retry's reset cleared the sim's steps; none played since
    assert sim.steps[0] == [2.0]
    assert ticks(seen)[1] > ticks(seen)[0]
    assert len(sim.steps) == released


async def test_a_slow_sim_falls_behind_and_never_bursts_to_catch_up(
    capsys: pytest.CaptureFixture[str],
) -> None:
    sim = Sim(step_s=2 * PERIOD)

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        await act(robot, 1.0)
        await asyncio.sleep(20 * PERIOD)

    gaps = np.diff(sim.times)
    assert len(gaps) >= 3
    assert gaps.min() >= 2 * PERIOD * 0.9
    assert capsys.readouterr().out.count("real-time sim is slower than its control_rate") == 1


async def test_a_batch_slot_that_has_not_acted_plays_the_hold_action() -> None:
    sim = Sim(num_envs=2)

    async with serving(sim) as (endpoint, robot):
        tokens = [(await endpoint.reset())["token"] for _ in range(2)]
        agent = await RobotClient.connect(robot, token=tokens[0])
        try:
            await agent.get_observation()
            await agent.send_action([1.0])
            await agent.get_observation()
            await asyncio.sleep(5 * PERIOD)
        finally:
            await agent.close()

    assert set(map(tuple, sim.steps)) == {(1.0, 0.0)}
    assert len(sim.steps) >= 3


async def test_a_zero_latency_bridge_sends_no_tick_and_publishes_no_flag() -> None:
    sim = Frozen()

    async with serving(sim) as (endpoint, robot):
        await endpoint.reset()
        contract = await endpoint.contract()
        seen = await act(robot, 1.0)
        await asyncio.sleep(10 * PERIOD)

    assert "real_time" not in contract
    assert ["meta" in obs for obs in seen] == [False, False]
    assert sim.steps == [[1.0]]


async def test_the_flag_is_published_and_reaches_a_spawned_sim() -> None:
    declared = Reach()
    declared.real_time = True
    state = _bridge_init_kwargs(declared)[HUD_STATE]
    spawned = Reach()
    _apply_declaration_state(spawned, state)

    async with serving(Sim()) as (endpoint, _):
        contract = await endpoint.contract()

    assert state == {"real_time": True}
    assert spawned.real_time is True
    assert HUD_STATE not in _bridge_init_kwargs(Reach())
    assert contract["real_time"] is True


def test_attach_gym_passes_the_flag_to_the_bridge_and_not_to_the_task() -> None:
    command = gym_command("CartPole-v1", real_time=True)
    flag = command.index("--real-time")
    bridge = GymBridge("CartPole-v1", real_time=json.loads(command[flag + 1]))

    assert bridge.real_time is True
    assert "real_time" not in bridge._defaults  # noqa: SLF001
    assert GymBridge("CartPole-v1").real_time is False


async def think() -> None:
    await asyncio.sleep(0.5)


@pytest.mark.parametrize("history", [(0,), (-2, -1, 0)])
async def test_move_shows_the_final_frame_when_the_sim_ended_while_thinking(
    history: tuple[int, ...],
) -> None:
    sim = StubSim(contract=contract("joint_pos", [-4.0] * 2, [4.0] * 2, ["slot", "tick"]))
    sim.real_time = True
    control = DirectControl(
        ContractEmbodiment(sim.contract, max_speed=SPEED), settings={"frame_history": history}
    )
    agent = ScriptedLLM(move({"t": 0.1}), think, move({"t": 0.1}))

    async with arm_env(sim, control) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    first, last = agent.bodies()
    assert first["steps"] == 1
    assert (last["status"], last["steps"]) == ("ended", 0)
    # The move saw tick 1. The bridge held for ticks 2 and 3, then reconnected at 3.
    frames = pictures(agent.results[-1])
    assert frames[-1][0] == "camera image, now:"
    np.testing.assert_array_equal(frames[-1][1], sim.get_observation()[0]["observation/image"][0])
    if len(history) > 1:
        assert [caption for caption, _ in frames[:-1]] == ["camera image at -0.20 s:"]
        np.testing.assert_array_equal(frames[0][1], pictures(agent.results[0])[-1][1])


async def test_an_observed_keyframe_keeps_its_own_image_across_a_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sim = StubSim(contract=contract("joint_pos", [-4.0] * 2, [4.0] * 2, ["slot", "tick"]))
    control = DirectControl(
        ContractEmbodiment(sim.contract, max_speed=SPEED),
        settings={"frame_history": (-2, -1, 0), "observe": True},
    )
    # Play three rows at ticks 1, 2 and 4 without depending on wall clock timing.
    read = RobotClient.get_observation

    async def with_hold(client: RobotClient, *, privileged: bool = False) -> dict[str, Any]:
        obs = await read(client, privileged=privileged)
        obs["meta"] = {"tick": (0, 1, 2, 4)[sim.tick]}
        return obs

    monkeypatch.setattr(RobotClient, "get_observation", with_hold)
    agent = ScriptedLLM(move({"t": 0.1, "observe": True}, {"t": 0.3}))
    async with arm_env(sim, control) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    frames = pictures(agent.results[0])
    assert [caption for caption, _ in frames] == [
        "camera image at t=0.10 s of this call:",
        "camera image at -0.20 s:",
        "camera image, now:",
    ]
    assert [image[0, 0, 0] for _, image in frames] == [1, 2, 3]


@pytest.mark.parametrize("rate", [15, 100])
async def test_a_direct_control_move_plays_every_row_with_no_hold_inside_it(rate: int) -> None:
    names = ["j1", "j2", "j3", "gripper"]
    sim = Arm(contract("joint_pos", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names, rate=rate))
    sim.real_time = True
    control = DirectControl(ContractEmbodiment(sim.contract, gripper=(0.0, 1.0), max_speed=SPEED))
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        think,
        move({"t": 1.0, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, control) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    # Each move's rows on the sim clock: a hold inside a move would leave a gap between two.
    sim_ticks = [round(tick.time_s * rate) for tick in control.recording.ticks]
    first, second = sim_ticks[:rate], sim_ticks[rate:]
    holds_inside = sum(
        b - a - 1 for move_ticks in (first, second) for a, b in itertools.pairwise(move_ticks)
    )

    assert REAL_TIME in agent.descriptions["move"]
    assert [body["steps"] for body in agent.bodies()] == [rate, rate]
    assert holds_inside == 0, f"{holds_inside} hold ticks inside 2 moves of {rate} rows"
    # While the model thought, the sim held the first move's last row.
    assert second[0] - first[-1] - 1 >= 0.5 * rate * 0.8
    held = sim.actions[first[-1] : second[0] - 1]
    assert all(np.array_equal(row, sim.actions[first[-1] - 1]) for row in held)


async def test_the_trace_keeps_sim_time_while_the_model_thinks(tmp_path: Path) -> None:
    cube = cube_contract("joint_abs")
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(cube))
    sim = GymBridge(lambda: CubeSim(reference="joint_abs"), contract=path, real_time=True)
    control = DirectControl(cube_embodiment("joint_abs"))
    agent = ScriptedLLM(
        move({"t": 1.0, "arm": {"j1": 20}}),
        think,
        move({"t": 1.0, "arm": {"j1": -20}}),
    )

    async with arm_env(sim, control) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))

    rate = cube["control_rate"]
    last_played = round(control.recording.ticks[-1].time_s * rate)
    observations, segments = recorded(trace)
    trace_ticks = [obs["tick"] for obs in observations]
    starts = [datetime.fromisoformat(obs["started_at"]) for obs in observations]

    # The opening scene at 0, then each played tick at its sim tick, a gap where the model thought.
    assert trace_ticks[0] == 0
    assert trace_ticks[-1] == last_played
    assert max(np.diff(trace_ticks)) >= 0.5 * rate * 0.8
    assert (starts[-1] - starts[0]).total_seconds() == pytest.approx(last_played / rate, abs=1e-3)
    # The video spans the same sim time: the gap repeats the last frame seen before it.
    assert frames_in(segments) == {
        "observation/front": last_played + 1,
        "observation/wrist": last_played + 1,
    }
