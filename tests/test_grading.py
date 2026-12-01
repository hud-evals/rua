"""Grading a direct-control episode from its recording, outside the sim.

The cube's position is the sim's hidden state. An agent never sees it, and the grade reads it
from the ticks that ``DirectControl`` recorded as the episode was played.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hud import Task as HudTask
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.embodiments.yam import YamEmbodiment
from rua.embodiments.yam_sim import LIFT_TASK
from rua.environment import DirectControl
from rua.environment.control import Measure, Recording, Settings, Task, Tick, grade

from .sims import ScriptedLLM, arm_env, move, yam_sim
from .yam_rig import World, drive

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.yam

CUBE = "privileged/cube_pos"
DOWN = {"roll": 180, "pitch": 0, "yaw": 0}


def lift(height: float = 0.12) -> list[tuple[str, dict[str, Any]]]:
    """Grasp the cube where it starts, then raise the hand to ``height``."""
    return [
        move({"t": 3.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}, "gripper": 0.0}),
        move({"t": 2.0, "arm": {"z": 0.02}}),
        move({"t": 1.0, "gripper": 1.0}),
        move({"t": 2.0, "arm": {"z": height}}),
    ]


def played(agent: ScriptedLLM) -> int:
    return sum(body["steps"] for body in agent.bodies())


def ticks_of(world: World) -> list[Tick]:
    assert world.control is not None
    return world.control.recording.ticks


def cube_height(tick: Tick) -> float:
    return float(tick.privileged[CUBE][2])


async def test_a_lifted_cube_is_a_success(world: World, tmp_path: Path) -> None:
    agent, trace = await drive(world, tmp_path, *lift(), task=LIFT_TASK)

    assert world.control is not None
    ticks = ticks_of(world)
    assert cube_height(ticks[-1]) - cube_height(ticks[0]) >= 0.05
    graded = grade(LIFT_TASK, world.control.recording)
    assert (graded["score"], graded["success"]) == (1.0, True)
    assert graded["measure"] == {
        "feature": CUBE,
        "index": 2,
        "value": pytest.approx(cube_height(ticks[-1]) - cube_height(ticks[0])),
        "bar": 0.05,
        "unit": "m",
    }
    assert trace.reward == 1.0
    assert played(agent) == len(ticks)


async def test_a_held_cube_rises_with_the_hand_and_does_not_creep(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, *lift(0.07), move({"t": 4.0, "arm": {"z": 0.07}}))

    ticks = ticks_of(world)
    _, grasped, _, _, held = (body["parts"]["arm"]["pose"]["z"] for body in agent.bodies())
    assert cube_height(ticks[-1]) - cube_height(ticks[0]) == pytest.approx(held - grasped, abs=2e-3)


async def test_a_cube_left_on_the_table_is_a_failure(world: World, tmp_path: Path) -> None:
    _, trace = await drive(world, tmp_path, move({"t": 1.0, "arm": {"z": 0.15}}), task=LIFT_TASK)

    assert world.control is not None
    graded = grade(LIFT_TASK, world.control.recording)
    assert (graded["score"], graded["success"]) == (0.0, False)
    assert graded["measure"]["value"] < 0.05
    assert trace.reward == 0.0


async def test_a_cube_lifted_then_dropped_is_a_failure(world: World, tmp_path: Path) -> None:
    _, trace = await drive(
        world,
        tmp_path,
        *lift(),
        move({"t": 1.0, "gripper": 0.0}),
        move({"t": 2.0, "arm": {"z": 0.08}}),
        task=LIFT_TASK,
    )

    ticks = ticks_of(world)
    assert max(map(cube_height, ticks)) - cube_height(ticks[0]) >= 0.05
    assert cube_height(ticks[-1]) - cube_height(ticks[0]) < 0.05
    assert trace.reward == 0.0


async def test_the_hidden_state_stays_out_of_what_the_agent_reads(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world, tmp_path, *lift(), settings=Settings(hindsight=True), task=LIFT_TASK
    )

    seen = "\n".join([*agent.replies(), *agent.descriptions.values()])
    assert not re.search(r"cube|privileged", seen, re.I)
    for tick in ticks_of(world):
        assert set(tick.privileged) == {CUBE}
        assert CUBE not in tick.state
        assert set(tick.state) == {"observation/state"}


async def test_a_vetoed_call_adds_no_tick(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(world, tmp_path, move({"t": 0.1, "arm": {"x": 0.5}}), task=LIFT_TASK)

    assert agent.bodies()[0]["status"] == "vetoed"
    assert ticks_of(world) == []


async def test_a_tick_is_stamped_with_the_time_it_ended(world: World, tmp_path: Path) -> None:
    await drive(world, tmp_path, move({"t": 1.0, "arm": {"z": 0.15}}), task=LIFT_TASK)

    times = [tick.time_s for tick in ticks_of(world)]
    assert times == pytest.approx([(i + 1) / 15 for i in range(15)])


async def test_done_and_hindsight_land_in_the_recording(world: World, tmp_path: Path) -> None:
    await drive(
        world,
        tmp_path,
        move({"t": 1.0, "arm": {"z": 0.15}}),
        ("hindsight", {"difficult": "the grasp", "did_not_work": "a fast descent"}),
        ("done", {"reason": "the cube is lifted"}),
        settings=Settings(hindsight=True),
        task=LIFT_TASK,
    )

    assert world.control is not None
    recording = world.control.recording
    assert recording.done_reason == "the cube is lifted"
    assert recording.hindsight is not None
    assert "the grasp" in recording.hindsight
    assert "a fast descent" in recording.hindsight
    graded = grade(LIFT_TASK, recording)
    assert graded["done_reason"] == "the cube is lifted"
    assert graded["hindsight"] == recording.hindsight
    assert graded["success"] is False


async def test_a_new_episode_starts_with_an_empty_recording(tmp_path: Path) -> None:
    control = DirectControl(YamEmbodiment())
    first, second = ScriptedLLM(move({"t": 1.0, "arm": {"z": 0.15}})), ScriptedLLM()
    sizes = []
    async with arm_env(yam_sim(tmp_path), control, LIFT_TASK) as env:
        for agent in (first, second):
            await rollout(HudTask(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
            sizes.append(len(control.recording.ticks))

    assert sizes == [15, 0]
    assert control.recording.done_reason is None


async def test_the_first_tick_shows_where_reset_put_the_cube(world: World, tmp_path: Path) -> None:
    await drive(
        world,
        tmp_path,
        move({"t": 0.5, "arm": {"z": 0.15}}),
        task=LIFT_TASK,
        cube_xy=[0.3, 0.1],
    )

    first = ticks_of(world)[0].privileged[CUBE]
    assert first[:2] == pytest.approx([0.3, 0.1], abs=1e-2)


def test_grading_reads_the_recording_and_nothing_else() -> None:
    task = Task(
        "be done",
        lambda recording: Measure("done", 0, float(recording.done_reason == "finished"), 1.0, "1"),
    )

    assert grade(task, Recording())["score"] == 0.0
    assert grade(task, Recording(done_reason="finished"))["score"] == 1.0


def test_a_success_is_exactly_the_measure_reaching_its_bar() -> None:
    def recording(height: float) -> Recording:
        cube = [np.zeros(3), np.array([0.0, 0.0, height])]
        return Recording([Tick(i / 15, {}, {CUBE: position}) for i, position in enumerate(cube)])

    assert grade(LIFT_TASK, recording(0.05))["success"] is True
    assert grade(LIFT_TASK, recording(0.0499))["success"] is False


def test_an_empty_recording_does_not_lift_the_cube() -> None:
    assert grade(LIFT_TASK, Recording()) == {
        "score": 0.0,
        "success": False,
        "measure": None,
        "done_reason": None,
        "hindsight": None,
    }


def test_grading_ten_thousand_ticks_takes_milliseconds() -> None:
    ticks = [
        Tick(i / 15, {}, {CUBE: np.array([0.0, 0.0, i * 1e-5], dtype=np.float32)})
        for i in range(10_000)
    ]
    recording = Recording(ticks)

    began = time.perf_counter()
    graded = grade(LIFT_TASK, recording)

    assert time.perf_counter() - began < 0.01
    assert graded["success"] is True
