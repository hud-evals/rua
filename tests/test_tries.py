"""Tries: ``reset`` grades the try in progress and starts the next from the start.

Each case is a whole rollout on the cube sim. The sim's own state shows it is back where the
episode began, and the episode's grade is the last try's, never the best one's.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from rua.code.agent import overview as code_overview
from rua.code.settings import read_code_settings
from rua.direct import read_settings
from rua.direct.agent import overview as direct_overview

from .code_rig import CodeWorld, cell, code_env
from .cube_sim import LIFT_TASK, cube_embodiment
from .rig import World, drive
from .sims import StubSim, move

if TYPE_CHECKING:
    from pathlib import Path

DOWN = {"roll": 180, "pitch": 0, "yaw": 0}
LIFT = [
    move({"t": 3.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}, "gripper": 0.0}),
    move({"t": 2.0, "arm": {"z": 0.02}}),
    move({"t": 1.0, "gripper": 1.0}),
    move({"t": 2.0, "arm": {"z": 0.12}}),
]
LIFT_CELL = (
    "robot.move([{'t': 3.0, 'arm': {'x': 0.35, 'y': 0.0, 'z': 0.15, "
    "'roll': 180, 'pitch': 0, 'yaw': 0}, 'gripper': 0.0}])\n"
    "robot.move([{'t': 2.0, 'arm': {'z': 0.02}}])\n"
    "robot.move([{'t': 1.0, 'gripper': 1.0}])\n"
    "robot.move([{'t': 2.0, 'arm': {'z': 0.12}}])"
)
RESET = ("reset", {})


def tries(n: int, **more: Any) -> dict[str, Any]:
    return read_settings({"rotation": "euler", "tries": n, **more})


def graded(text: str) -> dict[str, Any]:
    return json.loads(text.splitlines()[0])


async def test_one_try_serves_no_reset_tool(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(world, tmp_path)

    assert "reset" not in agent.tools
    assert world.control is not None
    assert world.control.result_extra() == {}


async def test_the_tool_says_how_many_tries_and_which_score_counts(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, settings=tries(4))

    assert agent.tools == {"move", "done", "reset"}
    text = agent.descriptions["reset"]
    assert "4 tries" in text
    assert "final score is the score of the try in progress" in text


def test_the_overviews_name_the_tries_only_when_there_are_several() -> None:
    spec = cube_embodiment().spec()
    one, four = read_settings({"tries": 1}), read_settings({"tries": 4})
    code_one, code_four = read_code_settings({"tries": 1}), read_code_settings({"tries": 4})

    assert "`reset`" not in direct_overview(one, spec, max_turns=10)
    assert "You get 4 tries." in direct_overview(four, spec, max_turns=10)
    assert "`reset`" not in code_overview(code_one, spec)
    assert "The kernel, its variables and its files stay." in code_overview(code_four, spec)


async def test_each_try_is_graded_and_the_last_one_is_the_episode_grade(
    world: World, tmp_path: Path
) -> None:
    start: dict[str, np.ndarray] = {}

    def remember() -> None:
        assert world.env is not None
        start["state"], start["cube"] = world.env.state().copy(), world.env.cube.copy()

    after_reset: dict[str, np.ndarray] = {}

    def look() -> None:
        assert world.env is not None
        after_reset["state"], after_reset["cube"] = world.env.state().copy(), world.env.cube.copy()

    agent, trace = await drive(
        world,
        tmp_path,
        remember,
        *LIFT,
        RESET,
        look,
        move({"t": 1.0, "arm": {"z": 0.2}}),
        RESET,
        move({"t": 1.0, "arm": {"z": 0.15}}),
        settings=tries(2),
        task=LIFT_TASK,
    )

    first, last = (graded(text) for text in agent.replies()[4:7:2])
    assert (first["try"], first["score"], first["tries_left"]) == (1, 1.0, 1)
    assert first["success"] is True
    assert first["parts"]["arm"]["pose"]["z"] == pytest.approx(0.12)
    assert agent.images()[4] == 2  # the reset scene, from each camera
    assert np.abs(after_reset["state"] - start["state"]).max() < 1e-6
    assert np.abs(after_reset["cube"] - start["cube"]).max() < 1e-6
    assert (last["try"], last["score"], last["tries_left"]) == (2, 0.0, 0)
    assert "last try" in last["reason"]
    refused = graded(agent.replies()[7])
    assert refused["status"] == "refused"
    assert "last try" in refused["reason"]
    assert trace.reward == 0.0
    assert world.control is not None
    assert world.control.result_extra() == {"tries": 2, "try_scores": [1.0, 0.0]}


async def test_the_sim_grades_a_try_when_no_task_is_given(world: World, tmp_path: Path) -> None:
    agent, trace = await drive(world, tmp_path, RESET, RESET, RESET, settings=tries(3))

    scores = [(body["try"], body["tries_left"]) for body in map(graded, agent.replies())]
    assert scores == [(1, 2), (2, 1), (3, 0)]
    assert trace.reward == 0.0


async def test_reset_after_done_is_refused(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world, tmp_path, ("done", {"reason": "finished"}), RESET, settings=tries(3)
    )

    refused = graded(agent.replies()[1])
    assert refused["status"] == "refused"
    assert "already called done" in refused["reason"]
    assert world.control is not None
    assert world.control.tries.grades == []


async def test_a_perturbed_retry_passes_the_try_number_to_the_sim_reset() -> None:
    sim = StubSim()
    resets: list[dict[str, Any]] = []
    reset = sim.reset

    def remembering(**task_args: Any) -> str:
        resets.append(task_args)
        return reset(**task_args)

    sim.reset = remembering  # type: ignore[method-assign]
    await sim.start()
    try:
        claimed = await sim._claim_episode(goal="lift")  # noqa: SLF001
        await sim._retry_episode(claimed["token"], perturb=2)  # noqa: SLF001
        await sim._retry_episode(claimed["token"])  # noqa: SLF001
    finally:
        await sim.stop()

    assert resets == [{"goal": "lift"}, {"goal": "lift", "perturb": 2}, {"goal": "lift"}]


async def test_a_batch_cannot_retry_one_slot() -> None:
    sim = StubSim(num_envs=2)
    await sim.start()
    try:
        claimed = await sim._claim_episode()  # noqa: SLF001
        with pytest.raises(ValueError, match="single-env bridge"):
            await sim._retry_episode(claimed["token"])  # noqa: SLF001
    finally:
        await sim.stop()


async def test_code_control_keeps_the_kernel_across_tries_and_stops_after_the_last(
    tmp_path: Path,
) -> None:
    world = CodeWorld()
    start: dict[str, np.ndarray] = {}

    def remember() -> None:
        start["state"], start["cube"] = world.state, world.cube

    settings = {"tries": 2, "step": True}
    async with code_env(world, tmp_path, settings=settings, task=LIFT_TASK) as run:
        agent, trace = await run(
            remember,
            cell("plan = 'lift'\n" + LIFT_CELL),
            RESET,
            lambda: start.update(reset=world.state, reset_cube=world.cube),
            cell("print(plan)"),
            RESET,
            cell(
                "try:\n    robot.step({'arm': {'z': 0.2}})\n"
                "except robot.Refused as refused:\n    print(refused)"
            ),
        )

    texts = ["\n".join(b.text for b in r.content if b.type == "text") for r in agent.results]
    first, second = graded(texts[1]), graded(texts[3])
    assert (first["score"], first["tries_left"]) == (1.0, 1)
    assert np.abs(start["reset"] - start["state"]).max() < 1e-6
    assert np.abs(start["reset_cube"] - start["cube"]).max() < 1e-6
    assert texts[2].startswith("lift")
    assert (second["score"], second["tries_left"]) == (0.0, 0)
    assert "last try" in texts[4]
    assert trace.reward == 0.0
    assert world.results[-1]["try_scores"] == [1.0, 0.0]
