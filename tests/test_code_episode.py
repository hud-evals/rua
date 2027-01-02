"""A Code Control episode from reset to result: one trace from reset, a grade from the recording,
and nothing that acts on the robot after ``done``."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from hud.capabilities.ssh import SSHClient

from tests.conftest import ROBOT_STEP_SCHEMA, steps

from .code_rig import CodeWorld, cell, code_env, replies
from .cube_sim import LIFT_TASK, RATE

if TYPE_CHECKING:
    from pathlib import Path

DOWN = {"roll": 180, "pitch": 0, "yaw": 0}
LIFT = f"""
import rua
from rua import connect
robot = connect()
robot.move([{{'t': 3.0, 'arm': {{'x': 0.35, 'y': 0.0, 'z': 0.15, **{DOWN!r}}}, 'gripper': 0.0}}])
robot.move([{{'t': 2.0, 'arm': {{'z': 0.02}}}}])
robot.move([{{'t': 1.0, 'gripper': 1.0}}])
robot.move([{{'t': 2.0, 'arm': {{'z': 0.12}}}}])
"""
SLOW = [{"t": 60.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}}]


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


async def test_a_shell_only_episode_is_traced_from_reset_and_graded_from_its_recording(
    world: CodeWorld, tmp_path: Path
) -> None:
    printed: list[str] = []

    async def shell() -> None:
        assert world.control is not None and world.control._workspace is not None  # noqa: SLF001
        client = await SSHClient.connect(world.control._workspace.capability("shell"))  # noqa: SLF001
        await client.run(f"cat > lift.py <<'PY'\n{LIFT}PY", check=True)
        shown = "show(robot.observe().cameras['front'], 'after the lift')"
        commands = ("python lift.py", f'rua cell -c "{shown}"')
        printed.extend([(await client.run(command, check=False)).stdout for command in commands])

    async with code_env(world, tmp_path, task=LIFT_TASK) as run:
        agent, trace = await run(shell)

    assert agent.results == []
    assert printed[1].splitlines()[-1] == "image images/001.png: after the lift"
    assert trace.reward == 1.0
    assert world.control is not None
    ticks = len(world.control.recording.ticks)
    assert ticks == 45 + 30 + 15 + 30
    robot = steps(trace.trace_id, schema=ROBOT_STEP_SCHEMA)
    observed = {p["t"] for p in robot if p["source"] == "observation" and p.get("state")}
    assert observed == {k * 1_000_000 // RATE for k in range(ticks + 1)}
    moves = [p for p in robot if p["source"] == "inference"]
    assert [(p["status"], p["t0"], p["t1"]) for p in moves] == [
        ("completed", 0, 3_066_666),
        ("completed", 3_066_666, 5_066_666),
        ("completed", 5_066_666, 6_066_666),
        ("completed", 6_066_666, 8_066_666),
    ]
    [image] = [p for p in robot if p.get("images")]
    assert list(image["images"]) == ["images/001.png"]
    assert image["t"] == ticks * 1_000_000 // RATE


async def test_after_done_no_process_moves_the_robot(world: CodeWorld, tmp_path: Path) -> None:
    mover = (
        "import threading\n"
        "outcome = []\n"
        "def go():\n"
        "    try:\n"
        f"        outcome.append(robot.move({SLOW!r}).status)\n"
        "    except robot.MoveError as error:\n"
        "        outcome.append(type(error).__name__)\n"
        "threading.Thread(target=go).start()"
    )
    after = (
        "import subprocess, sys, time\n"
        "first = robot.observe().step\n"
        f"script = {f'import rua; rua.connect().move({SLOW!r})'!r}\n"
        "failed = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)\n"
        "time.sleep(0.5)\n"
        "print(outcome, first, robot.observe().step)\n"
        "failed.stderr.strip().splitlines()[-1]"
    )
    async with code_env(world, tmp_path, settings={"max_call_s": 60.0}) as run:
        agent, _ = await run(
            cell(mover),
            lambda: asyncio.sleep(1.5),
            ("done", {"reason": "finished"}),
            cell(after),
        )

    printed, last = replies(agent)[-1].text.splitlines()
    outcome, first, second = printed.rsplit(" ", 2)
    assert outcome == "['EpisodeOver']"
    assert 0 < int(first) < SLOW[0]["t"] * RATE
    assert int(second) == int(first)
    assert int(first) <= len(world.actions) <= int(first) + 1
    assert last == "Out: 'robot.Refused: you already called done. No more moves are accepted.'"
