"""The optional hold after a call's last setpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from rua.environment.control import Settings

from .sims import move
from .yam_rig import World, drive

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.yam

NUDGE = move("move_joints", {"t": 1.0, "joint1": 20})
SETTLE = Settings(settle=True)


async def test_with_settle_off_the_call_returns_right_after_the_last_setpoint(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, NUDGE)

    (reply,) = agent.replies()
    assert reply.startswith("Played 15 steps (1.0 s).")
    assert len(world.actions) == 15
    assert "At the target" not in reply
    assert "Stopped short" not in reply
    assert "Settle timed out" not in reply


async def test_settle_holds_the_final_row_until_the_arm_arrives(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, NUDGE, settings=SETTLE)

    (reply,) = agent.replies()
    assert reply.splitlines()[1] == "At the target."
    assert 15 < len(world.actions) < 150
    held = np.array(world.actions[15:])
    np.testing.assert_array_equal(held, np.tile(world.actions[14], (len(held), 1)))


async def test_settle_reports_an_arm_that_rests_short_of_the_target(
    world: World, tmp_path: Path
) -> None:
    # The hand cannot go through the floor, so it stops a few millimetres above it.
    agent, _ = await drive(
        world,
        tmp_path,
        move("move_to", {"t": 2.0, "x": 0.3, "y": 0.0, "z": 0.12, "roll": 180}),
        move("move_to", {"t": 2.0, "z": 0.0}),
        settings=SETTLE,
    )

    _, pressed = agent.replies()
    assert pressed.splitlines()[1] == "Stopped short; the arm is at rest."
    assert len(world.actions) < 150


async def test_settle_gives_up_after_three_seconds_on_an_arm_that_never_rests(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, NUDGE, settings=SETTLE, drift=2e-3)

    (reply,) = agent.replies()
    assert reply.splitlines()[1] == "Settle timed out."
    assert len(world.actions) == 15 + 45


async def test_the_hold_counts_toward_the_call_cap(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world, tmp_path, move("move_joints", {"t": 9.5, "joint1": 60}), settings=SETTLE
    )

    (reply,) = agent.replies()
    assert reply.startswith("Played 150 steps (10.0 s).")
    assert "Cut short at 10.0 s." in reply
    assert "At the target" not in reply
