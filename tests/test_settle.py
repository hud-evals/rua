"""The optional hold after a call's last setpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from rua.direct import read_settings

from .rig import World, drive
from .sims import move

if TYPE_CHECKING:
    from pathlib import Path

NUDGE = move({"t": 1.0, "arm": {"j1": 20}})
SETTLE = read_settings(dict(settle=True))
JOINTS = {"reference": "joint_abs"}


async def test_with_settle_off_the_call_returns_right_after_the_last_setpoint(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, NUDGE, **JOINTS)

    (body,) = agent.bodies()
    assert (body["status"], body["steps"], body["elapsed_s"]) == ("completed", 15, 1.0)
    assert len(world.actions) == 15
    assert "settle" not in body


async def test_settle_holds_the_final_row_until_the_arm_arrives(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, NUDGE, settings=SETTLE, **JOINTS)

    (body,) = agent.bodies()
    assert body["settle"] == "arrived"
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
        move({"t": 2.0, "arm": {"x": 0.3, "y": 0.0, "z": 0.12, "roll": 180}}),
        move({"t": 2.0, "arm": {"z": 0.0}}),
        settings=SETTLE,
    )

    _, pressed = agent.bodies()
    assert pressed["settle"] == "short"
    assert len(world.actions) < 150


async def test_settle_gives_up_after_three_seconds_on_an_arm_that_never_rests(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, NUDGE, settings=SETTLE, drift=2e-3, **JOINTS)

    (body,) = agent.bodies()
    assert body["settle"] == "timeout"
    assert len(world.actions) == 15 + 45


async def test_the_hold_counts_toward_the_call_cap(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 9.5, "arm": {"j1": 60}}),
        settings=SETTLE,
        drift=2e-3,
        **JOINTS,
    )

    (body,) = agent.bodies()
    assert (body["status"], body["steps"], body["elapsed_s"]) == ("cut_short", 150, 10.0)
    assert "settle" not in body
