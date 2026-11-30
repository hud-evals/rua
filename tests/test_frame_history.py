"""The frames a reply carries: which ticks they come from and how they are labelled."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from rua.embodiments.yam import YamEmbodiment
from rua.embodiments.yam_sim import yam_contract
from rua.environment import DirectControl
from rua.environment.control import Settings

from .sims import move
from .yam_rig import World, drive, pictures

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.yam

SWEEP = move({"t": 2.0, "arm": {"j1": 20}})
JOINTS = {"reference": "joint_abs"}
MOTION = Settings.from_env({"RUA_DC_FRAME_HISTORY": "-14,-7,0"})


def captions(result: object) -> list[str]:
    return [caption for caption, _ in pictures(result)]


async def test_by_default_a_reply_carries_each_camera_now_and_nothing_older(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, SWEEP, **JOINTS)

    assert captions(agent.results[0]) == ["camera front, now:", "camera wrist, now:"]
    front = next(image for caption, image in pictures(agent.results[0]) if "front" in caption)
    assert world.env is not None
    np.testing.assert_array_equal(front, world.env.frames[-1])


async def test_motion_frames_read_minus_point_nine_three_minus_point_four_seven_and_now(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, SWEEP, settings=MOTION, **JOINTS)

    assert captions(agent.results[0]) == [
        "camera front at -0.93 s:",
        "camera wrist at -0.93 s:",
        "camera front at -0.47 s:",
        "camera wrist at -0.47 s:",
        "camera front, now:",
        "camera wrist, now:",
    ]


async def test_motion_frames_are_the_ones_recorded_fourteen_and_seven_ticks_back(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, SWEEP, settings=MOTION, **JOINTS)

    fronts = [image for caption, image in pictures(agent.results[0]) if "front" in caption]
    assert world.env is not None
    now = world.env.frames[-1]
    for image, back in zip(fronts, (14, 7, 0), strict=True):
        np.testing.assert_array_equal(image, world.env.frames[-1 - back])
    assert not np.array_equal(fronts[0], now)  # the arm moved in between


async def test_frame_unit_seconds_rounds_each_offset_to_the_nearest_tick(
    world: World, tmp_path: Path
) -> None:
    settings = Settings(frame_unit="seconds", frame_history=(-1.0, -0.5, 0.0))

    agent, _ = await drive(world, tmp_path, SWEEP, settings=settings, **JOINTS)

    fronts = [(c, i) for c, i in pictures(agent.results[0]) if "front" in c]
    assert [caption for caption, _ in fronts] == [
        "camera front at -1.00 s:",
        "camera front at -0.53 s:",
        "camera front, now:",
    ]
    assert world.env is not None
    for (_, image), back in zip(fronts, (15, 8, 0), strict=True):
        np.testing.assert_array_equal(image, world.env.frames[-1 - back])


async def test_a_young_episode_shows_each_tick_once_labelled_with_its_true_age(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world, tmp_path, move({"t": 0.33, "arm": {"j1": 5}}), settings=MOTION, **JOINTS
    )

    fronts = [(c, i) for c, i in pictures(agent.results[0]) if "front" in c]
    assert [caption for caption, _ in fronts] == [
        "camera front at -0.33 s:",
        "camera front, now:",
    ]
    assert world.env is not None
    np.testing.assert_array_equal(fronts[0][1], world.env.frames[-6])


@pytest.mark.parametrize("settings", [Settings(), MOTION], ids=["now", "motion"])
async def test_every_kind_of_reply_carries_the_settings_image_count_once_the_episode_is_old(
    world: World, tmp_path: Path, settings: Settings
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.0, "arm": {"j1": 10}}),
        move({"t": 1.0, "arm": {"j1": 10}}, {"t": 1.0, "arm": {"j1": 5}}),
        move({"t": 0.2, "arm": {"j1": -60}}),
        move({"t": 12.0, "arm": {"j1": -20}}),
        settings=settings,
        **JOINTS,
    )

    assert [body["status"] for body in agent.bodies()] == [
        "completed",
        "refused",
        "vetoed",
        "cut_short",
    ]
    assert agent.images() == [settings.images_per_reply(2)] * 4


async def test_with_motion_frames_a_refusal_before_any_move_shows_each_camera_once(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.0, "arm": {"j1": 10}}, {"t": 1.0}),
        settings=MOTION,
        **JOINTS,
    )

    assert agent.bodies()[0]["status"] == "refused"
    assert captions(agent.results[0]) == ["camera front, now:", "camera wrist, now:"]


async def test_two_offsets_that_round_to_one_tick_are_an_error() -> None:
    settings = Settings(frame_unit="seconds", frame_history=(-0.04, -0.02, 0.0))
    robot = SimpleNamespace(params={"contract": yam_contract()})

    with pytest.raises(ValueError, match="own tick"):
        await DirectControl(YamEmbodiment(), settings=settings).start(robot)  # type: ignore[arg-type]
