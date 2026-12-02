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
from rua.environment.control.reply import REPLY_IMAGE_BUDGET

from .sims import move
from .yam_rig import World, drive, pictures

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.yam

SWEEP = move({"t": 2.0, "arm": {"j1": 20}})
JOINTS = {"reference": "joint_abs"}
MOTION = Settings.from_env({"RUA_DC_FRAME_HISTORY": "-14,-7,0"})
OBSERVE = Settings.from_env({"RUA_DC_OBSERVE": "1"})
WATCHED = move(
    {"t": 1.0, "arm": {"j1": 10}, "observe": True},
    {"t": 2.0, "arm": {"j1": 20}, "observe": True},
    {"t": 3.0, "arm": {"j1": 10}, "observe": True},
)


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


def front_captions(result: object) -> list[str]:
    return [caption for caption in captions(result) if "front" in caption]


async def test_each_observed_keyframe_shows_every_camera_at_its_t(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, WATCHED, settings=OBSERVE, **JOINTS)

    (result,) = agent.results
    assert captions(result) == [
        "camera front at t=1.00 s of this call:",
        "camera wrist at t=1.00 s of this call:",
        "camera front at t=2.00 s of this call:",
        "camera wrist at t=2.00 s of this call:",
        "camera front at t=3.00 s of this call, now:",
        "camera wrist at t=3.00 s of this call, now:",
    ]
    fronts = [image for caption, image in pictures(result) if "front" in caption]
    assert world.env is not None
    for image, tick in zip(fronts, (15, 30, 45), strict=True):
        assert jpeg_distance(image, world.env.frames[-1 - (45 - tick)]) < 2
    assert jpeg_distance(fronts[0], fronts[1]) > 2  # the arm moved in between
    assert "observed" not in agent.bodies()[0]


async def test_an_observed_keyframe_between_ticks_shows_the_nearest_tick(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.03, "arm": {"j1": 10}, "observe": True}, {"t": 2.0, "arm": {"j1": 20}}),
        settings=OBSERVE,
        **JOINTS,
    )

    assert front_captions(agent.results[0]) == [
        "camera front at t=1.00 s of this call:",
        "camera front, now:",
    ]
    assert world.env is not None
    front = next(image for caption, image in pictures(agent.results[0]) if "t=1.00" in caption)
    assert jpeg_distance(front, world.env.frames[-1 - (30 - 15)]) < 2


async def test_keyframes_with_only_t_and_observe_watch_the_robot_hold(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        SWEEP,
        move({"t": 0.4, "observe": True}, {"t": 1.0, "observe": True}),
        settings=OBSERVE,
        **JOINTS,
    )

    watched = agent.bodies()[1]
    assert (watched["status"], watched["steps"]) == ("completed", 15)
    assert front_captions(agent.results[1]) == [
        "camera front at t=0.40 s of this call:",
        "camera front at t=1.00 s of this call, now:",
    ]


async def test_more_than_five_observed_keyframes_are_refused_and_nothing_moves(
    world: World, tmp_path: Path
) -> None:
    six = move(*({"t": 0.5 * (i + 1), "observe": True} for i in range(6)))

    agent, _ = await drive(world, tmp_path, six, settings=OBSERVE, **JOINTS)

    (refused,) = agent.bodies()
    assert (refused["status"], refused["steps"]) == ("refused", 0)
    assert refused["reason"] == (
        "keyframe 6: observe is set on more than 5 keyframes. At most 5 keyframes of a call "
        "may observe."
    )
    assert captions(agent.results[0]) == ["camera front, now:", "camera wrist, now:"]


@pytest.mark.parametrize(
    "call",
    [SWEEP, move({"t": 1.0, "arm": {"j1": 10}, "observe": True}, {"t": 1.0})],
    ids=["no observe", "refused"],
)
async def test_a_call_that_observes_nothing_carries_only_the_history_frames(
    world: World, tmp_path: Path, call: tuple[str, dict[str, object]]
) -> None:
    agent, _ = await drive(world, tmp_path, call, settings=OBSERVE, **JOINTS)

    assert captions(agent.results[0]) == ["camera front, now:", "camera wrist, now:"]


async def test_an_observed_tick_the_history_already_shows_appears_once_with_its_t(
    world: World, tmp_path: Path
) -> None:
    settings = Settings(frame_history=(-15, 0), observe=True)

    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.0, "arm": {"j1": 10}, "observe": True}, {"t": 2.0, "arm": {"j1": 20}}),
        settings=settings,
        **JOINTS,
    )

    assert front_captions(agent.results[0]) == [
        "camera front at t=1.00 s of this call:",
        "camera front, now:",
    ]


def jpeg_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(int) - b.astype(int)).mean())


def mimes(result: object) -> list[str]:
    return [block.mimeType for block in result.content if block.type == "image"]  # type: ignore[attr-defined]


async def test_snapshots_are_jpeg_and_the_reply_stays_inside_the_image_budget(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, WATCHED, settings=OBSERVE, noise=True, **JOINTS)

    (result,) = agent.results
    assert sum(len(block.data) for block in result.content if block.type == "image") <= (
        REPLY_IMAGE_BUDGET
    )
    assert mimes(result) == ["image/jpeg"] * 4 + ["image/png"] * 2
    assert agent.bodies()[0]["status"] == "completed"


async def test_snapshots_that_cannot_fit_fail_the_call_loudly_and_none_are_shown(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rua.environment.control.reply.REPLY_IMAGE_BUDGET", 1024)

    agent, _ = await drive(world, tmp_path, WATCHED, settings=OBSERVE, noise=True, **JOINTS)

    (body,) = agent.bodies()
    assert body["status"] == "observe_failed"
    assert body["steps"] == 45
    assert body["reason"].startswith("observe asked for 2 snapshots (t = 1.00, 2.00 s) but they do")
    assert "so none are shown. The call's own status was completed." in body["reason"]
    assert captions(agent.results[0]) == [
        "camera front at t=3.00 s of this call, now:",
        "camera wrist at t=3.00 s of this call, now:",
    ]
