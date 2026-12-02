"""Direct control on the YAM reference sim: each case is a whole rollout.

An in-process bridge serves ``YamReach`` over the ``rua/0`` wire, an env publishes it plus
``DirectControl``'s ``mcp`` capability, and a scripted agent calls the tools through the
tunneled manifest binding. Every case asserts what the sim was commanded, what the agent was
told, and what it saw.
"""

from __future__ import annotations

import copy
import json
import re
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hud.agents.openai.tools.strict_schema import ensure_strict_json_schema

from rua.direct import Settings, read_settings
from rua.embodiments.yam_sim import RATE

from .sims import move
from .yam_rig import World, drive, hand_of

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.yam

IMAGES = 2  # two cameras, now
SPEC_EXAMPLE = {
    "t": 4.0,
    "arm": {"x": 0.40, "y": 0.10, "z": 0.12, "roll": 180, "pitch": 0, "yaw": 90},
    "gripper": 1.0,
}


async def test_the_default_tools_are_move_and_done(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(world, tmp_path)

    assert agent.tools == {"move", "done"}


@pytest.mark.parametrize(
    ("settings", "tools", "note"),
    [
        (read_settings(dict(notes=False)), {"move"}, False),
        (read_settings(dict(hindsight=True)), {"move", "done", "hindsight"}, True),
    ],
)
async def test_each_setting_adds_or_drops_its_tools_and_the_note(
    world: World, tmp_path: Path, settings: Settings, tools: set[str], note: bool
) -> None:
    agent, _ = await drive(world, tmp_path, settings=settings)

    assert agent.tools == tools
    assert ("note" in agent.schemas["move"]["properties"]) is note
    for schema in agent.schemas.values():
        ensure_strict_json_schema(copy.deepcopy(schema))


async def test_the_description_names_each_part_with_its_units_and_ranges_and_no_budget(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path)

    text = agent.descriptions["move"]
    assert "- arm (ee_abs, base frame): x [-0.6, 0.6] m" in text
    assert "roll [-180, 180] deg" in text
    assert "- gripper (grip): a bare number from 0 (open) to 1 (closed)" in text
    assert "ROS" in text
    assert "fixed base axes X, then Y, then Z" in text
    assert "Example: " in text
    for description in agent.descriptions.values():
        assert not re.search(
            r"budget|\bturns?\b|remaining|time limit|simulated|wait", description, re.I
        )


async def test_the_description_says_once_which_camera_is_fixed_and_where(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path)

    text = agent.descriptions["move"]
    assert text.count("Cameras: ") == 1
    assert (
        "`front` is fixed in the world, about 0.95 m in front of the base, 0.55 m to its right "
        "and 0.45 m above it, looking back and to the left toward the base, 20 degrees down."
    ) in text
    assert "`wrist` moves with the wrist." in text


async def test_describe_cameras_off_leaves_the_cameras_out(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(world, tmp_path, settings=read_settings(dict(describe_cameras=False)))

    assert "Cameras: " not in agent.descriptions["move"]


async def test_the_joint_reference_lists_the_joints_by_name(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(world, tmp_path, reference="joint_abs")

    assert "- arm (joint_abs, joint frame): j1 [" in agent.descriptions["move"]
    assert "j6 [" in agent.descriptions["move"]


async def test_the_spec_example_plays_sixty_steps_and_ends_on_its_last_keyframe(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, move(SPEC_EXAMPLE))

    (body,) = agent.bodies()
    assert (body["status"], body["steps"], body["elapsed_s"]) == ("completed", 60, 4.0)
    assert len(world.actions) == 60
    assert agent.images() == [IMAGES]
    reached = hand_of(world, world.actions[-1])
    np.testing.assert_allclose(reached[:3], [0.40, 0.10, 0.12], atol=5e-4)
    assert abs(np.degrees(reached[5]) - 90) < 0.5
    assert abs(abs(np.degrees(reached[3])) - 180) < 0.5
    assert reached[6] == pytest.approx(1.0)
    arm, gripper = body["parts"]["arm"], body["parts"]["gripper"]
    assert arm["frame"] == "base"
    assert arm["pose"]["x"] == pytest.approx(0.40, abs=0.005)
    assert set(arm["joints"]) == {f"j{i}" for i in range(1, 7)}
    assert arm["gap"]["pos_mm"] < 5
    assert gripper["grip"] == pytest.approx(1.0, abs=0.1)
    assert "frame" not in gripper
    assert gripper["gap"] < 0.1
    reply = agent.replies()[0]
    assert "camera front, now:" in reply
    assert "camera wrist, now:" in reply


async def test_one_keyframe_moves_the_arm_and_the_gripper_together(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, move({"t": 2.0, "arm": {"z": 0.15}, "gripper": 1.0}))

    (body,) = agent.bodies()
    assert body["steps"] == 30
    start, middle, end = (hand_of(world, world.actions[i]) for i in (0, 14, 29))
    assert start[2] < middle[2] < end[2]
    assert 0.0 < middle[6] < 1.0
    assert end[6] == pytest.approx(1.0)
    assert set(body["parts"]["arm"]["gap"]) == {"pos_mm", "rot_deg"}
    assert "gap" in body["parts"]["gripper"]


async def test_a_refusal_and_a_veto_send_no_rows_and_still_return_both_cameras(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 2.0, "arm": {"x": 0.3}}, {"t": 2.0, "arm": {"x": 0.4}}),
        move({"t": 0.3, "arm": {"x": 0.5}}),
    )

    refused, vetoed = agent.bodies()
    assert world.actions == []
    assert agent.images() == [2, 2]  # nothing has played: each camera once, now
    assert (refused["status"], refused["steps"], refused["elapsed_s"]) == ("refused", 0, 0.0)
    assert "keyframe 2: t=2 must be above the previous keyframe's 2" in refused["reason"]
    assert (vetoed["status"], vetoed["steps"]) == ("vetoed", 0)
    assert vetoed["reason"].startswith("arm, keyframe 1: position moves too fast")
    assert "the whole call lasts at least" in vetoed["reason"]
    assert "gap" not in vetoed["parts"]["arm"]


async def test_the_schema_reports_a_bad_value_with_its_path(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.0}, {"t": 2.0, "arm": {"x": 0.95}}),
        move({"arm": {"x": 0.3}}),
        move({"t": 1.0, "arm": {"x": 0.3}, "gripper": 2.0}),
    )

    bad_value, no_time, bad_grip = agent.bodies()
    assert world.actions == []
    assert not any(result.isError for result in agent.results)
    assert {bad_value["status"], no_time["status"], bad_grip["status"]} == {"refused"}
    assert bad_value["reason"].startswith("keyframes/1/arm/x: 0.95 is greater than the maximum")
    assert no_time["reason"].startswith("keyframes/0/t:")
    assert bad_grip["reason"].startswith("keyframes/0/gripper: 2.0 is greater than the maximum")


async def test_a_vetoed_call_plays_when_replanned_at_the_minimum_time(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, move({"t": 0.3, "arm": {"y": 0.2}}))
    (vetoed,) = agent.bodies()
    (minimum,) = re.findall(r"the whole call lasts at least ([\d.]+) s", vetoed["reason"])

    agent, _ = await drive(world, tmp_path, move({"t": float(minimum), "arm": {"y": 0.2}}))

    (body,) = agent.bodies()
    assert body["status"] == "completed"
    assert body["steps"] > 0


async def test_a_twelve_second_call_plays_one_hundred_fifty_ticks_and_says_it_was_cut_short(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 6.0, "arm": {"j1": 30}}, {"t": 12.0, "arm": {"j1": -30}}),
        reference="joint_abs",
    )

    (body,) = agent.bodies()
    assert len(world.actions) == 150
    assert (body["status"], body["steps"], body["elapsed_s"]) == ("cut_short", 150, 10.0)
    gap = body["parts"]["arm"]["gap"]
    assert gap["max_deg"] > 1.0
    assert gap["worst"] == "j1"


async def test_an_ee_delta_offset_adds_to_the_measured_pose_not_the_last_command(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.0, "arm": {"y": 0.05}}),
        move({"t": 1.0, "arm": {"y": 0.02}}),
        shove_at=15,
        reference="ee_delta",
    )

    first, _ = agent.bodies()
    found = first["parts"]["arm"]["pose"]["y"]
    target = hand_of(world, world.actions[-1])[1]
    # The arm reads 0.2 rad past its command, so the offset applies to where it was found.
    assert target == pytest.approx(found + 0.02, abs=2e-3)
    assert found > 0.09  # a 0.05 m command alone reads 0.05


async def test_an_unnamed_grip_holds_its_last_command(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.0, "gripper": 1.0}),
        move({"t": 1.0, "arm": {"z": 0.15}}),
    )

    grasp, lift = len(world.actions[:15]), world.actions[15:]
    assert grasp == 15
    assert [row[6] for row in lift] == pytest.approx([0.0] * len(lift), abs=1e-9)
    second = agent.bodies()[1]["parts"]
    assert "gap" not in second["gripper"]
    assert "gap" in second["arm"]


async def test_the_call_that_ends_the_episode_says_so_and_later_calls_play_nothing(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 3.0, "arm": {"j1": 20}}),
        move({"t": 1.0, "arm": {"j1": 0}}),
        max_steps=10,
        reference="joint_abs",
    )

    first, after = agent.bodies()
    assert (first["status"], first["steps"]) == ("ended", 10)
    assert (after["status"], after["steps"], after["elapsed_s"]) == ("ended", 0, 0.0)
    assert len(world.actions) == 10


async def test_a_null_note_still_plays(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world, tmp_path, move({"t": 1.0, "arm": {"j1": 5}}, note=None), reference="joint_abs"
    )

    assert agent.bodies()[0]["steps"] == 15


async def test_the_joint_reference_reports_the_hand_pose_beside_the_joints(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world, tmp_path, move({"t": 1.0, "arm": {"j1": 10}}), reference="joint_abs"
    )

    arm = agent.bodies()[0]["parts"]["arm"]
    assert arm["frame"] == "joint"
    assert arm["joints"]["j1"] == pytest.approx(10, abs=0.5)
    assert set(arm["pose"]) == {"x", "y", "z", "roll", "pitch", "yaw"}
    assert arm["gap"]["worst"] == "j1"


async def test_done_ends_motion_for_the_episode(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        ("done", {"reason": "the cube is lifted"}),
        move({"t": 1.0, "arm": {"z": 0.15}}),
    )

    done, refused = agent.replies()
    assert done.startswith("Done.")
    body = json.loads(refused.splitlines()[0])
    assert (body["status"], body["steps"]) == ("refused", 0)
    assert "already called done" in body["reason"]
    assert world.actions == []
    assert agent.images() == [0, 2]  # a young episode: each camera once, now


def test_the_frame_rate_is_the_one_the_spec_example_counts() -> None:
    assert RATE == 15
