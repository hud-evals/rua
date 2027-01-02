"""Direct control on the cube sim: each case is a whole rollout.

An in-process bridge serves ``CubeSim`` over the ``rua/0`` wire, an env publishes it plus
``DirectControl``'s ``mcp`` capability, and a scripted agent calls the tools through the
tunneled manifest binding. Every case asserts what the sim was commanded, what the agent was
told, and what it saw.
"""

from __future__ import annotations

import copy
import json
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hud.agents.openai.tools.strict_schema import ensure_strict_json_schema

from rua.direct import DirectControl, Settings, read_settings
from rua.embodiments.contract import ContractEmbodiment

from .cube_sim import RATE, SPEED, cube_contract
from .rig import World, drive, hand_of
from .sims import move

if TYPE_CHECKING:
    from pathlib import Path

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
        (read_settings(dict(notes=True)), {"move", "done"}, True),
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


async def test_the_description_names_each_part_and_what_its_numbers_mean_and_no_budget(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path)

    text = agent.descriptions["move"]
    assert "- arm: the pose the hand should reach" in text
    assert "- gripper: how closed the jaws should be, from 0 open to 1 closed" in text
    assert "ROS" in text
    assert "fixed base axes X, then Y, then Z" in text
    assert "Example, " in text
    for description in agent.descriptions.values():
        assert not re.search(
            r"budget|remaining|time limit|simulated|wait",
            description.replace(GIMBAL_PARAGRAPH, ""),
            re.I,
        )


GIMBAL_PARAGRAPH = (
    "Gimbal lock: when pitch is near +90° or -90°, roll and yaw turn the hand about the same axis, "
    "so one pose has many roll and yaw pairs. Near there, the readback may show roll and yaw "
    "numbers different from what you sent even though the hand is where you asked; in that case, "
    "trust the reply's gap and the images rather than the individual angles. Keep sending the "
    "angles you meant, and to turn the wrist, change your own roll or yaw by the amount you want "
    "rather than copying the readback."
)


@pytest.mark.parametrize("rotation", ["euler", "offsets"])
async def test_the_gimbal_note_is_in_the_description_by_default_and_off_when_switched_off(
    world: World, tmp_path: Path, rotation: str
) -> None:
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    off, _ = await drive(
        world,
        tmp_path / "off",
        settings=read_settings(dict(rotation=rotation, gimbal_note=False)),
    )
    on, _ = await drive(world, tmp_path / "on", settings=read_settings(dict(rotation=rotation)))

    assert GIMBAL_PARAGRAPH not in off.descriptions["move"]
    assert GIMBAL_PARAGRAPH in on.descriptions["move"]


async def test_the_axes_format_has_no_angles_to_lock_so_it_never_carries_the_gimbal_note(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, settings=read_settings(dict(rotation="axes")))

    assert "Gimbal lock" not in agent.descriptions["move"]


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

    assert "- arm: the value each joint should reach." in agent.descriptions["move"]
    assert '"arm": {"j1": ' in agent.descriptions["move"]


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


async def test_a_grip_is_never_vetoed_for_speed(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 0.1, "gripper": 1.0}),
        move({"t": 0.1, "arm": {"x": 0.5}}),
    )

    grip, arm = agent.bodies()
    assert (grip["status"], grip["steps"]) == ("completed", 2)
    assert arm["status"] == "vetoed"
    assert arm["reason"].startswith("arm, keyframe 1: position moves too fast")


async def test_a_hand_that_ends_well_short_of_its_target_says_so_and_where(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 2.0, "arm": {"z": 0.02}}),
        move({"t": 2.0, "arm": {"z": 0.12}}),
        floor_z=0.08,
    )

    short, clear = agent.bodies()
    assert short["status"] == "stopped_short"
    assert short["parts"]["arm"]["gap"]["pos_mm"] == pytest.approx(60, abs=2)
    assert short["parts"]["arm"]["gap"]["most_along"] == "z"
    assert clear["status"] == "completed"
    assert "most_along" not in clear["parts"]["arm"]["gap"]


async def test_an_unnamed_grip_holds_its_last_command(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 1.0, "gripper": 1.0}),
        move({"t": 1.0, "arm": {"z": 0.15}}),
    )

    grasp, lift = len(world.actions[:15]), world.actions[15:]
    assert grasp == 15
    assert [row[6] for row in lift] == pytest.approx([1.0] * len(lift), abs=1e-9)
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


async def test_the_joint_reference_reports_the_joints_and_the_worst_gap(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world, tmp_path, move({"t": 1.0, "arm": {"j1": 10}}), reference="joint_abs"
    )

    arm = agent.bodies()[0]["parts"]["arm"]
    assert arm["frame"] == "joint"
    assert arm["joints"]["j1"] == pytest.approx(10, abs=0.5)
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


async def test_the_axes_format_refuses_a_part_without_axes_and_names_the_remedy() -> None:
    robot = SimpleNamespace(params={"contract": cube_contract()})
    embodiment = ContractEmbodiment(cube_contract(), gripper=(0.0, 1.0), max_speed=SPEED)
    settings = read_settings({"rotation": "axes"})

    with pytest.raises(ValueError, match=r"rotation.*axes.*arm.*declare.*offsets.*euler"):
        await DirectControl(embodiment, settings=settings).start(robot)  # type: ignore[arg-type]


@pytest.mark.parametrize("rotation", ["offsets", "euler"])
async def test_a_part_without_axes_turns_and_reads_back_under_offsets_and_euler(
    world: World, tmp_path: Path, rotation: str
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 2.0, "arm": {"yaw": 60, "roll": 30}}, {"t": 2.5}),
        settings=read_settings({"rotation": rotation}),
        axes=False,
    )

    assert "fingers" not in agent.descriptions["move"]
    (body,) = agent.bodies()
    pose = body["parts"]["arm"]["pose"]
    assert pose["yaw"] == pytest.approx(60, abs=0.5)
    assert pose["roll"] == pytest.approx(30, abs=0.5)
    reached = hand_of(world, world.actions[-1])
    assert np.degrees(reached[5]) == pytest.approx(60, abs=0.5)


async def test_the_axes_format_names_the_parts_arrows_in_the_tool_and_plays_them(
    world: World, tmp_path: Path
) -> None:
    down = {"x": 0.0, "y": 0.0, "z": -1.0}
    sideways = {"x": 0.0, "y": 1.0, "z": 0.0}
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 2.0, "arm": {"fingers": down, "jaw": sideways}}, {"t": 2.5}),
        settings={"rotation": "axes"},
    )

    text = agent.descriptions["move"]
    assert "fingers" in text
    assert "roll" not in text.replace("rolls", "")
    assert set(
        agent.schemas["move"]["properties"]["keyframes"]["items"]["properties"]["arm"]["properties"]
    ) >= {"fingers", "jaw"}
    ensure_strict_json_schema(copy.deepcopy(agent.schemas["move"]))
    reached = hand_of(world, world.actions[-1])
    assert abs(np.degrees(reached[4]) - 90) < 0.5
    (body,) = agent.bodies()
    pose = body["parts"]["arm"]["pose"]
    assert pose["fingers"] == pytest.approx(down, abs=0.01)
    assert pose["jaw"] == pytest.approx(sideways, abs=0.01)
    assert "roll" not in pose


async def test_the_offsets_format_turns_the_start_orientation_and_reads_back_the_offset(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move({"t": 2.0, "arm": {"yaw": 60}}),
        move({"t": 2.0, "arm": {"yaw": 60, "roll": 30}}),
        settings={"rotation": "offsets"},
    )

    assert "the part had when the episode began" in agent.descriptions["move"]
    first, second = agent.bodies()
    assert first["parts"]["arm"]["pose"]["yaw"] == pytest.approx(60, abs=0.5)
    assert second["parts"]["arm"]["pose"]["roll"] == pytest.approx(30, abs=0.5)
    assert second["parts"]["arm"]["pose"]["yaw"] == pytest.approx(60, abs=0.5)
