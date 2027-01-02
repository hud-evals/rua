"""A robot known only by its contract, driven by direct control on the ``Arm`` sims.

``Arm`` follows its action rows, so what a case checks is what the controller was sent and what
the agent was told. Calls use degrees.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from hud import Task
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.direct import Axis, DirectControl, Settings, rotation
from rua.embodiments.contract import ContractEmbodiment

from .sims import Arm, ScriptedLLM, arm_env, contract, displace, move

SPEED = {"position": 0.5, "rotation": math.pi, "joint": math.pi, "grip": 2.0}
XYZ = ["x", "y", "z"]


async def drive(
    sim: Arm, embodiment: ContractEmbodiment, *calls: Any, settings: Settings | None = None
) -> ScriptedLLM:
    agent = ScriptedLLM(*calls)
    control = DirectControl(embodiment, settings=settings)
    async with arm_env(sim, control) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
    return agent


def pose(agent: ScriptedLLM, call: int = 0) -> dict[str, float]:
    return agent.bodies()[call]["parts"]["arm"]["pose"]


def quaternion_arm(parts: list[str], home: list[float]) -> Arm:
    names = [*XYZ, *(f"ee_quat.{part}" for part in parts), "gripper"]
    low, high = [-1.0] * 3 + [-1.0] * 4 + [0.0], [1.0] * 3 + [1.0] * 4 + [1.0]
    return Arm(contract("ee_abs", low, high, names), [0.3, 0.0, 0.2, *home, 0.0])


def embodiment_of(arm: Arm, **given: Any) -> ContractEmbodiment:
    options: dict[str, Any] = {"gripper": (0.0, 1.0), "max_speed": SPEED, **given}
    if rotation.rotates(ContractEmbodiment(arm.contract, **options).spec().parts[0]):
        options["axes"] = (Axis("fingers", (1.0, 0.0, 0.0)), Axis("jaw", (0.0, 1.0, 0.0)))
    return ContractEmbodiment(arm.contract, **options)


@pytest.mark.parametrize(
    ("parts", "home", "angle", "final"),
    [
        (
            ["qx", "qy", "qz", "qw"],
            [0.0, 0.0, 0.0, 1.0],
            "yaw",
            [0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)],
        ),
        (
            ["qw", "qx", "qy", "qz"],
            [1.0, 0.0, 0.0, 0.0],
            "roll",
            [math.cos(math.pi / 4), math.sin(math.pi / 4), 0.0, 0.0],
        ),
    ],
    ids=["yaw-onto-xyzw", "roll-onto-wxyz"],
)
async def test_a_rotation_reaches_a_quaternion_in_the_contracts_component_order(
    parts: list[str], home: list[float], angle: str, final: list[float]
) -> None:
    sim = quaternion_arm(parts, home)

    agent = await drive(sim, embodiment_of(sim), move({"t": 2.0, "arm": {angle: 90}}))

    assert not agent.results[0].isError
    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[-1, 3:7], final, atol=1e-6)
    np.testing.assert_allclose(rows[-1, :3], [0.3, 0.0, 0.2])
    np.testing.assert_allclose(np.linalg.norm(rows[:, 3:7], axis=1), 1.0, atol=1e-6)


async def test_a_rotation_reaches_an_axis_angle_to_a_hundredth_of_a_degree() -> None:
    names = [*XYZ, *(f"ee_axis_angle.r{a}" for a in "xyz"), "gripper"]
    low, high = [-1.0] * 3 + [-np.pi] * 3 + [0.0], [1.0] * 3 + [np.pi] * 3 + [1.0]
    sim = Arm(contract("ee_abs", low, high, names), [0.3, 0.0, 0.2, 0, 0, 0, 0.0])

    agent = await drive(
        sim,
        embodiment_of(sim),
        move({"t": 3.0, "arm": {"roll": 90, "yaw": 90}, "gripper": 0.0}),
    )

    # Rz(90) Rx(90) is the quaternion (0.5, 0.5, 0.5, 0.5): 120 degrees about (1, 1, 1).
    np.testing.assert_allclose(sim.actions[-1][3:6], [(2 * np.pi / 3) / np.sqrt(3)] * 3, atol=1e-6)
    reached = pose(agent)
    assert reached["roll"] == pytest.approx(90.0, abs=0.01)
    assert reached["yaw"] == pytest.approx(90.0, abs=0.01)
    assert reached["pitch"] == pytest.approx(0.0, abs=0.01)


async def test_an_euler_contract_wraps_a_roll_past_a_half_turn() -> None:
    names = [*XYZ, *(f"ee_euler.r{a}" for a in "xyz"), "gripper"]
    low, high = [-1.0] * 3 + [-4.0] * 3 + [0.0], [1.0] * 3 + [4.0] * 3 + [1.0]
    sim = Arm(contract("ee_abs", low, high, names), [0.3, 0.0, 0.2, 0, 0, 0, 0.0])

    agent = await drive(
        sim,
        embodiment_of(sim),
        move({"t": 2.0, "arm": {"roll": 170}}, {"t": 4.0, "arm": {"roll": -170}}),
    )

    assert not agent.results[0].isError
    assert sim.actions[-1][3] == pytest.approx(math.radians(190) - 2 * math.pi, abs=1e-6)


@pytest.mark.parametrize(
    ("space", "call"),
    [
        ("ee_delta", {"t": 1.0, "arm": {"x": 0.25, "z": -0.1}}),
        ("ee_abs", {"t": 1.0, "arm": {"x": 0.55, "z": 0.1}}),
    ],
)
async def test_a_delta_contract_plays_differences_that_sum_to_the_move(
    space: str, call: dict[str, Any]
) -> None:
    names = ["dx", "dy", "dz", "dr_axis_angle.rx", "dr_axis_angle.ry", "dr_axis_angle.rz"]
    sim = Arm(contract("ee_del", [-0.1] * 6, [0.1] * 6, names), [0.3, 0.0, 0.2, 0, 0, 0], displace)

    agent = await drive(sim, embodiment_of(sim, gripper=None, space=space), move(call))

    rows = np.array(sim.actions)
    assert not agent.results[0].isError
    np.testing.assert_allclose(rows.sum(axis=0)[:3], [0.25, 0.0, -0.1], atol=1e-9)
    np.testing.assert_allclose(rows[:, 3:], 0.0, atol=1e-9)
    assert len(rows) == 10
    assert np.abs(rows).max() <= 0.1
    assert pose(agent)["x"] == pytest.approx(0.55, abs=1e-4)
    assert agent.bodies()[0]["parts"]["arm"]["gap"]["pos_mm"] < 0.1


async def test_a_delta_rotation_is_the_world_frame_change_and_sums_to_the_target() -> None:
    names = ["dx", "dy", "dz", "dr_axis_angle.rx", "dr_axis_angle.ry", "dr_axis_angle.rz"]
    sim = Arm(
        contract("ee_del", [-0.1] * 3 + [-1.0] * 3, [0.1] * 3 + [1.0] * 3, names),
        [0.0] * 6,
        displace,
    )

    await drive(
        sim,
        embodiment_of(sim, gripper=None, space="ee_delta"),
        move({"t": 2.0, "arm": {"yaw": 60}}),
    )

    np.testing.assert_allclose(
        np.array(sim.actions).sum(axis=0)[3:], [0, 0, math.radians(60)], atol=1e-6
    )


async def test_a_joint_contract_plays_absolute_joint_angles_in_radians() -> None:
    names = ["j1", "j2", "j3", "gripper"]
    sim = Arm(contract("joint_pos", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names))

    agent = await drive(sim, embodiment_of(sim), move({"t": 1.0, "arm": {"j1": 30, "j3": -20}}))

    assert agent.tools == {"move", "done"}
    np.testing.assert_allclose(sim.actions[-1], [math.radians(30), 0.0, math.radians(-20), 0.0])


async def test_a_joint_contract_holds_each_joint_to_its_own_speed_limit() -> None:
    names = ["j1", "j2", "j3", "gripper"]
    sim = Arm(contract("joint_pos", [-3.0] * 3 + [0.0], [3.0] * 3 + [1.0], names))
    speeds = {**SPEED, "joint": [1.0, 8.0, 8.0]}

    agent = await drive(
        sim,
        embodiment_of(sim, max_speed=speeds),
        move({"t": 1.0, "arm": {"j2": 90}}),
        move({"t": 1.0, "arm": {"j1": 90}}),
    )

    first, second = agent.bodies()
    assert first["status"] == "completed"
    assert second["status"] == "vetoed"
    assert "j1" in second["reason"] and "limit of 57.3 deg/s" in second["reason"]


def test_a_joint_speed_list_needs_one_number_per_joint() -> None:
    names = ["j1", "j2", "j3", "gripper"]
    sim = Arm(contract("joint_pos", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names))

    with pytest.raises(ValueError, match="one per joint"):
        embodiment_of(sim, max_speed={**SPEED, "joint": [1.0, 2.0]})


async def test_a_joint_past_its_limit_is_refused_naming_the_joint_and_the_arm_holds() -> None:
    names = ["j1", "j2", "j3", "gripper"]
    sim = Arm(contract("joint_pos", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names))

    agent = await drive(sim, embodiment_of(sim), move({"t": 1.0, "arm": {"j2": 100}}))

    (body,) = agent.bodies()
    assert body["status"] == "refused"
    assert body["reason"].startswith("keyframes/0/arm/j2: 100 is greater than the maximum of 57.29")
    assert sim.actions == []


async def test_a_joint_the_call_leaves_out_keeps_its_last_command_and_not_where_it_sagged() -> None:
    names = ["j1", "j2", "j3", "gripper"]

    def sag(_: Arm, action: np.ndarray) -> np.ndarray:
        return action * [0.9, 1.0, 1.0, 1.0]

    sim = Arm(contract("joint_pos", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names), follow=sag)

    await drive(
        sim,
        embodiment_of(sim),
        move({"t": 1.0, "arm": {"j1": 30}}),
        move({"t": 1.0, "arm": {"j2": 10}}),
    )

    second = np.array(sim.actions[10:])
    np.testing.assert_allclose(second[:, 0], math.radians(30))
    assert second[-1, 1] == pytest.approx(math.radians(10))


async def test_a_step_beyond_the_controllers_per_step_box_is_vetoed() -> None:
    names = ["dx", "dy", "dz"]
    sim = Arm(contract("ee_del", [-0.02] * 3, [0.02] * 3, names), [0.3, 0.0, 0.2], displace)

    agent = await drive(sim, embodiment_of(sim, gripper=None), move({"t": 1.0, "arm": {"x": 0.6}}))

    (body,) = agent.bodies()
    assert (body["status"], body["steps"]) == ("vetoed", 0)
    assert body["reason"].startswith("arm, keyframe 1: x would need a step")
    assert sim.actions == []


async def test_a_grip_set_again_while_an_object_blocks_it_stays_closed() -> None:
    def blocked(_: Arm, action: np.ndarray) -> np.ndarray:
        return np.minimum(action, [np.inf, np.inf, np.inf, 0.41])

    names = [*XYZ, "gripper"]
    sim = Arm(
        contract("ee_abs", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names),
        [0.3, 0.0, 0.2, 0.0],
        blocked,
    )

    await drive(
        sim,
        embodiment_of(sim),
        move({"t": 1.0, "gripper": 1.0}),
        move({"t": 1.0, "arm": {"z": 0.3}, "gripper": 1.0}),
    )

    lift = np.array(sim.actions[10:])
    np.testing.assert_allclose(lift[:, 3], 1.0)
    assert lift[-1, 2] == pytest.approx(0.3)


async def test_a_value_measured_past_a_limit_may_be_brought_back_inside() -> None:
    names = [*XYZ, "gripper"]
    sim = Arm(
        contract("ee_abs", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names), [0.3, -1.005, 0.2, 0.0]
    )

    agent = await drive(sim, embodiment_of(sim), move({"t": 1.0, "arm": {"y": -0.9}}))

    assert agent.bodies()[0]["status"] == "completed"
    assert sim.actions[-1][1] == pytest.approx(-0.9)
    assert min(row[1] for row in sim.actions) >= -1.0


async def test_a_rotated_base_frame_turns_base_x_into_native_y() -> None:
    names = [*XYZ, "gripper"]
    sim = Arm(
        contract("ee_abs", [-1.0] * 3 + [0.0], [1.0] * 3 + [1.0], names), [0.0, 0.0, 0.2, 0.0]
    )
    # The base's x is the controller's y, and the base's y is the controller's -x.
    base_from_native = np.array(
        [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float
    )

    agent = await drive(
        sim,
        embodiment_of(sim, base_from_native=base_from_native),
        move({"t": 2.0, "arm": {"x": 0.1}}),
    )

    np.testing.assert_allclose(sim.actions[-1], [0.0, 0.1, 0.2, 0.0], atol=1e-9)
    assert pose(agent)["x"] == pytest.approx(0.1, abs=1e-4)


async def test_a_rotated_base_frame_turns_a_yaw_with_it() -> None:
    names = [*XYZ, *(f"ee_euler.r{a}" for a in "xyz"), "gripper"]
    low, high = [-1.0] * 3 + [-4.0] * 3 + [0.0], [1.0] * 3 + [4.0] * 3 + [1.0]
    sim = Arm(contract("ee_abs", low, high, names), [0.3, 0.0, 0.2, 0, 0, 0, 0.0])
    quarter = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)

    agent = await drive(
        sim,
        embodiment_of(sim, base_from_native=quarter),
        move({"t": 2.0, "arm": {"yaw": 90}}),
    )

    # The hand reads yaw 270 in the base frame at the start, so a yaw of 90 there is 90 + 90
    # about the controller's z.
    assert pose(agent)["yaw"] == pytest.approx(90.0, abs=0.01)


@pytest.mark.parametrize(
    ("gripper", "closed_command", "open_command"),
    [((-1.0, 1.0), 1.0, -1.0), ((0.04, 0.0), 0.0, 0.04)],
    ids=["symmetric", "metres"],
)
async def test_the_gripper_is_mapped_between_zero_open_one_closed_and_the_controllers_pair(
    gripper: tuple[float, float], closed_command: float, open_command: float
) -> None:
    sim = Arm(
        contract("ee_abs", [-1.0] * 3 + [-1.0], [1.0] * 3 + [1.0], [*XYZ, "gripper"]),
        [0.3, 0.0, 0.2, gripper[0]],
    )

    agent = await drive(
        sim,
        embodiment_of(sim, gripper=gripper),
        move({"t": 1.0, "gripper": 1.0}),
        move({"t": 1.0, "gripper": 0.0}),
    )

    rows = np.array(sim.actions)
    assert rows[9, 3] == pytest.approx(closed_command)
    assert rows[-1, 3] == pytest.approx(open_command)
    assert agent.bodies()[0]["parts"]["gripper"]["grip"] == pytest.approx(1.0, abs=1e-4)


def test_an_action_kind_with_no_served_space_is_refused_naming_the_supported_kinds() -> None:
    sim = Arm(contract("ee_del", [-0.1] * 3, [0.1] * 3, XYZ))
    sim.contract["features"]["action"]["state_type"] = "BASE_DEL_POSE"

    with pytest.raises(ValueError, match="BASE_DEL_POSE") as refused:
        ContractEmbodiment(sim.contract, max_speed=SPEED)

    for kind in ("EE_ABS_POSE", "EE_ABS_POS", "EE_DEL_POSE", "EE_DEL_POS", "JOINT_ABS_POS"):
        assert kind in str(refused.value)


def test_a_grip_column_needs_its_open_and_closed_values() -> None:
    sim = Arm(contract("ee_abs", [-1.0] * 4, [1.0] * 4, [*XYZ, "gripper"]))

    with pytest.raises(ValueError, match="gripper=\\(open, closed\\)"):
        ContractEmbodiment(sim.contract, max_speed=SPEED)


def test_a_missing_speed_limit_is_named() -> None:
    sim = Arm(contract("joint_pos", [-1.0] * 2, [1.0] * 2, ["j1", "j2"]))

    with pytest.raises(ValueError, match="joint"):
        ContractEmbodiment(sim.contract, max_speed={"position": 1.0})


def test_a_missing_grip_speed_is_named() -> None:
    sim = Arm(contract("ee_abs", [-1.0] * 4, [1.0] * 4, [*XYZ, "gripper"]))
    speeds = {k: v for k, v in SPEED.items() if k != "grip"}

    with pytest.raises(ValueError, match="grip"):
        ContractEmbodiment(sim.contract, gripper=(0.0, 1.0), max_speed=speeds)


async def test_dims_leave_the_rest_of_the_action_holding() -> None:
    sim = Arm(contract("ee_abs", [-1.0] * 4, [1.0] * 4, [*XYZ, "gripper"]), [0.3, 0.1, 0.2, 0.0])

    agent = await drive(
        sim, embodiment_of(sim, dims=["x", "grip"]), move({"t": 1.0, "arm": {"x": 0.4}})
    )

    assert not agent.results[0].isError
    keyframe = agent.schemas["move"]["properties"]["keyframes"]["items"]["properties"]
    assert sorted(keyframe) == ["arm", "gripper", "t"]
    assert sorted(keyframe["arm"]["properties"]) == ["x"]
    np.testing.assert_allclose(np.array(sim.actions)[:, 1:3], [[0.1, 0.2]] * len(sim.actions))


def test_the_arm_space_follows_the_action_kind_and_the_joints_are_named_j1_to_jn() -> None:
    ee = Arm(contract("ee_abs", [-1.0] * 4, [1.0] * 4, [*XYZ, "gripper"]))
    joints = Arm(contract("joint_pos", [-1.0] * 3, [1.0] * 3, ["a", "b", "gripper"]))

    spec = embodiment_of(ee).spec()
    assert [(part.name, part.space) for part in spec.parts] == [
        ("arm", "ee_abs"),
        ("gripper", "grip"),
    ]
    spec = embodiment_of(joints).spec()
    assert [(part.name, part.space) for part in spec.parts] == [
        ("arm", "joint_abs"),
        ("gripper", "grip"),
    ]
    assert [dim.name for dim in spec.parts[0].dims] == ["j1", "j2"]
    assert embodiment_of(ee, space="ee_delta").spec().parts[0].space == "ee_delta"
    no_grip = Arm(contract("ee_abs", [-1.0] * 3, [1.0] * 3, XYZ))
    assert [part.name for part in embodiment_of(no_grip, gripper=None).spec().parts] == ["arm"]


@pytest.mark.parametrize(("action", "space"), [("joint_pos", "ee_abs"), ("ee_abs", "joint_abs")])
def test_a_space_the_action_cannot_serve_is_refused(action: str, space: str) -> None:
    sim = Arm(contract(action, [-1.0] * 2, [1.0] * 2, ["x", "gripper"]))

    with pytest.raises(ValueError, match=space):
        embodiment_of(sim, space=space)
