"""Two arms served as one robot, driven by direct control on the ``Arm`` sims.

Each case names a decision of the bimanual type in the embodiment catalog (D1 to D12).
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hud import Task
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.embodiments.arms import Arms, contract_arms
from rua.embodiments.contract import ContractEmbodiment
from rua.environment import DirectControl
from rua.environment.control import Dim, Space
from rua.environment.control.curve import Curve
from rua.environment.control.settle import _tolerance

from .sims import Arm, ScriptedLLM, arm_env, contract, displace, move

if TYPE_CHECKING:
    from collections.abc import Mapping

    from rua.environment.control import Embodiment

SPEED = {"position": 0.5, "rotation": math.pi, "joint": math.pi}
POSITION = ["ee.x", "ee.y", "ee.z", "gripper"]
LEFT_HOME = [0.3, 0.2, 0.2, -1.0]
RIGHT_HOME = [0.3, -0.2, 0.2, -1.0]


def two_arms(
    left: list[str], right: list[str], low: list[float], high: list[float], kind: str = "ee_abs"
) -> dict[str, Any]:
    names = [f"left.{n}" for n in left] + [f"right.{n}" for n in right]
    return contract(kind, low, high, names)


def position_pair(**sim: Any) -> Arm:
    box_low, box_high = [-1.0, -1.0, 0.0, -1.0], [1.0, 1.0, 1.0, 1.0]
    return Arm(
        two_arms(POSITION, POSITION, box_low * 2, box_high * 2), LEFT_HOME + RIGHT_HOME, **sim
    )


def arms_of(sim: Arm, **given: Any) -> Arms:
    options: dict[str, Any] = {"gripper": (-1.0, 1.0), "max_speed": SPEED}
    return contract_arms(sim.contract, **{**options, **given})


async def drive(sim: Arm, embodiment: Embodiment, *calls: Any) -> ScriptedLLM:
    agent = ScriptedLLM(*calls)
    async with arm_env(sim, DirectControl(embodiment)) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
    return agent


def line(reply: str, start: str) -> dict[str, float]:
    (text,) = [row for row in reply.splitlines() if row.startswith(start)]
    return {name: float(value) for name, value in re.findall(r"([\w.]+)=(-?[\d.]+)", text)}


async def test_two_arms_serve_one_set_of_tools_with_dimensions_named_by_arm() -> None:
    sim = position_pair()

    agent = await drive(sim, arms_of(sim))

    assert agent.tools == {"move_to", "move_by", "done"}
    keyframe = agent.schemas["move_to"]["properties"]["waypoints"]["items"]["properties"]
    assert list(keyframe) == [
        "t",
        *(f"{arm}.{dim}" for arm in ("left", "right") for dim in ("x", "y", "z", "grip")),
    ]
    description = agent.descriptions["move_to"]
    assert "Move the hands" in description
    assert "The arms are left and right." in description
    assert "left.x is the left arm's x" in description
    assert "one base frame that all arms share" in description
    assert "Each grip keeps its last command" in description


async def test_a_call_naming_one_arm_moves_it_and_the_other_arm_holds() -> None:
    sim = position_pair()

    agent = await drive(sim, arms_of(sim), move("move_to", {"t": 1.0, "left.x": 0.5}))

    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[-1], [0.5, 0.2, 0.2, -1.0, *RIGHT_HOME])
    np.testing.assert_allclose(rows[:, 4:], np.tile(RIGHT_HOME, (len(rows), 1)))
    hand = line(agent.replies()[0], "hand:")
    assert hand["left.x"] == pytest.approx(0.5)
    assert hand["right.y"] == pytest.approx(-0.2)
    assert line(agent.replies()[0], "gap:")["right.x"] == 0.0


async def test_both_arms_reach_each_keyframe_at_its_one_shared_time() -> None:
    sim = position_pair()

    await drive(
        sim,
        arms_of(sim),
        move(
            "move_to",
            {"t": 1.0, "left.z": 0.4, "right.x": 0.5},
            {"t": 2.0, "left.z": 0.3, "right.x": 0.4},
        ),
    )

    rows = np.array(sim.actions)
    assert len(rows) == 20
    np.testing.assert_allclose(rows[9, [2, 4]], [0.4, 0.5], atol=1e-9)
    np.testing.assert_allclose(rows[19, [2, 4]], [0.3, 0.4], atol=1e-9)


async def test_each_arms_grip_holds_its_own_last_command() -> None:
    # A held object stops both sets of fingers halfway, so the measured grip reads 0.5.
    def blocked(state: np.ndarray) -> np.ndarray:
        shown = state.copy()
        shown[[3, 7]] = 0.0
        return shown

    sim = position_pair(reads=blocked)

    await drive(
        sim,
        arms_of(sim),
        move("move_to", {"t": 0.5, "left.grip": 1.0}),
        move("move_to", {"t": 1.0, "right.x": 0.4}),
    )

    rows = np.array(sim.actions)
    second = rows[5:]
    np.testing.assert_allclose(second[:, 3], 1.0)
    np.testing.assert_allclose(second[:, 7], 0.0)
    assert second[-1, 4] == pytest.approx(0.4)


async def test_a_target_outside_one_arms_range_is_refused_naming_that_arm() -> None:
    sim = position_pair()

    agent = await drive(sim, arms_of(sim), move("move_to", {"t": 1.0, "right.x": 5}))

    reply = agent.replies()[0]
    assert reply.startswith("Played 0 steps")
    assert "Refused" in reply
    assert "right.x" in reply
    assert sim.actions == []


async def test_a_veto_from_one_arms_controller_names_the_arm_and_nothing_plays() -> None:
    deltas = ["dx", "dy", "dz"]
    sim = Arm(
        two_arms(deltas, deltas, [-0.02] * 6, [0.02] * 6, "ee_del"), [0.3, 0.2, 0.2] * 2, displace
    )

    agent = await drive(sim, arms_of(sim, gripper=None), move("move_by", {"t": 1.0, "left.x": 0.3}))

    reply = agent.replies()[0]
    assert reply.startswith("Played 0 steps")
    assert "Vetoed: left arm: dx" in reply
    assert sim.actions == []


async def test_a_full_pose_arm_and_a_position_arm_share_one_hand_space() -> None:
    euler = ["ee.x", "ee.y", "ee.z", "ee_euler.rx", "ee_euler.ry", "ee_euler.rz", "gripper"]
    low = [-1.0, -1.0, 0.0, -4.0, -4.0, -4.0, -1.0, -1.0, -1.0, 0.0, -1.0]
    high = [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    home = [0.3, 0.2, 0.2, math.pi / 2, 0.0, 0.0, -1.0, *RIGHT_HOME]
    sim = Arm(two_arms(euler, POSITION, low, high), home)

    agent = await drive(sim, arms_of(sim), move("move_by", {"t": 2.0, "left.yaw": 90}))

    keyframe = agent.schemas["move_by"]["properties"]["waypoints"]["items"]["properties"]
    assert {"left.roll", "left.pitch", "left.yaw"} <= set(keyframe)
    assert "right.roll" not in keyframe
    assert "Roll, pitch and yaw rotate about the fixed base axes" in agent.descriptions["move_by"]
    # A base-frame yaw after a 90 degree roll: Rz(90) Rx(90) is roll 90, pitch 0, yaw 90.
    hand = line(agent.replies()[0], "hand:")
    assert hand["left.roll"] == pytest.approx(90.0, abs=0.05)
    assert hand["left.pitch"] == pytest.approx(0.0, abs=0.05)
    assert hand["left.yaw"] == pytest.approx(90.0, abs=0.05)
    np.testing.assert_allclose(np.array(sim.actions)[:, 7:], np.tile(RIGHT_HOME, (20, 1)))


async def test_two_joint_arms_serve_move_joints_with_joints_named_by_arm() -> None:
    joints = ["j1", "j2", "gripper"]
    sim = Arm(
        contract(
            "joint_pos",
            [-1.0, -1.0, 0.0] * 2,
            [1.0, 1.0, 1.0] * 2,
            [f"{arm}.{n}" for arm in ("left", "right") for n in joints],
        )
    )

    agent = await drive(
        sim, arms_of(sim, gripper=(0.0, 1.0)), move("move_joints", {"t": 1.0, "right.joint2": 30})
    )

    assert agent.tools == {"move_joints", "done"}
    assert "Move the arms" in agent.descriptions["move_joints"]
    np.testing.assert_allclose(sim.actions[-1], [0, 0, 0, 0, math.radians(30), 0], atol=1e-9)


async def test_each_arm_can_have_its_own_gripper_values() -> None:
    sim = position_pair()

    await drive(
        sim,
        arms_of(sim, gripper={"left": (-1.0, 1.0), "right": (0.04, 0.0)}),
        move("move_to", {"t": 1.0, "left.grip": 1.0, "right.grip": 1.0}),
    )

    assert sim.actions[-1][3] == pytest.approx(1.0)
    assert sim.actions[-1][7] == pytest.approx(0.0)


def test_a_column_with_no_arm_prefix_is_refused_at_construction() -> None:
    sim = Arm(contract("ee_abs", [-1.0] * 2, [1.0] * 2, ["left.ee.x", "gripper"]))

    with pytest.raises(ValueError, match="'gripper' names no arm"):
        arms_of(sim)


def test_arms_that_share_no_space_are_refused() -> None:
    joints = Arm(contract("joint_pos", [-1.0], [1.0], ["j1"]))
    hand = Arm(contract("ee_abs", [-1.0], [1.0], ["x"]))

    with pytest.raises(ValueError, match="share no space"):
        Arms(
            {
                "left": ContractEmbodiment(joints.contract, max_speed=SPEED),
                "right": ContractEmbodiment(hand.contract, max_speed=SPEED),
            },
            columns={"left": [0], "right": [1]},
        )


def test_arm_columns_must_cover_the_action_once() -> None:
    hand = Arm(contract("ee_abs", [-1.0], [1.0], ["x"]))
    arm = ContractEmbodiment(hand.contract, max_speed=SPEED)

    with pytest.raises(ValueError, match="must cover"):
        Arms({"left": arm, "right": arm}, columns={"left": [0], "right": [0]})


class ModelledArm:
    """An arm with a model: like ``YamEmbodiment``, a hand move reads the measured joints."""

    def __init__(self, column: int) -> None:
        self.column = column
        self.seen: dict[str, np.ndarray] = {}

    def spaces(self) -> dict[str, Space]:
        return {
            "hand": Space("hand", (Dim("x", "m", -1.0, 1.0, 1.0),)),
            "joints": Space("joints", (Dim("joint1", "rad", -3.0, 3.0, 3.0),)),
        }

    def measure(self, state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        value = np.asarray(state["observation/state"], dtype=np.float64)[
            self.column : self.column + 1
        ]
        return {"hand": value, "joints": value * 10}

    def realize(self, space: str, curve: Curve, measured: Mapping[str, np.ndarray]) -> np.ndarray:
        self.seen = dict(measured)
        return curve.poses + measured["joints"][0]


def test_each_modelled_arm_sees_its_own_measured_pose_in_every_space() -> None:
    left, right = ModelledArm(0), ModelledArm(1)
    arms = Arms({"left": left, "right": right}, columns={"left": [0], "right": [1]})
    measured = arms.measure({"observation/state": np.array([0.1, 0.2])})
    poses = np.array([[0.3, 0.4]])
    curve = Curve(np.array([0.1]), poses, np.zeros(2), 0.1)

    rows = arms.realize("hand", curve, measured)

    np.testing.assert_allclose(rows, [[0.3 + 1.0, 0.4 + 2.0]])
    np.testing.assert_allclose(right.seen["joints"], [2.0])
    np.testing.assert_allclose(right.seen["hand"], [0.2])


class HandOnlyArm(ModelledArm):
    def spaces(self) -> dict[str, Space]:
        return {"hand": super().spaces()["hand"]}

    def measure(self, state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {"hand": super().measure(state)["hand"]}

    def realize(self, space: str, curve: Curve, measured: Mapping[str, np.ndarray]) -> np.ndarray:
        return curve.poses


def test_a_modelled_arm_beside_a_hand_only_arm_still_sees_its_joints() -> None:
    left, right = HandOnlyArm(0), ModelledArm(1)
    arms = Arms({"left": left, "right": right}, columns={"left": [0], "right": [1]})
    measured = arms.measure({"observation/state": np.array([0.1, 0.2])})
    curve = Curve(np.array([0.1]), np.array([[0.3, 0.4]]), np.zeros(2), 0.1)

    rows = arms.realize("hand", curve, measured)

    assert list(arms.spaces()) == ["hand"]
    np.testing.assert_allclose(rows, [[0.3, 0.4 + 2.0]])
    np.testing.assert_allclose(right.seen["joints"], [2.0])


def test_a_prefixed_joint_settles_to_the_joint_tolerance() -> None:
    assert _tolerance("rad", "left.joint1") == _tolerance("rad", "joint1")
    assert _tolerance("rad", "left.joint1") != _tolerance("rad", "left.yaw")
