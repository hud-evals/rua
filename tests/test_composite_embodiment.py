"""Two arms served as one robot with the parts ``left_arm``, ``left_hand``, ``right_arm`` and
``right_hand``: planned as direct control plans a call, then driven on the ``Arm`` sim.

The arms move in position only. ``Arm`` follows its action rows, so what a case checks is what
the controller was sent and what the agent was told.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hud import Task
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.embodiments.composite import Composite, contract_arms
from rua.embodiments.contract import ContractEmbodiment
from rua.environment import DirectControl
from rua.environment.control import Call, Dim, Part, RobotSpec, Settings, Veto, parse, through

from . import sims
from .sims import Arm, ScriptedLLM, arm_env, contract, move

if TYPE_CHECKING:
    from numpy.typing import NDArray

SPEED = {"position": 0.5, "rotation": math.pi, "joint": math.pi}
RATE = 10.0
# Each arm's x, y, z and gripper interleaved, the left arm on the contract's B columns.
INTERLEAVED = ["A.ee.x", "B.ee.x", "A.ee.y", "B.ee.y", "A.ee.z", "B.ee.z", "A.gripper", "B.gripper"]
# A at (0.31, -0.2, 0.2) open, B at (0.32, 0.2, 0.25) closed.
STATE = np.array([0.31, 0.32, -0.2, 0.2, 0.2, 0.25, -1.0, 1.0])


def interleaved(**given: Any) -> Composite:
    low, high = [-1.0, -1.0, -1.0, -1.0, 0.0, 0.0, -1.0, -1.0], [1.0] * 8
    options: dict[str, Any] = {"gripper": (-1.0, 1.0), "max_speed": SPEED}
    return contract_arms(
        contract("ee_abs", low, high, INTERLEAVED),
        arms={"left": "B", "right": "A"},
        **{**options, **given},
    )


def plan(robot: Composite, state: NDArray[Any], *keyframes: dict[str, Any]) -> Any:
    """The controller rows, or the veto, for ``keyframes`` from ``state``."""
    measured = robot.measure({"observation/state": state})
    spec = robot.spec()
    start = spec.flatten(measured)
    call = parse(list(keyframes), None, spec=spec, start=start, settings=Settings(), rate=RATE)
    assert isinstance(call, Call)
    return robot.realize(through(call, start, spec, RATE, "keyframes"), measured)


class Jammed:
    """A member with one grip part that vetoes every call with a reason naming no part."""

    def spec(self) -> RobotSpec:
        grip = Part("gripper", "grip", (Dim("grip", "1", 0.0, 1.0, 2.0),))
        return RobotSpec("single_arm", "grip", (grip,))

    def measure(self, state: Any) -> dict[str, NDArray[np.float64]]:
        return {"gripper": np.zeros(1)}

    def report(self, state: Any) -> dict[str, Any]:
        return {}

    def realize(self, curve: Any, measured: Any) -> Veto:
        return Veto("the fingers are jammed", 1.5)


def test_two_contract_arms_give_an_arm_and_a_hand_per_side_in_the_order_given() -> None:
    spec = interleaved().spec()

    assert [(part.name, part.space) for part in spec.parts] == [
        ("left_arm", "ee_abs"),
        ("left_hand", "grip"),
        ("right_arm", "ee_abs"),
        ("right_hand", "grip"),
    ]
    assert [dim.name for dim in spec.part("right_arm").dims] == ["x", "y", "z"]
    assert (spec.robot_class, spec.reference) == ("bimanual", "ee_abs")


def test_arms_in_different_spaces_list_each_reference() -> None:
    joints = contract("joint_pos", [-1.0, -1.0, 0.0], [1.0] * 3, ["j1", "j2", "gripper"])
    hand = contract("ee_abs", [-1.0] * 4, [1.0] * 4, ["x", "y", "z", "gripper"])
    options: dict[str, Any] = {"gripper": (0.0, 1.0), "max_speed": SPEED}

    robot = Composite(
        {
            "left": ContractEmbodiment(joints, **options),
            "right": ContractEmbodiment(hand, **options),
        },
        columns={"left": [0, 1, 2], "right": [3, 4, 5, 6]},
    )

    assert robot.spec().reference == "joint_abs + ee_abs"
    assert [part.name for part in robot.spec().parts][:2] == ["left_arm", "left_hand"]


def test_measure_splits_the_whole_robots_state_into_each_arms_parts() -> None:
    measured = interleaved().measure({"observation/state": STATE})

    assert list(measured) == ["left_arm", "left_hand", "right_arm", "right_hand"]
    np.testing.assert_allclose(measured["left_arm"], [0.32, 0.2, 0.25])
    np.testing.assert_allclose(measured["left_hand"], [1.0])
    np.testing.assert_allclose(measured["right_arm"], [0.31, -0.2, 0.2])
    np.testing.assert_allclose(measured["right_hand"], [0.0])


def test_moving_only_the_left_arm_holds_the_right_arm_on_its_own_columns() -> None:
    rows = plan(interleaved(), STATE, {"t": 1.0, "left_arm": {"x": 0.5}, "left_hand": 0.0})

    assert rows.shape == (10, 8)
    np.testing.assert_allclose(rows[:, [0, 2, 4, 6]], np.tile([0.31, -0.2, 0.2, -1.0], (10, 1)))
    np.testing.assert_allclose(rows[-1, [1, 3, 5, 7]], [0.5, 0.2, 0.25, -1.0])


def test_each_arm_takes_its_own_gripper_values() -> None:
    robot = interleaved(gripper={"left": (-1.0, 1.0), "right": (0.04, 0.0)})

    rows = plan(robot, STATE, {"t": 1.0, "left_hand": 1.0, "right_hand": 1.0})

    assert rows[-1, 7] == pytest.approx(1.0)
    assert rows[-1, 6] == pytest.approx(0.0)


def test_a_veto_from_one_arms_controller_names_the_robots_part() -> None:
    deltas = ["A.dx", "A.dy", "A.dz", "B.dx", "B.dy", "B.dz"]
    # The right arm (A) steps at most 1 cm per tick, the left arm (B) 10 cm.
    robot = contract_arms(
        contract("ee_del", [-0.01] * 3 + [-0.1] * 3, [0.01] * 3 + [0.1] * 3, deltas),
        arms={"left": "B", "right": "A"},
        gripper=None,
        max_speed=SPEED,
    )

    veto = plan(
        robot,
        np.array([0.3, -0.2, 0.2, 0.3, 0.2, 0.2]),
        {"t": 2.0, "left_arm": {"x": 0.6}, "right_arm": {"x": 0.6}},
    )

    assert isinstance(veto, Veto)
    assert veto.reason.startswith("right_arm, keyframe 1: dx would need a step")


def test_a_veto_naming_no_part_is_prefixed_with_its_member_and_keeps_its_time() -> None:
    robot = Composite({"left": Jammed(), "right": Jammed()}, columns={"left": [0], "right": [1]})

    veto = plan(robot, np.zeros(2), {"t": 1.0, "left_hand": 1.0})

    assert veto == Veto("left: the fingers are jammed", 1.5)


def test_members_need_two_or_more_and_columns_that_cover_the_action_once() -> None:
    with pytest.raises(ValueError, match="at least two"):
        Composite({"left": Jammed()}, columns={"left": [0]})
    with pytest.raises(ValueError, match="must cover"):
        Composite({"left": Jammed(), "right": Jammed()}, columns={"left": [0], "right": [0]})


def test_a_column_with_no_arm_prefix_is_refused_naming_it() -> None:
    sim = Arm(contract("ee_abs", [-1.0] * 2, [1.0] * 2, ["A.ee.x", "gripper"]))

    with pytest.raises(ValueError, match="'gripper' names no arm"):
        contract_arms(sim.contract, gripper=(0.0, 1.0), max_speed=SPEED)


async def drive(*calls: Any) -> tuple[Arm, ScriptedLLM]:
    """Two position arms with grippers, named ``left`` and ``right`` in the contract."""
    names = [
        f"{arm}.{name}" for arm in ("left", "right") for name in ("ee.x", "ee.y", "ee.z", "gripper")
    ]
    low, high = [-1.0, -1.0, 0.0, -1.0] * 2, [1.0] * 8
    sim = Arm(contract("ee_abs", low, high, names), [0.3, 0.2, 0.2, -1.0, 0.3, -0.2, 0.2, -1.0])
    robot = contract_arms(sim.contract, gripper=(-1.0, 1.0), max_speed=SPEED)
    agent = ScriptedLLM(*calls)
    async with arm_env(sim, DirectControl(robot)) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
    return sim, agent


async def test_one_keyframe_moves_both_arms_and_hands_and_the_reply_has_every_part() -> None:
    sim, agent = await drive(
        move(
            {
                "t": 2.0,
                "left_arm": {"x": 0.4, "z": 0.3},
                "right_arm": {"x": 0.5, "y": -0.3},
                "left_hand": 1.0,
                "right_hand": 0.5,
            }
        )
    )

    (body,) = agent.bodies()
    assert body["status"] == "completed"
    parts = body["parts"]
    assert list(parts) == ["left_arm", "left_hand", "right_arm", "right_hand"]
    assert parts["left_arm"]["pose"] == pytest.approx({"x": 0.4, "y": 0.2, "z": 0.3}, abs=1e-4)
    assert parts["right_arm"]["pose"] == pytest.approx({"x": 0.5, "y": -0.3, "z": 0.2}, abs=1e-4)
    assert parts["left_hand"]["grip"] == pytest.approx(1.0, abs=0.01)
    assert parts["right_hand"]["grip"] == pytest.approx(0.5, abs=0.01)
    assert all("gap" in part for part in parts.values())
    assert parts["right_arm"]["gap"]["pos_mm"] < 0.1
    np.testing.assert_allclose(sim.actions[-1], [0.4, 0.2, 0.3, 1.0, 0.5, -0.3, 0.2, 0.0])


async def test_a_part_the_robot_does_not_have_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # Send the call as written, so the server sees the key the schema does not list.
    monkeypatch.setattr(sims, "filled", lambda schema, value: value)

    sim, agent = await drive(move({"t": 1.0, "left_gripper": 1.0}))

    (body,) = agent.bodies()
    assert body["status"] == "refused" and "'left_gripper' was unexpected" in body["reason"]
    assert sim.actions == []


async def test_a_keyframe_too_fast_for_one_arm_is_vetoed_naming_it_and_the_least_time() -> None:
    sim, agent = await drive(move({"t": 0.2, "left_arm": {"x": 0.32}, "right_arm": {"x": 0.6}}))

    (body,) = agent.bodies()
    assert (body["status"], body["steps"]) == ("vetoed", 0)
    assert body["reason"].startswith("right_arm, keyframe 1: position moves too fast")
    # A move from rest to rest peaks at 1.5 times its average: 2.25 m/s against 0.5 m/s.
    assert "the whole call lasts at least 0.91 s" in body["reason"]
    assert sim.actions == []
