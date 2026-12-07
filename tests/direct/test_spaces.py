from __future__ import annotations

import numpy as np
import pytest

from rua.direct import FINGERS, Dim, Part, RobotSpec, finger_joint
from tests.direct.conftest import arm_spec, base_spec

GRIP = Part("gripper", "grip", (Dim("grip", "1", 0.0, 1.0, 2.0),))


def test_a_spec_lays_its_parts_out_as_flat_columns_and_converts_both_ways():
    spec = arm_spec()
    assert [(c.part.name, c.dim.name) for c in spec.columns][::3] == [
        ("arm", "x"),
        ("arm", "roll"),
        ("gripper", "grip"),
    ]
    flat = np.arange(7.0)
    parts = spec.split(flat)
    assert parts["arm"].tolist() == [0, 1, 2, 3, 4, 5]
    assert parts["gripper"].tolist() == [6]
    assert spec.flatten(parts).tolist() == flat.tolist()
    assert np.array_equal(spec.split(np.zeros((4, 7)))["gripper"], np.zeros((4, 1)))


def test_only_velocity_parts_have_velocity_columns():
    assert not arm_spec().velocity.any()
    assert base_spec().velocity.all()


def test_an_end_effector_part_with_all_three_angles_has_a_rotation_group():
    assert arm_spec().parts[0].rotation == (3, 4, 5)
    position_only = Part("arm", "ee_abs", arm_spec().parts[0].dims[:3])
    assert position_only.rotation is None


@pytest.mark.parametrize(
    ("robot_class", "parts", "mention"),
    [
        ("walker", (GRIP,), "robot_class"),
        ("single_arm", (GRIP, GRIP), "unique"),
        (
            "single_arm",
            (Part("base", "base_vel", (Dim("x", "m/s", 0, 1, max_accel=1),)),),
            "base_vel",
        ),
        ("single_arm", (Part("gripper", "grip", (Dim("open", "1", 0, 1, 1),)),), "allows only"),
        (
            "single_arm",
            (Part("gripper", "grip", (Dim("grip", "1", 0, 1, 1), Dim("x", "1", 0, 1, 1))),),
            "allows only",
        ),
        ("single_arm", (Part("arm", "joint_abs", ()),), "not empty"),
        ("single_arm", (Part("arm", "joint_abs", (Dim("j1", "rad", -1, 1),)),), "max_speed"),
        (
            "simple_mobile_base",
            (Part("base", "base_vel", (Dim("vx", "m/s", -1, 1, max_speed=1),)),),
            "max_accel",
        ),
        (
            "single_arm",
            (
                Part(
                    "arm",
                    "ee_abs",
                    (
                        Dim("x", "m", -1, 1, 0.5),
                        Dim("y", "m", -1, 1, 0.5),
                        Dim("z", "m", 0, 1, 0.3),
                    ),
                ),
            ),
            "share one max_speed",
        ),
    ],
)
def test_a_spec_that_breaks_the_rules_is_refused_at_construction(robot_class, parts, mention):
    with pytest.raises(ValueError, match=mention):
        RobotSpec(robot_class, "ee_abs", parts)


def test_a_grip_may_leave_its_speed_unlimited_and_an_arm_may_not():
    jaws = Part("gripper", "grip", (Dim("grip", "1", 0, 1),))
    assert RobotSpec("single_arm", "ee_abs", (*arm_spec().parts[:1], jaws)).parts[1] is jaws
    with pytest.raises(ValueError, match="max_speed"):
        RobotSpec("single_arm", "ee_abs", (Part("arm", "joint_abs", (Dim("j1", "rad", -1, 1),)),))


def test_finger_joints_take_shadow_names_with_j1_at_the_tip():
    assert FINGERS == ("TH", "FF", "MF", "RF", "LF")
    assert [finger_joint("FF", n) for n in (1, 4)] == ["FFJ1", "FFJ4"]
    with pytest.raises(ValueError, match="finger"):
        finger_joint("index", 1)
    with pytest.raises(ValueError, match="number"):
        finger_joint("TH", 0)
