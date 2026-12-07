from __future__ import annotations

import math

import numpy as np
import pytest

from rua.direct import Blocked, Curve, Veto
from rua.direct.hand_path import (
    BAND,
    TOLERANCE,
    Chain,
    Joint,
    Stalled,
    Tolerance,
    blocked_veto,
    closest,
    follow,
    joints_at,
    urdf_origin,
)

X = np.array([1.0, 0.0, 0.0])
Y = np.array([0.0, 1.0, 0.0])
Z = np.array([0.0, 0.0, 1.0])
NO_POSE = (0.0, 0.0, 0.0)


def planar(*lengths: float, low: float = -math.pi, high: float = math.pi) -> Chain:
    """Revolute joints about z, each link ``length`` along x."""
    links = [
        urdf_origin((0.0 if i == 0 else lengths[i - 1], 0.0, 0.0), NO_POSE)
        for i in range(len(lengths))
    ]
    joints = tuple(Joint(f"j{i + 1}", links[i], Z, low, high) for i in range(len(lengths)))
    return Chain(joints, urdf_origin((lengths[-1], 0.0, 0.0), NO_POSE))


def arm() -> Chain:
    """Six revolute joints, z y y x y x, that can hold a hand pose in several configurations."""
    spec = [
        ((0, 0, 0.1), Z),
        ((0, 0, 0.3), Y),
        ((0, 0, 0.3), Y),
        ((0.1, 0, 0), X),
        ((0.1, 0, 0), Y),
        ((0.05, 0, 0), X),
    ]
    joints = tuple(
        Joint(f"j{i + 1}", urdf_origin(origin, NO_POSE), axis, -math.pi, math.pi)
        for i, (origin, axis) in enumerate(spec)
    )
    return Chain(joints, urdf_origin((0.05, 0.0, 0.0), NO_POSE))


def along_x(start: float, end: float, count: int) -> np.ndarray:
    return np.array([urdf_origin((x, 0.0, 0.0), NO_POSE) for x in np.linspace(start, end, count)])


def miss(chain: Chain, q: np.ndarray, target: np.ndarray) -> float:
    return float(np.linalg.norm(chain.fk(q)[:3, 3] - target[:3, 3]))


def test_the_jacobian_is_the_derivative_of_the_pose_for_revolute_and_prismatic_joints() -> None:
    chain = Chain(
        (
            Joint(
                "a",
                urdf_origin((0.1, 0.0, 0.2), (0.3, -0.2, 0.5)),
                np.array([0.0, 0.6, 0.8]),
                -3,
                3,
            ),
            Joint("b", urdf_origin((0.0, 0.3, 0.0), (0.0, 0.1, 0.0)), X, -0.5, 0.5, "prismatic"),
            Joint("c", urdf_origin((0.2, 0.0, 0.1), (0.2, 0.0, -0.4)), Y, -3, 3),
        ),
        urdf_origin((0.05, 0.0, 0.1), (0.0, 0.3, 0.0)),
    )
    q = np.array([0.4, 0.2, -0.7])
    jacobian = chain.jacobian(q)
    for index in range(3):
        step = np.zeros(3)
        step[index] = 1e-6
        before, after = chain.fk(q), chain.fk(q + step)
        small = after[:3, :3] @ before[:3, :3].T
        turn = (
            np.array(
                [small[2, 1] - small[1, 2], small[0, 2] - small[2, 0], small[1, 0] - small[0, 1]]
            )
            / 2
        )
        numeric = np.concatenate([(after[:3, 3] - before[:3, 3]) / 1e-6, turn / 1e-6])
        np.testing.assert_allclose(jacobian[:, index], numeric, atol=1e-5)


def test_a_urdf_origin_rotates_about_fixed_axes_then_translates() -> None:
    quarter_turn_about_z = urdf_origin((0.1, 0.2, 0.3), (0.0, 0.0, math.pi / 2))

    np.testing.assert_allclose(quarter_turn_about_z[:3, :3] @ X, Y, atol=1e-12)
    np.testing.assert_allclose(quarter_turn_about_z[:3, 3], [0.1, 0.2, 0.3])


def test_a_path_inside_the_limits_is_followed_pose_by_pose() -> None:
    chain = planar(0.4, 0.3, 0.2)
    q = np.linspace([0.2, 0.5, -0.3], [1.0, -0.4, 0.6], 60)
    targets = np.array([chain.fk(row) for row in q])

    rows = follow(chain, targets, q[0] + 0.05)

    assert not isinstance(rows, Stalled)
    assert rows.shape == (60, 3)
    assert np.abs(np.diff(rows, axis=0)).max() < 0.1
    for row, target in zip(rows, targets, strict=True):
        assert miss(chain, row, target) < 1e-3


def test_a_pose_the_limits_keep_out_of_reach_is_played_at_the_closest_joints() -> None:
    chain = planar(0.5, 0.4, low=-math.pi, high=math.pi)
    limited = Chain(
        (
            chain.joints[0],
            Joint("j2", chain.joints[1].origin, Z, -0.3, 0.3),
        ),
        chain.tool,
    )
    target = chain.fk(np.array([0.2, 0.8]))
    anything = Tolerance(position_m=1.0, rotation_rad=10.0)

    rows = follow(limited, target[None], np.array([0.0, 0.0]), band=anything)

    assert not isinstance(rows, Stalled)
    weights = np.r_[1.0, 1.0, TOLERANCE.position_m / TOLERANCE.rotation_rad]

    def cost(q: np.ndarray) -> float:
        end = limited.fk(q)
        heading = math.atan2(end[1, 0], end[0, 0]) - math.atan2(target[1, 0], target[0, 0])
        error = np.r_[target[:2, 3] - end[:2, 3], (heading + math.pi) % (2 * math.pi) - math.pi]
        return float(np.sum((weights * error) ** 2))

    grid = np.linspace(-math.pi, math.pi, 361)
    best = min(cost(np.array([q1, q2])) for q1 in grid for q2 in np.linspace(-0.3, 0.3, 61))
    assert cost(rows[0]) <= best * 1.01 + 1e-9
    assert abs(rows[0][1]) == pytest.approx(0.3)


def test_a_wrist_at_its_stop_stalls_naming_the_joint_and_the_pose_is_reachable_the_other_way() -> (
    None
):
    chain = planar(0.3, low=-3.14, high=3.14)
    angles = np.linspace(-3.1, -3.4, 30)
    targets = np.array([chain.fk(np.array([angle])) for angle in angles])

    stalled = follow(chain, targets, np.array([-3.1]))

    assert isinstance(stalled, Stalled)
    assert stalled.joint == 0
    assert stalled.joints[0] == pytest.approx(-3.14)
    assert stalled.reachable_elsewhere
    assert 0 < stalled.tick < 29
    assert np.linalg.norm(stalled.error[3:]) >= math.radians(0.5)


def test_a_pose_beyond_the_reach_stalls_with_no_other_way() -> None:
    chain = planar(0.3, 0.2)

    stalled = follow(chain, along_x(0.9, 0.9, 1), np.array([0.3, 0.3]))

    assert isinstance(stalled, Stalled)
    assert stalled.tick == 0
    assert not stalled.reachable_elsewhere
    assert np.linalg.norm(stalled.error[:3]) == pytest.approx(0.4, abs=0.02)


def test_a_pose_just_past_the_reach_is_played_at_the_closest_joints_within_the_band() -> None:
    chain = planar(0.3, 0.2, 0.1)
    path = along_x(0.5, 0.602, 20)

    rows = follow(chain, path, np.array([0.2, -0.4, 0.2]))

    assert not isinstance(rows, Stalled)
    assert TOLERANCE.position_m < miss(chain, rows[-1], path[-1]) < BAND.position_m


def test_a_pose_past_the_reach_by_more_than_the_band_stalls_where_the_miss_crosses_it() -> None:
    chain = planar(0.3, 0.2, 0.1)

    stalled = follow(chain, along_x(0.5, 0.62, 400), np.array([0.2, -0.4, 0.2]))

    assert isinstance(stalled, Stalled)
    assert np.linalg.norm(stalled.error[:3]) == pytest.approx(BAND.position_m, abs=1e-3)
    assert 0 < stalled.tick < 399


def test_turning_a_full_turn_joint_a_little_past_its_stop_is_not_another_way() -> None:
    chain = planar(0.3, low=-10.0, high=10.0)
    targets = np.array([chain.fk(np.array([angle])) for angle in np.linspace(9.9, 10.05, 20)])

    stalled = follow(chain, targets, np.array([9.9]))

    assert isinstance(stalled, Stalled)
    assert stalled.joint == 0
    assert not stalled.reachable_elsewhere


def test_closest_reports_the_miss_at_the_last_pose_not_where_the_band_was_crossed() -> None:
    chain = planar(0.3, 0.2, 0.1)
    path = along_x(0.5, 0.7, 400)
    stalled = follow(chain, path, np.array([0.2, -0.4, 0.2]))
    assert isinstance(stalled, Stalled)

    at_target = closest(chain, path[stalled.tick :], stalled)

    assert at_target.tick == 399
    assert np.linalg.norm(at_target.error[:3]) == pytest.approx(0.1, abs=0.01)
    assert np.linalg.norm(stalled.error[:3]) == pytest.approx(BAND.position_m, abs=1e-3)


def test_closest_keeps_the_stall_when_the_path_comes_back_within_the_band_of_its_last_pose() -> (
    None
):
    chain = planar(0.3, 0.2, 0.1)
    out_and_back = np.concatenate([along_x(0.5, 0.7, 200), along_x(0.7, 0.55, 200)])
    stalled = follow(chain, out_and_back, np.array([0.2, -0.4, 0.2]))
    assert isinstance(stalled, Stalled)

    assert closest(chain, out_and_back[stalled.tick :], stalled) is stalled


def test_a_hand_pose_found_along_a_ramp_where_a_single_jump_stalls() -> None:
    chain = arm()
    start = np.array([0.0, 0.5, 0.5, 0.0, 0.5, 0.0])
    pose = chain.fk(np.array([1.3141, 2.3051, 1.7261, 1.5836, -0.1321, 1.1768]))

    assert isinstance(follow(chain, pose[None], start, band=TOLERANCE), Stalled)
    joints = joints_at(chain, pose, start)

    assert not isinstance(joints, Stalled)
    assert miss(chain, joints, pose) < TOLERANCE.position_m


def test_a_blocked_veto_names_the_joint_and_where_it_stopped() -> None:
    chain = planar(0.3, low=-3.14, high=3.14)
    targets = np.array([chain.fk(np.array([angle])) for angle in np.linspace(-3.1, -3.4, 30)])
    stalled = follow(chain, targets, np.array([-3.1]))
    assert isinstance(stalled, Stalled)
    target, reached = np.zeros(6), np.ones(6)

    veto = blocked_veto(chain, stalled, "arm", 2, 1.5, target, reached)

    assert isinstance(veto, Veto) and isinstance(veto.blocked, Blocked)
    assert veto.blocked.kind == "path_blocked"
    assert (veto.blocked.part, veto.blocked.keyframe, veto.blocked.t) == ("arm", 2, 1.5)
    assert veto.blocked.target is target and veto.blocked.reached is reached
    assert veto.blocked.joint is not None
    assert (veto.blocked.joint.name, veto.blocked.joint.unit) == ("j1", "rad")
    assert veto.blocked.joint.limit == pytest.approx(-3.14)
    assert veto.reason.startswith(
        "arm, keyframe 2 at t=1.50 s: refused. On this move the hand stops "
    )
    assert veto.reason.endswith(
        "short of the target. The arm could hold the target in another posture, but not by moving "
        "straight from this one."
    )


def test_a_blocked_veto_for_a_pose_no_posture_reaches_is_unreachable() -> None:
    chain = planar(0.3, 0.2)
    stalled = follow(chain, along_x(0.9, 0.9, 1), np.array([0.3, 0.3]))
    assert isinstance(stalled, Stalled)

    veto = blocked_veto(chain, stalled, "left_arm", 1, 0.0, np.zeros(6), np.zeros(6))

    assert veto.blocked is not None and veto.blocked.kind == "unreachable"
    assert veto.blocked.joint is None
    assert veto.reason.endswith("No arm posture reaches the target.")


def test_a_blocked_veto_gives_a_prismatic_limit_in_metres() -> None:
    slide = Chain((Joint("slide", np.eye(4), X, 0.0, 0.4, "prismatic"),))
    stalled = Stalled(3, np.array([0.39]), np.zeros(6), 0, True)

    veto = blocked_veto(slide, stalled, "base", 1, 0.8, np.zeros(1), np.zeros(1))

    assert veto.blocked is not None and veto.blocked.joint is not None
    assert (veto.blocked.joint.unit, veto.blocked.joint.limit) == ("m", 0.4)


def test_a_blocked_veto_says_the_embodiments_note_after_its_own_sentence() -> None:
    stalled = Stalled(3, np.array([0.39]), np.zeros(6), 0, False)
    slide = Chain((Joint("slide", np.eye(4), X, 0.0, 0.4, "prismatic"),))

    veto = blocked_veto(slide, stalled, "base", 1, 0.8, np.zeros(1), np.zeros(1), "Hold still.")

    assert veto.reason.endswith("No arm posture reaches the target. Hold still.")


def test_a_curve_gives_the_last_tick_of_the_keyframe_a_tick_heads_for() -> None:
    times = np.arange(1, 11) / 4
    curve = Curve(
        times,
        np.zeros((10, 1)),
        np.zeros(1),
        2.5,
        knots=np.array([0.0, 1.0, 2.5]),
    )

    assert [curve.keyframe_end(tick) for tick in (0, 3, 4, 9)] == [(1, 3), (1, 3), (2, 9), (2, 9)]
