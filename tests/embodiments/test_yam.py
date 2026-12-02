from __future__ import annotations

import math
import urllib.request

import mujoco
import numpy as np
import pytest

from rua.embodiments import assets
from rua.embodiments.yam import (
    ARM_JOINTS,
    GRIPPER_OPEN_M,
    HAND_FROM_TCP,
    HAND_POINT_IN_TCP,
    YamEmbodiment,
)
from rua.embodiments.yam_sim import HOME_Q, PHYSICS_STEPS_PER_TICK, RATE, YamReach, yam_contract
from rua.environment.code.yam_cameras import YamCameras
from rua.environment.control import Call, Curve, Settings, Veto, parse, through, too_fast
from rua.environment.orientation import euler_to_xyzw, xyzw_to_matrix

pytestmark = pytest.mark.yam

HOME_STATE = np.array([*HOME_Q, GRIPPER_OPEN_M])


def state(q, opening=GRIPPER_OPEN_M):
    return {"observation/state": np.array([*q, opening])}


def plan(yam, keyframes, measured):
    spec = yam.spec()
    start = spec.flatten(measured)
    call = parse(keyframes, None, spec=spec, start=start, settings=Settings(), rate=RATE)
    assert isinstance(call, Call), call
    return through(call, start, spec, RATE, "keyframes")


def realize(yam, curve, q, opening=GRIPPER_OPEN_M):
    """``realize`` from the arm at ``q``: the embodiment reads its joints from ``measure``."""
    return yam.realize(curve, yam.measure(state(q, opening)))


def final_hand(yam, rows):
    return yam.measure(state(rows[-1][:ARM_JOINTS]))["arm"]


def through_one(target, seconds=1 / RATE):
    """A one-keyframe curve whose single setpoint is ``target``: the arm's values and the grip."""
    poses = np.append(target, 0.0)[None]
    knots = np.array([0.0, seconds])
    return Curve(np.array([seconds]), poses, np.zeros(poses.shape[1]), seconds, knots)


def home_measured(yam):
    return yam.measure(state(HOME_Q))


def test_home_reads_as_the_documented_hand_pose(yam):
    measured = yam.measure(state(HOME_Q))
    assert measured["arm"][:3] == pytest.approx([0.30, 0.0, 0.12], abs=1e-3)
    assert measured["arm"][3:6] == pytest.approx([math.pi, 0.0, 0.0], abs=1e-3)
    assert measured["gripper"][0] == pytest.approx(0.0, abs=1e-3)


def test_measure_matches_mujoco_forward_kinematics(yam):
    model = mujoco.MjModel.from_xml_path(str(assets.menagerie("i2rt_yam") / "yam.xml"))
    data = mujoco.MjData(model)
    q = np.array([0.3, 1.2, 1.4, -0.4, 0.2, 0.5])
    data.qpos[:ARM_JOINTS] = q
    mujoco.mj_kinematics(model, data)
    site = model.site("tcp_site").id
    tcp = data.site_xmat[site].reshape(3, 3)
    expected = data.site_xpos[site] + tcp @ HAND_POINT_IN_TCP
    position, rotation = yam.hand_pose(q)
    assert position == pytest.approx(expected, abs=1e-12)
    assert rotation == pytest.approx(tcp @ HAND_FROM_TCP, abs=1e-12)
    assert yam.measure(state(q))["arm"][:3] == pytest.approx(expected, abs=1e-6)


def test_measured_grip_is_zero_open_and_one_closed(yam):
    assert yam.measure(state(HOME_Q, opening=GRIPPER_OPEN_M))["gripper"][0] == pytest.approx(0.0)
    assert yam.measure(state(HOME_Q, opening=0.0))["gripper"][0] == pytest.approx(1.0)


@pytest.mark.parametrize("reference", ["ee_abs", "ee_delta", "joint_abs"])
def test_the_reference_sets_the_arms_space_and_the_gripper_is_always_grip(reference):
    spec = YamEmbodiment(reference).spec()

    assert spec.robot_class == "single_arm"
    assert spec.reference == reference
    assert [(part.name, part.space) for part in spec.parts] == [
        ("arm", reference),
        ("gripper", "grip"),
    ]


def test_the_joint_reference_names_the_joints_j1_to_j6(yam_joints):
    arm = yam_joints.spec().parts[0]

    assert [dim.name for dim in arm.dims] == [f"j{i}" for i in range(1, 7)]
    assert yam_joints.measure(state(HOME_Q))["arm"] == pytest.approx(HOME_Q)


def test_an_unknown_reference_is_refused():
    with pytest.raises(ValueError, match="reference"):
        YamEmbodiment("hand")  # type: ignore[arg-type]


def test_report_gives_joints_in_degrees_beside_a_hand_pose_and_the_pose_beside_joints(
    yam, yam_joints
):
    joints = yam.report(state(HOME_Q))["arm"]["joints"]
    pose = yam_joints.report(state(HOME_Q))["arm"]["pose"]

    assert joints == {
        f"j{i + 1}": pytest.approx(math.degrees(v), abs=0.05) for i, v in enumerate(HOME_Q)
    }
    assert pose["x"] == pytest.approx(0.30, abs=1e-3)
    assert pose["roll"] == pytest.approx(180.0, abs=0.1)


def test_ik_round_trip_over_random_postures(yam):
    rng = np.random.default_rng(0)
    low, high = yam.joint_limits
    margin = 0.15
    checked = 0
    for _ in range(200):
        q = rng.uniform(low + margin, high - margin)
        target = yam.measure(state(q))["arm"]
        rows = realize(yam, through_one(target), q + rng.normal(0, 0.05, ARM_JOINTS), 0.0)
        if isinstance(rows, Veto):
            assert "self-collision" in rows.reason, rows.reason
            continue
        got = yam.measure(state(rows[0][:ARM_JOINTS]))["arm"]
        assert np.abs(got[:3] - target[:3]).max() < 1e-4
        rotation_error = (
            xyzw_to_matrix(euler_to_xyzw(*got[3:6])) @ xyzw_to_matrix(euler_to_xyzw(*target[3:6])).T
        )
        assert math.degrees(math.acos(np.clip((np.trace(rotation_error) - 1) / 2, -1, 1))) < 0.1
        checked += 1
        if checked == 50:
            break
    assert checked == 50


def test_hand_axes_follow_ros(yam):
    start = home_measured(yam)["arm"]
    for axis, offset in ((0, 0.05), (1, 0.08), (2, 0.03)):
        keyframes = [{"t": 2.0, "arm": {["x", "y", "z"][axis]: start[axis] + offset}}]
        curve = plan(yam, keyframes, home_measured(yam))
        rows = realize(yam, curve, HOME_Q)
        assert not isinstance(rows, Veto), rows
        moved = final_hand(yam, rows) - start
        expected = np.zeros(6)
        expected[axis] = offset
        assert moved[:3] == pytest.approx(expected[:3], abs=1e-4)


def test_joint_curve_through_a_colliding_posture_vetoes_with_the_link_pair(yam_joints):
    collide = np.array([1.85, 2.9, 0.2, -0.41, -1.3, -1.28])
    veto = realize(yam_joints, through_one(collide), collide)
    assert isinstance(veto, Veto)
    assert veto.reason.startswith("arm, keyframe 1: self-collision between")
    assert "link_4" in veto.reason
    assert "t=0.07 s" in veto.reason


def test_joint_limit_veto_names_the_part_the_keyframe_the_joint_and_the_time(yam_joints):
    target = np.array([4.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    veto = realize(yam_joints, through_one(target), target)
    assert isinstance(veto, Veto)
    assert veto.reason.startswith("arm, keyframe 1: j1 would reach")
    assert "t=0.07 s" in veto.reason


def test_hand_past_a_wrist_limit_vetoes_the_joint(yam):
    curve = plan(yam, [{"t": 2.0, "arm": {"yaw": 143}}], home_measured(yam))
    veto = realize(yam, curve, HOME_Q)
    assert isinstance(veto, Veto)
    assert "j6" in veto.reason


def test_out_of_reach_vetoes_and_says_so(yam):
    corner = np.array([0.6, 0.6, 0.8, math.pi, 0.0, 0.0])
    veto = realize(yam, through_one(corner), HOME_Q)
    assert isinstance(veto, Veto)
    assert veto.reason.startswith("arm, keyframe 1: ")
    assert "out of reach" in veto.reason


def test_joint_speed_veto_reports_a_time_that_passes(yam):
    far = home_measured(yam)["arm"].copy()
    far[1] += 0.15
    veto = realize(yam, through_one(far), HOME_Q)
    assert isinstance(veto, Veto)
    assert veto.reason.startswith("arm, keyframe 1: j")
    assert veto.min_duration_s is not None
    slower = through_one(far, seconds=veto.min_duration_s)
    assert not isinstance(realize(yam, slower, HOME_Q), Veto)


def test_rows_carry_six_joints_and_a_gripper_command(yam):
    curve = plan(yam, [{"t": 1.0, "gripper": 1.0}], home_measured(yam))
    rows = realize(yam, curve, HOME_Q)
    assert rows.shape == (len(curve.times), 7)
    assert rows[0, 6] < 0.041
    assert rows[-1, 6] == pytest.approx(0.0)


def test_joint_curve_rows_equal_the_curve(yam_joints):
    measured = home_measured(yam_joints)
    curve = plan(yam_joints, [{"t": 1.0, "arm": {"j1": 20.0, "j2": 100.0}}], measured)
    rows = realize(yam_joints, curve, HOME_Q)
    assert rows[:, :6] == pytest.approx(curve.poses[:, :6])
    assert rows[-1, 0] == pytest.approx(math.radians(20.0))
    assert measured["arm"][0] == pytest.approx(0.0, abs=1e-6)


def test_joint_curve_fast_wrist_roll_goes_the_short_way(yam):
    keyframes = [{"t": 2.0, "arm": {"yaw": 85}}, {"t": 4.0, "arm": {"yaw": -85}}]
    curve = plan(yam, keyframes, home_measured(yam))
    assert not isinstance(too_fast(curve, yam.spec()), Veto)
    rows = realize(yam, curve, HOME_Q)
    assert not isinstance(rows, Veto), rows
    assert abs(np.diff(rows[:, 5]).max()) < 0.6


def run_ticks(env, q, grip_ctrl, ticks):
    for _ in range(ticks):
        obs, *_ = env.step(np.append(q, grip_ctrl))
    return obs


def test_reach_reset_places_the_cube_where_asked(reach):
    _, info = reach.reset(options={"cube_xy": [0.3, 0.1]})
    assert info["privileged"]["cube_pos"][:2] == pytest.approx([0.3, 0.1], abs=1e-3)
    assert info["privileged"]["cube_pos"][2] == pytest.approx(0.01, abs=2e-3)


def test_reach_observation_has_two_cameras_and_state_only(reach):
    obs, _ = reach.reset()
    assert set(obs) == {"observation/front", "observation/wrist", "observation/state"}
    assert obs["observation/front"].shape == (256, 256, 3)
    assert obs["observation/state"].shape == (7,)


def test_reach_uses_a_whole_number_of_physics_steps_per_tick(reach):
    assert reach.physics_timestep * PHYSICS_STEPS_PER_TICK == pytest.approx(1 / RATE)


def test_joint_command_held_for_two_seconds_is_tracked_within_a_degree(reach):
    target = np.array(HOME_Q) + np.array([0.3, -0.2, -0.2, 0.2, 0.0, 0.3])
    obs = run_ticks(reach, target, 0.041, 2 * RATE)
    error = np.degrees(np.abs(obs["observation/state"][:ARM_JOINTS] - target))
    assert error.max() < 1.0


def test_grip_one_closes_the_fingers_and_zero_opens_them(reach):
    closed = run_ticks(reach, HOME_Q, 0.0, 30)["observation/state"][6]
    assert closed < 0.003
    opened = run_ticks(reach, HOME_Q, 0.041, 30)["observation/state"][6]
    assert opened > 0.035


def test_reach_truncates_after_max_steps():
    env = YamReach(max_steps=3, image_size=32)
    try:
        env.reset()
    except Exception as error:
        pytest.skip(f"no OpenGL backend ({error})")
    flags = [env.step(np.append(HOME_Q, 0.041))[3] for _ in range(3)]
    assert flags == [False, False, True]
    env.close()


def test_a_corrupted_cached_file_is_downloaded_again(tmp_path, monkeypatch):
    source = assets.menagerie("i2rt_yam")
    monkeypatch.setenv("RUA_ASSET_DIR", str(tmp_path))
    cached = tmp_path / "menagerie" / assets.MENAGERIE_SHA / "i2rt_yam"
    (cached / "assets").mkdir(parents=True)
    for name in assets.MANIFEST["i2rt_yam"]:
        (cached / name).write_bytes((source / name).read_bytes())
    (cached / "yam.xml").write_text("corrupted")
    assets.menagerie("i2rt_yam")
    assert (cached / "yam.xml").read_bytes() == (source / "yam.xml").read_bytes()


def test_a_download_with_the_wrong_hash_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("RUA_ASSET_DIR", str(tmp_path))

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"not the pinned file"

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Response())
    with pytest.raises(RuntimeError, match="sha256"):
        assets.menagerie("i2rt_yam")
    assert not list(tmp_path.rglob("*.xml"))


def test_the_contract_states_the_front_camera_pose_the_sim_renders(reach):
    obs, _ = reach.reset(seed=0)
    rendered = YamCameras(reach)(obs)

    features = yam_contract()["features"]
    assert features["observation/front"]["camera"]["mount"] == "world"
    np.testing.assert_allclose(
        features["observation/front"]["camera"]["pose"], rendered["front"]["pose"], atol=1e-6
    )
    assert features["observation/wrist"]["camera"] == {"mount": "wrist"}
