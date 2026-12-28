from __future__ import annotations

import math

import numpy as np
import pytest

from rua.direct import Call, Refusal, parse, read_settings
from rua.orientation import euler_to_xyzw, xyzw_to_matrix
from tests.direct.conftest import RATE, arm_spec, base_spec

SETTINGS = read_settings({"rotation": "euler"})


def run(keyframes, spec, start, settings=SETTINGS, note=None):
    return parse(keyframes, note, spec=spec, start=start, settings=settings, rate=RATE)


def as_call(result) -> Call:
    assert isinstance(result, Call), result
    return result


def test_spec_example_carries_unnamed_dimensions(spec, start):
    call = as_call(
        run(
            [
                {"t": 1.5, "arm": {"z": 0.25}},
                {"t": 3.0, "arm": {"x": 0.45, "y": 0.10}},
                {"t": 4.0},
                {"t": 5.0, "arm": {"z": 0.12}, "gripper": 1.0},
            ],
            spec,
            start,
        )
    )
    assert call.times.tolist() == [1.5, 3.0, 4.0, 5.0]
    assert call.targets[0, :3].tolist() == [0.30, 0.0, 0.25]
    assert call.targets[1, :3].tolist() == [0.45, 0.10, 0.25]
    assert call.targets[2].tolist() == call.targets[1].tolist()
    assert call.targets[:3, 6].tolist() == [0.0, 0.0, 0.0]
    assert call.targets[3].tolist()[:3] == [0.45, 0.10, 0.12]
    assert call.targets[3, 6] == 1.0


def test_a_keyframe_moves_the_arm_and_the_gripper_together(spec, start):
    call = as_call(run([{"t": 2.0, "arm": {"z": 0.2}, "gripper": 1.0}], spec, start))
    assert call.targets[0].tolist() == [0.30, 0.0, 0.2, 0.0, 0.0, 0.0, 1.0]
    assert call.named == {"arm", "gripper"}


def test_an_unnamed_part_holds_its_start_value(spec, start):
    held = start.copy()
    held[6] = 0.6
    call = as_call(run([{"t": 1.0, "arm": {"x": 0.4}}, {"t": 2.0, "arm": {"x": 0.5}}], spec, held))
    assert call.targets[:, 6].tolist() == [0.6, 0.6]
    assert call.named == {"arm"}


def test_null_parts_and_dimensions_hold(spec, start):
    keyframes = [{"t": 1.0, "arm": {"x": 0.4, "y": None, "z": None}, "gripper": None}]
    call = as_call(run(keyframes, spec, start))
    assert call.targets[0].tolist() == [0.4, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0]
    assert call.named == {"arm"}
    assert as_call(run([{"t": 1.0, "arm": None}], spec, start)).named == frozenset()


def test_ee_delta_offsets_are_from_the_call_start():
    spec = arm_spec("ee_delta")
    start = np.array([0.30, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0])
    call = as_call(run([{"t": 1, "arm": {"z": 0.1}}, {"t": 2, "arm": {"z": 0.2}}], spec, start))
    assert call.targets[:, 2] == pytest.approx([0.22, 0.32])


def test_ee_delta_unnamed_offset_carries(spec, start):
    spec = arm_spec("ee_delta")
    call = as_call(run([{"t": 1, "arm": {"z": 0.1}}, {"t": 2, "arm": {"x": 0.05}}], spec, start))
    assert call.targets[1, :3] == pytest.approx([0.35, 0.0, 0.22])


def test_ee_delta_leaves_the_gripper_absolute(start):
    call = as_call(run([{"t": 1, "gripper": 0.7}], arm_spec("ee_delta"), start))
    assert call.targets[0, 6] == 0.7


def test_angles_arrive_in_degrees_and_leave_in_radians(spec, start):
    call = as_call(run([{"t": 1, "arm": {"yaw": 90}}], spec, start))
    assert call.targets[0, 5] == pytest.approx(math.pi / 2)


def test_ee_delta_rotation_composes_in_the_base_frame():
    turned = np.array([0.3, 0.0, 0.1, 0.0, 0.0, math.pi / 2, 0.0])
    call = as_call(run([{"t": 1, "arm": {"roll": 90}}], arm_spec("ee_delta"), turned))
    got = xyzw_to_matrix(euler_to_xyzw(*call.targets[0, 3:6]))
    expect = xyzw_to_matrix(euler_to_xyzw(math.pi / 2, 0, 0)) @ xyzw_to_matrix(
        euler_to_xyzw(0, 0, math.pi / 2)
    )
    assert got == pytest.approx(expect, abs=1e-9)
    added = xyzw_to_matrix(euler_to_xyzw(math.pi / 2, 0, math.pi / 2))
    assert not np.allclose(got, added)


def test_ee_delta_yaw_adds_to_yaw(start):
    call = as_call(run([{"t": 1, "arm": {"yaw": 30}}], arm_spec("ee_delta"), start))
    assert np.degrees(call.targets[0, 5]) == pytest.approx(30)


def test_angle_takes_the_shortest_arc(spec, start):
    call = as_call(
        run(
            [
                {"t": 1, "arm": {"yaw": 170}},
                {"t": 2, "arm": {"yaw": -170}},
                {"t": 3, "arm": {"yaw": 160}},
            ],
            spec,
            start,
        )
    )
    assert np.degrees(call.targets[:, 5]) == pytest.approx([170, 190, 160])


def test_any_finite_angle_is_accepted(spec, start):
    call = as_call(run([{"t": 1, "arm": {"yaw": 720.0}}], spec, start))
    assert call.targets[0, 5] == pytest.approx(0.0, abs=1e-12)


def test_per_tick_gives_one_tick_per_keyframe(spec, start):
    settings = read_settings(dict(path_density="per_tick"))
    keyframes = [{"arm": {"x": 0.31}}, {"arm": {"x": 0.32}}, {"arm": {"x": 0.33}}]
    call = as_call(run(keyframes, spec, start, settings))
    assert call.times == pytest.approx([1 / RATE, 2 / RATE, 3 / RATE])


@pytest.mark.parametrize(
    ("keyframes", "settings", "mention"),
    [
        ([], SETTINGS, "empty"),
        ([{"t": 1, "arm": {"x": float("nan")}}], SETTINGS, "arm x"),
        ([{"t": 1, "arm": {"z": float("inf")}}], SETTINGS, "arm z"),
        ([{"t": 1, "arm": {"x": "far"}}], SETTINGS, "arm x"),
        ([{"t": 1, "arm": 0.3}], SETTINGS, "arm must be an object"),
        ([{"t": 1, "gripper": {"grip": 1}}], SETTINGS, "bare number"),
        ([{"t": 1, "gripper": float("nan")}], SETTINGS, "gripper grip"),
        ([{"arm": {"x": 0.3}}], SETTINGS, "keyframe 1: t is required"),
        (
            [{"t": 1, "arm": {"x": 0.3}}, {"arm": {"x": 0.4}}],
            SETTINGS,
            "keyframe 2: t is required",
        ),
        ([{"t": 0, "arm": {"x": 0.3}}], SETTINGS, "t=0"),
        ([{"t": 2, "arm": {"x": 0.3}}, {"t": 2, "arm": {"x": 0.4}}], SETTINGS, "keyframe 2: t=2"),
        ([{"t": -1, "arm": {"x": 0.3}}], SETTINGS, "t=-1"),
        ([{"t": 1, "arm": {"x": 0.3}}] * 3, read_settings(dict(max_keyframes=2)), "3 keyframes"),
        ([{"t": 1, "arm": {"x": 5.0}}], SETTINGS, "arm x=5"),
        ([{"t": 1, "gripper": 1.5}], SETTINGS, "gripper grip=1.5"),
        ([{"t": 1, "arm": {"x": 0.3}}, {"t": 2, "arm": {"z": 0.7}}], SETTINGS, "keyframe 2"),
        (
            [{"t": 1, "arm": {"x": 0.3}}],
            read_settings(dict(path_density="per_tick")),
            "t is not allowed",
        ),
        ([{"t": 1, "wrist": {"x": 0.3}}], SETTINGS, "keyframe 1: unknown part 'wrist'"),
        ([{"t": 1, "arm": {"wrist": 0.3}}], SETTINGS, "keyframe 1: arm has no dimension 'wrist'"),
    ],
)
def test_bad_calls_are_refused_naming_the_fault(spec, start, keyframes, settings, mention):
    result = run(keyframes, spec, start, settings)
    assert isinstance(result, Refusal)
    assert mention in result.reason


def test_an_ee_delta_that_leaves_the_range_is_refused(start):
    result = run([{"t": 1, "arm": {"z": 0.7}}], arm_spec("ee_delta"), start)
    assert isinstance(result, Refusal)
    assert "arm z=0.82" in result.reason


def test_a_base_velocity_outside_its_range_is_refused():
    start = np.zeros(2)
    result = run([{"t": 1, "base": {"vx": 0.9}}], base_spec(), start)
    assert isinstance(result, Refusal)
    assert "base vx" in result.reason


def test_the_keyframe_cap_does_not_apply_per_tick(spec, start):
    settings = read_settings(dict(path_density="per_tick", max_keyframes=2))
    assert isinstance(run([{"arm": {"x": 0.3}}] * 5, spec, start, settings), Call)


def test_settings_default_to_one_frame_per_camera_and_ten_keyframes():
    assert SETTINGS["frame_history"] == (0,)
    assert SETTINGS["max_keyframes"] == 10
    assert SETTINGS["observe"] is False


def test_observe_marks_keyframes_once_observe_is_on(spec, start):
    keyframes = [{"t": 1.0, "observe": True}, {"t": 2.0, "observe": None}, {"t": 3.0}]
    call = as_call(run(keyframes, spec, start, read_settings({"observe": True})))
    assert call.observe == (True, False, False)
    assert call.named == frozenset()


def test_observe_is_an_unknown_key_while_observe_is_off(spec, start):
    refusal = run([{"t": 1.0, "observe": True}], spec, start)
    assert isinstance(refusal, Refusal)
    assert refusal.reason.startswith("keyframe 1: unknown part 'observe'.")


def test_observe_must_be_a_boolean(spec, start):
    refusal = run([{"t": 1.0, "observe": 1}], spec, start, read_settings({"observe": True}))
    assert isinstance(refusal, Refusal)
    assert refusal.reason == "keyframe 1: observe must be true, false or null, got 1."


def test_at_most_five_keyframes_of_a_call_may_observe(spec, start):
    settings = read_settings({"observe": True})
    five = [{"t": i + 1.0, "observe": True} for i in range(5)]
    assert as_call(run([*five, {"t": 6.0, "observe": False}], spec, start, settings))
    refusal = run([*five, {"t": 6.0, "observe": True}], spec, start, settings)
    assert isinstance(refusal, Refusal)
    assert refusal.reason.startswith("keyframe 6: observe is set on more than 5 keyframes.")


def test_a_variable_opts_into_observed_keyframes():
    assert read_settings(environ={"RUA_DC_OBSERVE": "1"})["observe"] is True
    with pytest.raises(ValueError, match="RUA_DC_OBSERVE='5'"):
        read_settings(environ={"RUA_DC_OBSERVE": "5"})


def test_a_variable_opts_into_motion_frames():
    settings = read_settings(environ={"RUA_DC_FRAME_HISTORY": "-14,-7,0"})
    assert settings["frame_history"] == (-14, -7, 0)


def test_one_variable_per_setting_and_code_beats_the_variable():
    environ = {
        "RUA_DC_PATH_DENSITY": "per_tick",
        "RUA_DC_FRAME_HISTORY": "-1, -0.5, 0",
        "RUA_DC_FRAME_UNIT": "seconds",
        "RUA_DC_RENDER_ON_REPLY": "yes",
        "RUA_DC_RENDER_LEAD": "8",
        "RUA_DC_MAX_CALL_S": "4",
        "RUA_DC_MAX_KEYFRAMES": "8",
        "RUA_DC_NOTES": "0",
        "RUA_DC_SETTLE": "1",
        "RUA_DC_DESCRIBE_CAMERAS": "off",
        "RUA_DC_OBSERVE": "1",
        "RUA_DC_ROTATION": "euler",
        "RUA_DC_GIMBAL_NOTE": "no",
        "RUA_DC_OVERVIEW_PLACEMENT": "system",
        "RUA_MAX_TRIES": "10",
        "RUA_DC_VIDEO_NATIVE": "1",
    }
    assert read_settings(environ=environ) == {
        "path_density": "per_tick",
        "frame_history": (-1.0, -0.5, 0.0),
        "frame_unit": "seconds",
        "render_on_reply": True,
        "render_lead": 8,
        "max_call_s": 4.0,
        "max_keyframes": 8,
        "notes": False,
        "settle": True,
        "describe_cameras": False,
        "observe": True,
        "rotation": "euler",
        "gimbal_note": False,
        "overview_placement": "system",
        "max_tries": 10,
        "video_native": True,
    }
    settings = read_settings({"notes": True, "max_call_s": 2}, environ)
    assert settings["notes"] is True
    assert settings["max_call_s"] == 2.0
    assert settings["max_keyframes"] == 8


@pytest.mark.parametrize(
    ("overrides", "environ", "mention"),
    [
        ({}, {"RUA_DC_MAX_CALL_S": "soon"}, "RUA_DC_MAX_CALL_S"),
        ({"render_lead": -1}, {}, "render_lead"),
        ({}, {"RUA_DC_NOTES": "maybe"}, "RUA_DC_NOTES"),
        ({}, {"RUA_DC_FRAME_HISTORY": "-3,x"}, "RUA_DC_FRAME_HISTORY"),
        ({}, {"RUA_DC_PATH_DENSITY": "dense"}, "RUA_DC_PATH_DENSITY"),
        ({}, {"RUA_DC_FRAME_HISTORY": "-3,-1"}, "frame_history"),
        ({}, {"RUA_DC_OBSERV": "1"}, "RUA_DC_OBSERV"),
        ({}, {"RUA_DC_MAX_TRIES": "3"}, "RUA_DC_MAX_TRIES"),
        ({"obsrve": True}, {}, "obsrve"),
        ({"notes": 2}, {}, "notes"),
        ({"max_keyframes": 0}, {}, "max_keyframes"),
    ],
)
def test_a_bad_setting_is_refused_naming_it(overrides, environ, mention):
    with pytest.raises(ValueError, match=mention):
        read_settings(overrides, environ)


def test_a_first_keyframe_at_t_zero_is_refused_with_the_reason(spec, start):
    refusal = run([{"t": 0, "arm": {"x": 0.3}}, {"t": 2.0, "arm": {"x": 0.5}}], spec, start)

    assert isinstance(refusal, Refusal)
    assert "keyframe 1: t=0 must be above 0" in refusal.reason
    assert "call start, where the robot already is" in refusal.reason


def test_a_grip_and_an_arm_the_call_sets_start_from_their_last_command(spec, start):
    measured = start.copy()
    measured[6] = 0.41
    held = measured.copy()
    held[[2, 6]] = [0.13, 1.0]
    keyframes = [{"t": 1.0, "arm": {"z": 0.2}, "gripper": 1.0}]
    call = as_call(
        parse(keyframes, None, spec=spec, start=measured, held=held, settings=SETTINGS, rate=RATE)
    )
    assert call.start[6] == 1.0
    assert call.start[2] == 0.13
