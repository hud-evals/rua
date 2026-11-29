from __future__ import annotations

import math

import numpy as np
import pytest

from rua.environment.control import Call, Refusal, Settings, parse
from rua.environment.orientation import euler_to_xyzw, xyzw_to_matrix
from tests.control.conftest import RATE


def run(tool, waypoints, hand, start, settings=Settings(), note=None):
    return parse(tool, waypoints, note, space=hand, start=start, settings=settings, rate=RATE)


def as_call(result) -> Call:
    assert isinstance(result, Call), result
    return result


def test_spec_example_carries_unnamed_dimensions(hand, start):
    call = as_call(
        run(
            "move_to",
            [
                {"t": 1.5, "z": 0.25},
                {"t": 3.0, "x": 0.45, "y": 0.10},
                {"t": 4.0},
                {"t": 5.0, "z": 0.12, "grip": 1.0},
            ],
            hand,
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


def test_move_by_offsets_are_from_the_call_start(hand, start):
    call = as_call(run("move_by", [{"t": 1, "z": 0.1}, {"t": 2, "z": 0.2}], hand, start))
    assert call.targets[:, 2] == pytest.approx([start[2] + 0.1, start[2] + 0.2])


def test_move_by_unnamed_offset_carries(hand, start):
    call = as_call(run("move_by", [{"t": 1, "z": 0.1}, {"t": 2, "x": 0.05}], hand, start))
    assert call.targets[1, :3] == pytest.approx([0.35, 0.0, start[2] + 0.1])


def test_move_by_grip_is_absolute(hand, start):
    call = as_call(run("move_by", [{"t": 1, "grip": 0.7}], hand, start))
    assert call.targets[0, 6] == 0.7


def test_angles_arrive_in_degrees_and_leave_in_radians(hand, start):
    call = as_call(run("move_to", [{"t": 1, "yaw": 90}], hand, start))
    assert call.targets[0, 5] == pytest.approx(math.pi / 2)


def test_move_by_rotation_composes_in_the_base_frame(hand):
    turned = np.array([0.3, 0.0, 0.1, 0.0, 0.0, math.pi / 2, 0.0])
    call = as_call(run("move_by", [{"t": 1, "roll": 90}], hand, turned))
    got = xyzw_to_matrix(euler_to_xyzw(*call.targets[0, 3:6]))
    expect = xyzw_to_matrix(euler_to_xyzw(math.pi / 2, 0, 0)) @ xyzw_to_matrix(
        euler_to_xyzw(0, 0, math.pi / 2)
    )
    assert got == pytest.approx(expect, abs=1e-9)
    added = xyzw_to_matrix(euler_to_xyzw(math.pi / 2, 0, math.pi / 2))
    assert not np.allclose(got, added)


def test_move_by_yaw_adds_to_yaw(hand, start):
    call = as_call(run("move_by", [{"t": 1, "yaw": 30}], hand, start))
    assert np.degrees(call.targets[0, 5]) == pytest.approx(30)


def test_angle_takes_the_shortest_arc(hand, start):
    call = as_call(
        run(
            "move_to",
            [{"t": 1, "yaw": 170}, {"t": 2, "yaw": -170}, {"t": 3, "yaw": 160}],
            hand,
            start,
        )
    )
    yaw = np.degrees(call.targets[:, 5])
    assert yaw == pytest.approx([170, 190, 160])


def test_any_finite_angle_is_accepted(hand, start):
    call = as_call(run("move_to", [{"t": 1, "yaw": 720.0}], hand, start))
    assert call.targets[0, 5] == pytest.approx(0.0, abs=1e-12)


def test_omitted_t_uses_default_speed_from_each_range(hand, start):
    settings = Settings()
    call = as_call(run("move_to", [{"x": 0.5}, {"z": 0.12 + 0.30}], hand, start, settings))
    first = 0.2 / (0.1 * 0.7)
    second = 0.30 / (0.1 * 0.6)
    assert call.times == pytest.approx([first, first + second])


def test_omitted_t_on_an_angle_uses_36_degrees_per_second(hand, start):
    call = as_call(run("move_to", [{"yaw": 36}], hand, start))
    assert call.times[0] == pytest.approx(1.0)


def test_omitted_t_without_travel_still_advances(hand, start):
    call = as_call(run("move_to", [{}], hand, start))
    assert call.times[0] == pytest.approx(1 / RATE)


def test_per_tick_gives_one_tick_per_keyframe(hand, start):
    settings = Settings(path_density="per_tick")
    call = as_call(run("move_to", [{"x": 0.31}, {"x": 0.32}, {"x": 0.33}], hand, start, settings))
    assert call.times == pytest.approx([1 / RATE, 2 / RATE, 3 / RATE])


@pytest.mark.parametrize(
    ("waypoints", "tool", "settings", "mention"),
    [
        ([], "move_to", Settings(), "empty"),
        ([{"t": 1, "x": float("nan")}], "move_to", Settings(), "x"),
        ([{"t": 1, "z": float("inf")}], "move_to", Settings(), "z"),
        ([{"t": 1, "x": "far"}], "move_to", Settings(), "x"),
        ([{"t": 0, "x": 0.3}], "move_to", Settings(), "t"),
        ([{"t": 2, "x": 0.3}, {"t": 2, "x": 0.4}], "move_to", Settings(), "t=2"),
        ([{"t": -1, "x": 0.3}], "move_to", Settings(), "t"),
        ([{"t": 1, "x": 0.3}] * 3, "move_to", Settings(max_keyframes=2), "3 keyframes"),
        ([{"t": 1, "x": 5.0}], "move_to", Settings(), "x"),
        ([{"t": 1, "grip": 1.5}], "move_to", Settings(), "grip"),
        ([{"t": 1, "z": 0.7}], "move_by", Settings(), "z"),
        ([{"t": 1, "x": 0.3}], "move_to", Settings(path_density="per_tick"), "t is not allowed"),
        ([{"t": 1, "wrist": 0.3}], "move_to", Settings(), "wrist"),
    ],
)
def test_bad_calls_are_refused_naming_the_fault(hand, start, waypoints, tool, settings, mention):
    result = run(tool, waypoints, hand, start, settings)
    assert isinstance(result, Refusal)
    assert mention in result.reason


def test_the_keyframe_cap_does_not_apply_per_tick(hand, start):
    settings = Settings(path_density="per_tick", max_keyframes=2)
    assert isinstance(run("move_to", [{"x": 0.3}] * 5, hand, start, settings), Call)


def test_settings_defaults():
    settings = Settings()
    assert settings.frame_history == (-14, -7, 0)
    assert settings.images_per_reply(2) == 6


def test_settings_from_env_reads_one_value_per_field():
    env = {
        "RUA_DC_PATH_DENSITY": "per_tick",
        "RUA_DC_FRAME_HISTORY": "-1, -0.5, 0",
        "RUA_DC_FRAME_UNIT": "seconds",
        "RUA_DC_MAX_CALL_S": "4",
        "RUA_DC_MAX_KEYFRAMES": "8",
        "RUA_DC_DEFAULT_SPEED": "0.2",
        "RUA_DC_NOTES": "0",
        "RUA_DC_HINDSIGHT": "true",
        "RUA_DC_SETTLE": "1",
    }
    assert Settings.from_env(env) == Settings(
        path_density="per_tick",
        frame_history=(-1.0, -0.5, 0.0),
        frame_unit="seconds",
        max_call_s=4.0,
        max_keyframes=8,
        default_speed=0.2,
        notes=False,
        hindsight=True,
        settle=True,
    )


def test_settings_from_env_keeps_defaults_when_unset():
    assert Settings.from_env({}) == Settings()


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("RUA_DC_MAX_CALL_S", "soon"),
        ("RUA_DC_NOTES", "maybe"),
        ("RUA_DC_FRAME_HISTORY", "-3,x"),
        ("RUA_DC_PATH_DENSITY", "dense"),
        ("RUA_DC_FRAME_HISTORY", "-3,-1"),
    ],
)
def test_settings_from_env_names_the_bad_variable(variable, value):
    with pytest.raises(ValueError, match=variable):
        Settings.from_env({variable: value})


def test_a_first_keyframe_at_t_zero_is_refused_with_the_reason(hand, start):
    refusal = run("move_to", [{"t": 0, "x": 0.3}, {"t": 2.0, "x": 0.5}], hand, start)

    assert isinstance(refusal, Refusal)
    assert "keyframe 1: t=0 must be above 0" in refusal.reason
    assert "call start, where the hand already is" in refusal.reason
