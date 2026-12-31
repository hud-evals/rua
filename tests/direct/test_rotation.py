from __future__ import annotations

import json
import math

import numpy as np
import pytest

from rua.direct import SETTINGS, Axis, Call, Dim, Outcome, Part, Refusal, RobotSpec, parse, render
from rua.orientation import euler_to_xyzw, xyzw_to_euler, xyzw_to_matrix
from tests.direct.conftest import RATE, pose_dims

FRAMES = {
    "identity": (Axis("fingers", (1.0, 0.0, 0.0)), Axis("jaw", (0.0, 1.0, 0.0))),
    "fingers_down": (Axis("fingers", (0.0, 0.0, -1.0)), Axis("jaw", (0.0, 1.0, 0.0))),
    "turned": (Axis("fingers", (0.0, 0.0, 1.0)), Axis("jaw", (-1.0, 0.0, 0.0))),
}


def spec_in(frame: str) -> RobotSpec:
    grip = Part("gripper", "grip", (Dim("grip", "1", 0.0, 1.0, 2.0),))
    arm = Part("arm", "ee_abs", pose_dims(), FRAMES[frame])
    return RobotSpec("single_arm", "ee_abs", (arm, grip))


def measured_rows(spec: RobotSpec, row: np.ndarray) -> dict[str, np.ndarray]:
    return spec.split(row)


def settings_of(fmt: str):
    return {**SETTINGS, "rotation": fmt}


def plan(spec, keyframes, start, fmt, origin=None):
    origins = {"arm": np.asarray(start[3:6] if origin is None else origin)}
    return parse(
        keyframes,
        None,
        spec=spec,
        start=start,
        held=start,
        settings=settings_of(fmt),
        rate=RATE,
        origins=origins,
    )


def reading(spec, row, fmt, origin) -> dict:
    reply = render(
        Outcome("completed", 0, 0.0),
        measured_rows(spec, row),
        {},
        [],
        spec,
        rotation=fmt,
        origins={"arm": np.asarray(origin)},
    )
    return json.loads(reply[0].text)["parts"]["arm"]["pose"]


def native_matrix(row: np.ndarray) -> np.ndarray:
    return xyzw_to_matrix(euler_to_xyzw(*row[3:6]))


def frame_matrix(frame: str) -> np.ndarray:
    first, second = (np.array(axis.direction) for axis in FRAMES[frame])
    return np.column_stack([first, second, np.cross(first, second)])


START = np.array([0.30, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("frame", FRAMES)
def test_euler_zero_points_the_first_axis_along_x_and_the_second_along_y_in_any_part_frame(frame):
    spec = spec_in(frame)
    call = plan(spec, [{"t": 2.0, "arm": {"roll": 0, "pitch": 0, "yaw": 0}}], START, "euler")
    assert isinstance(call, Call), call
    held = native_matrix(call.targets[0]) @ frame_matrix(frame)
    np.testing.assert_allclose(held, np.eye(3), atol=1e-9)


@pytest.mark.parametrize("frame", FRAMES)
def test_euler_reads_back_the_angles_it_was_given_in_any_part_frame(frame):
    spec = spec_in(frame)
    command = {"roll": 30.0, "pitch": -40.0, "yaw": 100.0}
    call = plan(spec, [{"t": 2.0, "arm": command}], START, "euler")
    assert isinstance(call, Call), call
    shown = reading(spec, call.targets[0], "euler", START[3:6])
    assert {name: shown[name] for name in command} == pytest.approx(command, abs=0.11)


@pytest.mark.parametrize("frame", FRAMES)
def test_axes_reads_back_the_arrows_it_was_given_even_at_the_pitch_that_locks_euler(frame):
    spec = spec_in(frame)
    down = {"x": 0.0, "y": 0.0, "z": -1.0}
    sideways = {"x": math.sin(math.radians(100)), "y": math.cos(math.radians(100)), "z": 0.0}
    call = plan(spec, [{"t": 2.0, "arm": {"fingers": down, "jaw": sideways}}], START, "axes")
    assert isinstance(call, Call), call
    shown = reading(spec, call.targets[0], "axes", START[3:6])
    assert shown["fingers"] == pytest.approx(down, abs=1e-3)
    assert shown["jaw"] == pytest.approx(sideways, abs=1e-3)


def test_euler_at_the_locking_pitch_reads_back_a_different_pair_than_it_was_given():
    spec = spec_in("identity")
    call = plan(spec, [{"t": 2.0, "arm": {"roll": 0, "pitch": 90, "yaw": 100}}], START, "euler")
    assert isinstance(call, Call), call
    shown = reading(spec, call.targets[0], "euler", START[3:6])
    assert (shown["roll"], shown["yaw"]) != (0.0, 100.0)


def test_axes_projects_a_second_arrow_that_is_a_few_degrees_off_perpendicular():
    spec = spec_in("identity")
    jaw = {"x": math.sin(math.radians(5)), "y": 1.0, "z": 0.0}
    call = plan(
        spec,
        [{"t": 2.0, "arm": {"fingers": {"x": 1, "y": 0, "z": 0}, "jaw": jaw}}],
        START,
        "axes",
    )
    assert isinstance(call, Call), call
    shown = reading(spec, call.targets[0], "axes", START[3:6])
    assert shown["jaw"] == pytest.approx({"x": 0.0, "y": 1.0, "z": 0.0}, abs=1e-3)


def test_axes_refuses_a_second_arrow_far_from_perpendicular_and_names_the_remedy():
    spec = spec_in("identity")
    jaw = {"x": 1.0, "y": 1.0, "z": 0.0}
    call = plan(
        spec,
        [{"t": 2.0, "arm": {"fingers": {"x": 1, "y": 0, "z": 0}, "jaw": jaw}}],
        START,
        "axes",
    )
    assert isinstance(call, Refusal), call
    assert "jaw" in call.reason
    assert "perpendicular" in call.reason


def test_axes_keeps_the_held_second_arrow_when_only_the_first_is_given():
    spec = spec_in("identity")
    call = plan(spec, [{"t": 2.0, "arm": {"fingers": {"x": 0, "y": 0, "z": -1}}}], START, "axes")
    assert isinstance(call, Call), call
    shown = reading(spec, call.targets[0], "axes", START[3:6])
    assert shown["fingers"] == pytest.approx({"x": 0.0, "y": 0.0, "z": -1.0}, abs=1e-3)
    assert shown["jaw"] == pytest.approx({"x": 0.0, "y": 1.0, "z": 0.0}, abs=1e-3)


def test_axes_refuses_a_first_arrow_that_leaves_the_held_second_nearly_parallel():
    spec = spec_in("identity")
    call = plan(spec, [{"t": 2.0, "arm": {"fingers": {"x": 0, "y": 1, "z": 0.1}}}], START, "axes")
    assert isinstance(call, Refusal), call
    assert "fingers" in call.reason


@pytest.mark.parametrize("frame", FRAMES)
def test_axes_keeps_the_given_second_arrow_and_projects_the_held_first(frame):
    spec = spec_in(frame)
    # Start in the canonical frame where fingers=(1,0,0) and jaw=(0,1,0).
    zero = plan(spec, [{"t": 1.0, "arm": {"roll": 0, "pitch": 0, "yaw": 0}}], START, "euler")
    assert isinstance(zero, Call), zero
    start = START.copy()
    start[3:6] = zero.targets[0, 3:6]
    # Rotate jaw 45 degrees toward +x (45 deg from held fingers, well beyond PERPENDICULAR_DEG).
    call = plan(spec, [{"t": 2.0, "arm": {"jaw": {"x": 1, "y": 1, "z": 0}}}], start, "axes")
    assert isinstance(call, Call), call
    shown = reading(spec, call.targets[0], "axes", start[3:6])
    s = math.sqrt(0.5)
    assert shown["jaw"] == pytest.approx({"x": s, "y": s, "z": 0.0}, abs=1e-3)
    assert shown["fingers"] == pytest.approx({"x": s, "y": -s, "z": 0.0}, abs=1e-3)


def test_axes_keeps_a_small_second_arrow_turn_instead_of_projecting_it_back():
    spec = spec_in("identity")
    # 5 degrees from perpendicular to held fingers=(1,0,0): must keep jaw and turn fingers.
    s5, c5 = math.sin(math.radians(5)), math.cos(math.radians(5))
    call = plan(spec, [{"t": 2.0, "arm": {"jaw": {"x": s5, "y": c5, "z": 0}}}], START, "axes")
    assert isinstance(call, Call), call
    shown = reading(spec, call.targets[0], "axes", START[3:6])
    assert shown["jaw"] == pytest.approx({"x": s5, "y": c5, "z": 0.0}, abs=1e-3)
    assert shown["fingers"] == pytest.approx({"x": c5, "y": -s5, "z": 0.0}, abs=1e-3)


def test_axes_refuses_a_second_arrow_that_leaves_the_held_first_nearly_parallel():
    spec = spec_in("identity")
    call = plan(spec, [{"t": 2.0, "arm": {"jaw": {"x": 1, "y": 0.1, "z": 0}}}], START, "axes")
    assert isinstance(call, Refusal), call
    assert "fingers" in call.reason
    assert "jaw" in call.reason
    assert "perpendicular" not in call.reason


def test_axes_refuses_euler_keys_and_euler_refuses_arrow_keys():
    spec = spec_in("identity")
    assert isinstance(plan(spec, [{"t": 1.0, "arm": {"roll": 10}}], START, "axes"), Refusal)
    arrow = {"fingers": {"x": 1, "y": 0, "z": 0}}
    assert isinstance(plan(spec, [{"t": 1.0, "arm": arrow}], START, "euler"), Refusal)


@pytest.mark.parametrize("frame", FRAMES)
def test_offsets_read_zero_at_the_start_and_apply_about_the_base_axes_to_the_start(frame):
    spec = spec_in(frame)
    start = START.copy()
    start[3:6] = xyzw_to_euler(euler_to_xyzw(0.3, -0.5, 1.2))
    origin = start[3:6].copy()
    still = plan(spec, [{"t": 2.0, "arm": {"roll": 0}}], start, "offsets", origin)
    assert isinstance(still, Call), still
    np.testing.assert_allclose(native_matrix(still.targets[0]), native_matrix(start), atol=1e-9)
    assert reading(spec, start, "offsets", origin) == pytest.approx(
        {"x": 0.3, "y": 0.0, "z": 0.12, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, abs=0.01
    )

    turned = plan(spec, [{"t": 2.0, "arm": {"yaw": 90}}], start, "offsets", origin)
    assert isinstance(turned, Call), turned
    quarter = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(
        native_matrix(turned.targets[0]), quarter @ native_matrix(start), atol=1e-9
    )
    shown = reading(spec, turned.targets[0], "offsets", origin)
    assert (shown["roll"], shown["pitch"], shown["yaw"]) == pytest.approx(
        (0.0, 0.0, 90.0), abs=0.11
    )


@pytest.mark.parametrize(
    ("axes", "problem"),
    [
        ((Axis("a", (1, 0, 0)), Axis("a", (0, 1, 0))), "differ"),
        ((Axis("a", (1, 0, 0)), Axis("b", (1, 0, 0))), "perpendicular"),
        ((Axis("a", (2, 0, 0)), Axis("b", (0, 1, 0))), "unit"),
        ((Axis("roll", (1, 0, 0)), Axis("b", (0, 1, 0))), "roll"),
    ],
)
def test_a_part_declares_two_distinct_perpendicular_unit_axes_that_do_not_shadow_a_dimension(
    axes, problem
):
    with pytest.raises(ValueError, match=problem):
        Part("arm", "ee_abs", pose_dims(), axes)
        RobotSpec("single_arm", "ee_abs", (Part("arm", "ee_abs", pose_dims(), axes),))
