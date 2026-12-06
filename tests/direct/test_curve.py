from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from rua.direct import Call, Veto, parse, read_settings, through, too_fast
from tests.direct.conftest import RATE, arm_spec, base_spec, pose_dims

SETTINGS = read_settings({"rotation": "euler"})

SPEC_PATH = [
    {"t": 1.5, "arm": {"z": 0.25}},
    {"t": 3.0, "arm": {"x": 0.45, "y": 0.10}},
    {"t": 4.0},
    {"t": 5.0, "arm": {"z": 0.12}, "gripper": 1.0},
]


def planned(spec, start, keyframes=SPEC_PATH, settings=SETTINGS) -> Call:
    call = parse(keyframes, None, spec=spec, start=start, settings=settings, rate=RATE)
    assert isinstance(call, Call)
    return call


def curve_of(spec, start, keyframes=SPEC_PATH, settings=SETTINGS, rate=RATE):
    call = planned(spec, start, keyframes, settings)
    return call, through(call, start, spec, rate, settings["path_density"])


def test_curve_passes_every_keyframe_and_rests_at_the_end(spec, start):
    aligned = [{**point, "t": t} for point, t in zip(SPEC_PATH, (1.4, 3.2, 4.0, 5.0), strict=True)]
    call, curve = curve_of(spec, start, aligned)
    for time, target in zip(call.times, call.targets, strict=True):
        index = round(time * RATE) - 1
        assert curve.poses[index] == pytest.approx(target, abs=1e-12)
    assert curve.poses[-1].tolist() == call.targets[-1].tolist()
    steps = np.abs(np.diff(curve.poses, axis=0))
    assert steps[-1].max() < 0.2 * steps.max()


def test_repeated_pose_holds_still(spec, start):
    call, curve = curve_of(spec, start)
    pause = (curve.times >= 3.0 - 1e-9) & (curve.times <= 4.0 + 1e-9)
    held = curve.poses[pause]
    assert np.abs(held - call.targets[1]).max() == 0.0


def test_curve_never_leaves_the_keyframe_range(spec, start):
    call, curve = curve_of(spec, start)
    levels = np.vstack([start, call.targets])
    assert (curve.poses.min(axis=0) >= levels.min(axis=0) - 1e-12).all()
    assert (curve.poses.max(axis=0) <= levels.max(axis=0) + 1e-12).all()
    assert curve.poses[:, 6].min() >= 0.0
    assert curve.poses[:, 6].max() <= 1.0


def test_a_single_keyframe_is_a_smooth_move(spec, start):
    _, curve = curve_of(spec, start, [{"t": 2.0, "arm": {"x": 0.5}}])
    assert len(curve.times) == 30
    assert np.all(np.diff(curve.poses[:, 0]) >= 0)


def test_samples_end_on_the_tick_after_a_fractional_duration(spec, start):
    _, curve = curve_of(spec, start, [{"t": 1.0, "arm": {"x": 0.5}}])
    assert curve.poses[-1, 0] == 0.5
    assert curve.times[-1] == pytest.approx(1.0)


def test_too_fast_reports_a_time_that_passes(spec, start):
    keyframes = [{"t": 0.4, "arm": {"x": 0.7}}]
    call, curve = curve_of(spec, start, keyframes)
    veto = too_fast(curve, spec)
    assert isinstance(veto, Veto)
    assert veto.reason.startswith("arm, keyframe 1: position moves too fast")
    assert veto.min_duration_s is not None

    scale = veto.min_duration_s / call.times[-1]
    _, slower = curve_of(spec, start, [{"t": 0.4 * scale, "arm": {"x": 0.7}}])
    assert too_fast(slower, spec) is None

    _, shorter = curve_of(spec, start, [{"t": 0.4 * scale * 0.95, "arm": {"x": 0.7}}])
    assert isinstance(too_fast(shorter, spec), Veto)


def test_the_speed_limit_caps_the_hand_speed_not_each_axis(spec, start):
    step = 0.4 / 1.5  # one axis alone peaks at 0.4 m/s, under the 0.5 m/s limit
    _, alone = curve_of(spec, start, [{"t": 1.0, "arm": {"x": 0.30 + step}}])
    assert too_fast(alone, spec) is None

    _, both = curve_of(spec, start, [{"t": 1.0, "arm": {"x": 0.30 + step, "y": step}}])
    veto = too_fast(both, spec)
    assert veto is not None
    assert veto.reason.startswith("arm, keyframe 1: position moves too fast")
    assert both.peak_speeds[0] == pytest.approx(0.4 * math.sqrt(2), rel=1e-3)


def test_the_rotation_limit_caps_the_turn_rate_along_the_shortest_arc(spec, start):
    _, curve = curve_of(spec, start, [{"t": 1.0, "arm": {"roll": 60, "pitch": 60}}])
    half = math.cos(math.radians(60))
    turned = math.acos((2 * half + half**2 - 1) / 2)  # roll then pitch, as one rotation
    assert curve.peak_speeds[3:6] == pytest.approx([1.5 * turned] * 3, rel=1e-3)


def test_a_slow_path_is_not_vetoed(spec, start):
    _, curve = curve_of(spec, start)
    assert too_fast(curve, spec) is None


def test_per_tick_poses_equal_the_targets(spec, start):
    settings = read_settings(dict(path_density="per_tick"))
    points = [{"arm": {"x": 0.30 + 0.01 * i, "z": 0.12 + 0.005 * i}} for i in range(8)]
    call, curve = curve_of(spec, start, points, settings)
    assert curve.poses.tolist() == call.targets.tolist()
    assert curve.times == pytest.approx(np.arange(1, 9) / RATE)


def test_a_keyframe_between_ticks_is_passed_within_a_millimetre(spec, start):
    _, curve = curve_of(spec, start)
    at_lift = curve.poses[round(1.5 * RATE) - 1]
    assert abs(at_lift[2] - 0.25) < 1e-3


def _wrist_limited():
    rotation = ("roll", "pitch", "yaw")
    dims = tuple(replace(d, max_speed=1.0) if d.name in rotation else d for d in pose_dims())
    return arm_spec(dims=dims)


def test_the_minimum_duration_covers_only_the_fast_segment(start):
    wrist = _wrist_limited()
    keyframes = [
        {"t": 0.5, "arm": {"pitch": 90}},
        {"t": 1.5, "arm": {"pitch": 90, "x": 0.35}},
        {"t": 2.7, "arm": {"pitch": 90, "x": 0.40}},
    ]
    _, curve = curve_of(wrist, start, keyframes)
    veto = too_fast(curve, wrist)

    assert isinstance(veto, Veto)
    assert veto.reason.startswith(
        "arm, keyframe 1: rotation moves too fast between t=0 s and t=0.5 s"
    )
    assert "Give that segment at least 2.38 s instead of 0.50 s" in veto.reason
    assert "the whole call lasts at least 4.5" in veto.reason
    assert veto.min_duration_s == pytest.approx(2.7 + 2.38 - 0.5, abs=0.02)
    assert veto.min_duration_s < 0.5 * 2.7 * 4.71

    slower = [
        {"t": 2.4, "arm": {"pitch": 90}},
        {"t": 3.4, "arm": {"pitch": 90, "x": 0.35}},
        {"t": 4.6, "arm": {"pitch": 90, "x": 0.40}},
    ]
    assert too_fast(curve_of(wrist, start, slower)[1], wrist) is None


def test_lengthening_the_fast_segment_leaves_a_long_slow_one_alone(start):
    wrist = _wrist_limited()
    keyframes = [{"t": 0.5, "arm": {"pitch": 90}}, {"t": 5.5, "arm": {"pitch": 90, "x": 0.5}}]
    veto = too_fast(curve_of(wrist, start, keyframes)[1], wrist)

    assert veto is not None and veto.min_duration_s is not None
    assert veto.min_duration_s == pytest.approx(5.5 + 2.38 - 0.5, abs=0.02)


def test_the_veto_names_the_keyframe_of_the_fast_segment(start):
    wrist = _wrist_limited()
    keyframes = [{"t": 2.0, "arm": {"x": 0.35}}, {"t": 2.5, "arm": {"pitch": 90}}]
    veto = too_fast(curve_of(wrist, start, keyframes)[1], wrist)

    assert veto is not None
    assert veto.reason.startswith(
        "arm, keyframe 2: rotation moves too fast between t=2 s and t=2.5 s"
    )


def _jerky():
    dims = tuple(replace(d, max_accel=1.0) if d.name in ("x", "y", "z") else d for d in pose_dims())
    return arm_spec(dims=dims)


def test_an_acceleration_veto_names_a_time_that_passes(start):
    jerky = _jerky()
    _, curve = curve_of(jerky, start, [{"t": 1.0, "arm": {"x": 0.6}}])
    veto = too_fast(curve, jerky)

    assert veto is not None and veto.min_duration_s is not None
    assert veto.reason.startswith("arm, keyframe 1: position accelerates too hard")
    assert "m/s\u00b2" in veto.reason
    assert veto.min_duration_s == math.ceil(math.sqrt(1.8) * 1.01 * 100) / 100

    _, slower = curve_of(jerky, start, [{"t": veto.min_duration_s, "arm": {"x": 0.6}}])
    assert too_fast(slower, jerky) is None
    _, shorter = curve_of(jerky, start, [{"t": veto.min_duration_s * 0.95, "arm": {"x": 0.6}}])
    assert isinstance(too_fast(shorter, jerky), Veto)


def test_the_acceleration_peak_matches_the_second_difference_of_the_curve(start):
    jerky = _jerky()
    keyframes = [
        {"t": 1.0, "arm": {"x": 0.5}},
        {"t": 2.0, "arm": {"x": 0.45}},
        {"t": 3.0, "arm": {"x": 0.6}},
    ]
    rate = 2000.0
    _, curve = curve_of(jerky, start, keyframes, rate=rate)
    measured = np.abs(np.diff(curve.poses[:, 0], 2)).max() * rate**2

    assert curve.segment_accels is not None
    assert curve.segment_accels[:, 0].max() == pytest.approx(measured, rel=0.02)


def test_a_velocity_part_ramps_linearly_between_keyframes():
    spec = base_spec()
    start = np.array([0.1, 0.0])
    keyframes = [{"t": 2.0, "base": {"vx": 0.5}}, {"t": 4.0, "base": {"vx": 0.0, "wz": 1.0}}]
    call, curve = curve_of(spec, start, keyframes)

    during = curve.times <= 4.0 + 1e-9
    assert curve.poses[during, 0] == pytest.approx(
        np.interp(curve.times[during], [0.0, 2.0, 4.0], [0.1, 0.5, 0.0])
    )
    assert curve.poses[during, 1] == pytest.approx(
        np.interp(curve.times[during], [0.0, 2.0, 4.0], [0, 0, math.radians(1.0)])
    )
    assert curve.duration == call.times[-1]
    assert curve.poses[-1].tolist() == [0.0, math.radians(1.0)]
    assert too_fast(curve, spec) is None


def test_a_velocity_part_holds_the_last_keyframes_velocity_to_the_end_of_the_call():
    spec = base_spec()
    call, curve = curve_of(spec, np.zeros(2), [{"t": 1.0, "base": {"vx": 0.5}}])

    assert curve.times[-1] == pytest.approx(call.times[-1])
    assert curve.poses[-1, 0] == 0.5
    assert curve.poses[:, 0] == pytest.approx(np.minimum(curve.times, 1.0) * 0.5)


def test_a_velocity_left_out_holds_where_it_started():
    spec = base_spec()
    _, curve = curve_of(spec, np.array([0.4, 0.0]), [{"t": 2.0, "base": {"wz": 1.0}}])

    assert curve.poses[:, 0] == pytest.approx(0.4)
    assert too_fast(curve, spec) is None


def test_a_velocity_part_set_to_zero_stops_at_its_limit_by_that_keyframe():
    spec = base_spec()
    _, curve = curve_of(spec, np.array([0.5, 0.0]), [{"t": 0.5, "base": {"vx": 0.0}}])

    assert curve.poses[-1, 0] == 0.0
    assert too_fast(curve, spec) is None


def test_a_velocity_part_is_vetoed_for_accelerating_too_hard():
    spec = base_spec()
    start = np.zeros(2)
    _, curve = curve_of(spec, start, [{"t": 0.2, "base": {"vx": 0.4}}])
    veto = too_fast(curve, spec)

    assert veto is not None and veto.min_duration_s is not None
    assert veto.reason.startswith("base, keyframe 1: vx accelerates too hard")
    assert "limit of 1 m/s\u00b2" in veto.reason
    assert veto.min_duration_s == 0.41  # 0.404 rounded up, so replaying it passes

    _, slower = curve_of(spec, start, [{"t": veto.min_duration_s, "base": {"vx": 0.4}}])
    assert too_fast(slower, spec) is None
