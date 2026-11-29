from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from rua.environment.control import Call, Settings, Space, Veto, parse, through, too_fast
from tests.control.conftest import RATE

SPEC_PATH = [
    {"t": 1.5, "z": 0.25},
    {"t": 3.0, "x": 0.45, "y": 0.10},
    {"t": 4.0},
    {"t": 5.0, "z": 0.12, "grip": 1.0},
]


def planned(hand, start, waypoints=SPEC_PATH, settings=Settings(), tool="move_to") -> Call:
    call = parse(tool, waypoints, None, space=hand, start=start, settings=settings, rate=RATE)
    assert isinstance(call, Call)
    return call


def test_curve_passes_every_keyframe_and_rests_at_the_end(hand, start):
    aligned = [{**point, "t": t} for point, t in zip(SPEC_PATH, (1.4, 3.2, 4.0, 5.0), strict=True)]
    call = planned(hand, start, aligned)
    curve = through(call, start, RATE, "keyframes")
    for time, target in zip(call.times, call.targets, strict=True):
        index = round(time * RATE) - 1
        assert curve.poses[index] == pytest.approx(target, abs=1e-12)
    assert curve.poses[-1].tolist() == call.targets[-1].tolist()
    steps = np.abs(np.diff(curve.poses, axis=0))
    assert steps[-1].max() < 0.2 * steps.max()


def test_repeated_pose_holds_still(hand, start):
    call = planned(hand, start)
    curve = through(call, start, RATE, "keyframes")
    pause = (curve.times >= 3.0 - 1e-9) & (curve.times <= 4.0 + 1e-9)
    held = curve.poses[pause]
    assert np.abs(held - call.targets[1]).max() == 0.0


def test_curve_never_leaves_the_keyframe_range(hand, start):
    call = planned(hand, start)
    curve = through(call, start, RATE, "keyframes")
    levels = np.vstack([start, call.targets])
    assert (curve.poses.min(axis=0) >= levels.min(axis=0) - 1e-12).all()
    assert (curve.poses.max(axis=0) <= levels.max(axis=0) + 1e-12).all()
    assert curve.poses[:, 6].min() >= 0.0
    assert curve.poses[:, 6].max() <= 1.0


def test_a_single_keyframe_is_a_smooth_move(hand, start):
    call = planned(hand, start, [{"t": 2.0, "x": 0.5}])
    curve = through(call, start, RATE, "keyframes")
    assert len(curve.times) == 30
    assert np.all(np.diff(curve.poses[:, 0]) >= 0)


def test_samples_end_on_the_tick_after_a_fractional_duration(hand, start):
    call = planned(hand, start, [{"t": 1.0, "x": 0.5}])
    curve = through(call, start, RATE, "keyframes")
    assert curve.poses[-1, 0] == 0.5
    assert curve.times[-1] == pytest.approx(1.0)


def test_too_fast_reports_a_time_that_passes(hand, start):
    waypoints = [{"t": 0.4, "x": 0.7}]
    call = planned(hand, start, waypoints)
    veto = too_fast(through(call, start, RATE, "keyframes"), hand)
    assert isinstance(veto, Veto)
    assert "x" in veto.reason
    assert veto.min_duration_s is not None

    scale = veto.min_duration_s / call.times[-1]
    slower = planned(hand, start, [{"t": 0.4 * scale, "x": 0.7}])
    assert too_fast(through(slower, start, RATE, "keyframes"), hand) is None

    shorter = planned(hand, start, [{"t": 0.4 * scale * 0.95, "x": 0.7}])
    assert isinstance(too_fast(through(shorter, start, RATE, "keyframes"), hand), Veto)


def test_too_fast_names_the_fastest_dimension(hand, start):
    call = planned(hand, start, [{"t": 0.5, "x": 0.6, "y": 0.45}])
    veto = too_fast(through(call, start, RATE, "keyframes"), hand)
    assert veto is not None
    assert veto.reason.startswith("y")


def test_a_slow_path_is_not_vetoed(hand, start):
    call = planned(hand, start)
    assert too_fast(through(call, start, RATE, "keyframes"), hand) is None


def test_per_tick_poses_equal_the_targets(hand, start):
    settings = Settings(path_density="per_tick")
    points = [{"x": 0.30 + 0.01 * i, "z": 0.12 + 0.005 * i} for i in range(8)]
    call = planned(hand, start, points, settings)
    curve = through(call, start, RATE, "per_tick")
    assert curve.poses.tolist() == call.targets.tolist()
    assert curve.times == pytest.approx(np.arange(1, 9) / RATE)


def test_a_keyframe_between_ticks_is_passed_within_a_millimetre(hand, start):
    call = planned(hand, start)
    curve = through(call, start, RATE, "keyframes")
    at_lift = curve.poses[round(1.5 * RATE) - 1]
    assert abs(at_lift[2] - 0.25) < 1e-3


def _wrist_limited(hand):
    dims = tuple(replace(d, max_speed=1.0) if d.name == "pitch" else d for d in hand.dims)
    return Space("hand", dims)


def test_the_minimum_duration_covers_only_the_fast_segment(hand, start):
    wrist = _wrist_limited(hand)
    waypoints = [
        {"t": 0.5, "pitch": 90},
        {"t": 1.5, "pitch": 90, "x": 0.35},
        {"t": 2.7, "pitch": 90, "x": 0.40},
    ]
    veto = too_fast(through(planned(wrist, start, waypoints), start, RATE, "keyframes"), wrist)

    assert isinstance(veto, Veto)
    assert veto.reason.startswith("pitch moves too fast between t=0 s and t=0.5 s")
    assert "which needs at least 2.38 s" in veto.reason
    assert veto.min_duration_s == pytest.approx(2.7 + 2.38 - 0.5, abs=0.02)
    assert veto.min_duration_s < 0.5 * 2.7 * 4.71

    slower = [{"t": 2.4, "pitch": 90}, {"t": 3.4, "pitch": 90, "x": 0.35}]
    slower.append({"t": 4.6, "pitch": 90, "x": 0.40})
    assert too_fast(through(planned(wrist, start, slower), start, RATE, "keyframes"), wrist) is None


def test_lengthening_the_fast_segment_leaves_a_long_slow_one_alone(hand, start):
    wrist = _wrist_limited(hand)
    call = planned(wrist, start, [{"t": 0.5, "pitch": 90}, {"t": 5.5, "pitch": 90, "x": 0.5}])
    veto = too_fast(through(call, start, RATE, "keyframes"), wrist)

    assert veto is not None and veto.min_duration_s is not None
    assert veto.min_duration_s == pytest.approx(5.5 + 2.38 - 0.5, abs=0.02)
