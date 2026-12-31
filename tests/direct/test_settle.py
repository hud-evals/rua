"""Unit tests for Settle rotation error and rest detection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rua.direct import Dim, Part, RobotSpec
from rua.direct.settle import Settle
from rua.orientation import (
    angular_distance,
    euler_to_xyzw,
    matrix_to_xyzw,
    rotvec_to_xyzw,
    xyzw_to_euler,
    xyzw_to_matrix,
)
from tests.direct.conftest import RATE, arm_spec


def _perturbed_rpy(
    rpy: tuple[float, float, float], rotvec_deg: tuple[float, float, float]
) -> tuple[float, float, float]:
    base = xyzw_to_matrix(euler_to_xyzw(*rpy))
    delta = xyzw_to_matrix(rotvec_to_xyzw(np.deg2rad(rotvec_deg)))
    return xyzw_to_euler(matrix_to_xyzw(delta @ base))


def _run_hold(watch: Settle, sequence: list[np.ndarray]) -> str | None:
    watch.observe(sequence[0])
    for i in range(watch.hold_ticks):
        verdict = watch.hold(sequence[i % len(sequence)])
        if verdict is not None:
            return verdict
    return None


@pytest.mark.parametrize("pitch", [math.pi / 2, -math.pi / 2])
def test_settle_arrives_near_gimbal_lock_when_geodesic_error_is_within_tolerance(
    pitch: float,
) -> None:
    spec = arm_spec()
    sign = 1.0 if pitch > 0 else -1.0
    target = np.array([0.3, 0.0, 0.12, 0.0, pitch, 0.0, 0.0])
    measured_rpy = _perturbed_rpy((0.0, pitch, 0.0), (0.0, sign * 0.1, 0.0))
    measured = np.array([0.3, 0.0, 0.12, *measured_rpy, 0.0])

    # Confirm the setup: 3D geodesic error is ~0.1 deg (well within ~0.382 deg tolerance),
    # while individual Euler roll/yaw jump by ~180 deg near gimbal lock.
    gap_deg = math.degrees(
        angular_distance(euler_to_xyzw(*target[3:6]), euler_to_xyzw(*measured[3:6]))
    )
    assert gap_deg == pytest.approx(0.1, abs=1e-3)

    watch = Settle(spec, target, RATE)
    assert _run_hold(watch, [measured]) == "arrived"


@pytest.mark.parametrize("pitch", [math.pi / 2, -math.pi / 2])
def test_settle_arrives_with_tiny_3d_jitter_near_gimbal_lock(pitch: float) -> None:
    spec = arm_spec()
    sign = 1.0 if pitch > 0 else -1.0
    target = np.array([0.3, 0.0, 0.12, 0.0, pitch, 0.0, 0.0])
    # 0.01 deg 3D jitter near gimbal lock shifts Euler roll/yaw by ~5.7 deg per tick,
    # well above the ~0.038 deg/tick rest floor even though the 3D motion is at rest.
    pose_a = np.array(
        [0.3, 0.0, 0.12, *_perturbed_rpy((0.0, pitch, 0.0), (0.0, sign * 0.1, 0.0)), 0.0]
    )
    pose_b = np.array(
        [0.3, 0.0, 0.12, *_perturbed_rpy((0.0, pitch, 0.0), (0.01, sign * 0.1, 0.0)), 0.0]
    )

    step_deg = math.degrees(
        angular_distance(euler_to_xyzw(*pose_a[3:6]), euler_to_xyzw(*pose_b[3:6]))
    )
    assert step_deg == pytest.approx(0.01, abs=1e-3)

    watch = Settle(spec, target, RATE)
    assert _run_hold(watch, [pose_a, pose_b]) == "arrived"


def test_settle_reports_short_when_combined_euler_error_exceeds_3d_tolerance() -> None:
    spec = arm_spec()
    target = np.array([0.3, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0])
    # Each axis is 0.3 deg (< 0.382 deg), but the 3D rotation angle is ~0.52 deg (> 0.382 deg).
    offset = math.radians(0.3)
    measured = np.array([0.3, 0.0, 0.12, offset, offset, offset, 0.0])

    watch = Settle(spec, target, RATE)
    assert _run_hold(watch, [measured]) == "short"


def test_settle_preserves_wrapping_for_parts_without_3d_rotation() -> None:
    dims = (
        Dim("x", "m", -5.0, 5.0, 1.0),
        Dim("y", "m", -5.0, 5.0, 1.0),
        Dim("yaw", "rad", -math.pi, math.pi, 2.0, wraps=True),
    )
    spec = RobotSpec("simple_mobile_base", "base_abs", (Part("base", "base_abs", dims),))
    target = np.array([0.0, 0.0, math.pi - 1e-4])
    measured = np.array([0.0, 0.0, -math.pi + 1e-4])

    watch = Settle(spec, target, RATE)
    assert _run_hold(watch, [measured]) == "arrived"
