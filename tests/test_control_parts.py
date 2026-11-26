"""The direct-control parts a harness reuses on their own: modes and path planning."""

from __future__ import annotations

import numpy as np
import pytest

from rua.environment.control import (
    EE_ABS,
    EE_DELTA,
    JOINT_ABS,
    STANDARD_MODES,
    resolve_mode,
)
from rua.environment.control.dimensions import Dimensions
from rua.environment.control.motion import Pacing, path


def test_v02_has_two_standard_modes_and_a_displacement_mode_for_delta_controllers() -> None:
    assert [mode.tool for mode in STANDARD_MODES] == ["move_to", "move_joints"]
    assert resolve_mode({"type": "ee_abs"}) is EE_ABS
    assert resolve_mode({"type": "joint_pos"}) is JOINT_ABS
    assert resolve_mode({"type": "ee_del"}) is EE_DELTA
    # The Spec v0 state_type wins over the coarse type.
    assert resolve_mode({"type": "ee_abs", "state_type": "JOINT_ABS_POS"}) is JOINT_ABS


@pytest.mark.parametrize("action", [{"state_type": "BASE_DEL_POSE"}, {"type": "torque"}, {}])
def test_an_action_without_a_v02_mode_is_refused(action: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="end-effector or joint targets"):
        resolve_mode(action)


def test_a_path_through_waypoints_paces_each_segment_and_lands_on_each_waypoint() -> None:
    dims = Dimensions(["x", "grip"], EE_ABS, np.array([0.0, -1.0]), np.array([1.0, 1.0]))
    pacing = Pacing(dims, speed=0.1, rate=10, absolute=True)  # x 0.01, grip 0.02 per tick
    waypoints = [np.array([0.1, 0.0]), np.array([0.1, 0.1])]

    rows, ticks = path(np.zeros(2), waypoints, dims, pacing, limit=100)

    assert ticks == 15  # 10 ticks of x, then 5 of grip
    np.testing.assert_allclose(rows[9], waypoints[0])
    np.testing.assert_allclose(rows[-1], waypoints[1])
    cut, total = path(np.zeros(2), waypoints, dims, pacing, limit=12)
    assert total == 15
    np.testing.assert_allclose(cut, rows[:12])
