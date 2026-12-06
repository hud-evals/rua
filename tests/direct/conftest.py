from __future__ import annotations

import numpy as np
import pytest

from rua.direct import Axis, Dim, Part, RobotSpec, SpaceKind

RATE = 15.0
IDENTITY_AXES = (Axis("fingers", (1.0, 0.0, 0.0)), Axis("jaw", (0.0, 1.0, 0.0)))


def pose_dims(max_wrist: float = np.pi) -> tuple[Dim, ...]:
    return (
        Dim("x", "m", 0.0, 0.7, 0.5),
        Dim("y", "m", -0.5, 0.5, 0.5),
        Dim("z", "m", 0.0, 0.6, 0.5),
        Dim("roll", "rad", -np.pi, np.pi, np.pi, wraps=True),
        Dim("pitch", "rad", -np.pi, np.pi, max_wrist, wraps=True),
        Dim("yaw", "rad", -np.pi, np.pi, np.pi, wraps=True),
    )


def arm_spec(space: SpaceKind = "ee_abs", dims: tuple[Dim, ...] | None = None) -> RobotSpec:
    """An arm part in ``space`` and a gripper: the flat columns are x y z roll pitch yaw grip."""
    grip = Part("gripper", "grip", (Dim("grip", "1", 0.0, 1.0, 2.0),))
    axes = IDENTITY_AXES if space == "ee_abs" else None
    return RobotSpec("single_arm", space, (Part("arm", space, dims or pose_dims(), axes), grip))


def base_spec() -> RobotSpec:
    """A base commanded by velocity, limited in how fast its velocity may change."""
    dims = (
        Dim("vx", "m/s", -0.5, 0.5, max_accel=1.0),
        Dim("wz", "rad/s", -2.0, 2.0, max_accel=2.0),
    )
    return RobotSpec("simple_mobile_base", "base_vel", (Part("base", "base_vel", dims),))


@pytest.fixture
def spec() -> RobotSpec:
    return arm_spec()


@pytest.fixture
def start() -> np.ndarray:
    return np.array([0.30, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0])
