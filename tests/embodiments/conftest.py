from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from rua.embodiments.yam import YamEmbodiment
from rua.embodiments.yam_sim import YamReach


@pytest.fixture(scope="session")
def yam() -> YamEmbodiment:
    return YamEmbodiment()


@pytest.fixture(scope="session")
def yam_joints() -> YamEmbodiment:
    return YamEmbodiment("joint_abs")


@pytest.fixture
def reach():
    env = YamReach()
    try:
        env.reset()
    except Exception as error:
        pytest.skip(f"no OpenGL backend for MuJoCo rendering, set MUJOCO_GL ({error})")
    yield env
    env.close()
