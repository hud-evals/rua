from __future__ import annotations

import numpy as np
import pytest

from rua.environment.control import Dim, Space

RATE = 15.0


@pytest.fixture
def hand() -> Space:
    return Space(
        "hand",
        (
            Dim("x", "m", 0.0, 0.7, 0.5),
            Dim("y", "m", -0.5, 0.5, 0.5),
            Dim("z", "m", 0.0, 0.6, 0.5),
            Dim("roll", "rad", -np.pi, np.pi, np.pi, wraps=True),
            Dim("pitch", "rad", -np.pi, np.pi, np.pi, wraps=True),
            Dim("yaw", "rad", -np.pi, np.pi, np.pi, wraps=True),
            Dim("grip", "1", 0.0, 1.0, 2.0, relative=False),
        ),
    )


@pytest.fixture
def start() -> np.ndarray:
    return np.array([0.30, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0])
