from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from rua.embodiments.yam import YamEmbodiment
from rua.embodiments.yam_sim import YamReach

# The suite points HOME at a temp dir. The asset cache and the X authority file must keep
# resolving against the real one, so a download happens once per machine and not once per test.
ASSET_DIR = os.environ.get("RUA_ASSET_DIR") or str(Path.home() / ".cache" / "rua")
XAUTHORITY = os.environ.get("XAUTHORITY") or str(Path.home() / ".Xauthority")


@pytest.fixture(autouse=True)
def real_machine_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUA_ASSET_DIR", ASSET_DIR)
    if Path(XAUTHORITY).exists():
        monkeypatch.setenv("XAUTHORITY", XAUTHORITY)


@pytest.fixture(scope="session")
def yam() -> YamEmbodiment:
    return YamEmbodiment()


@pytest.fixture
def reach():
    env = YamReach()
    try:
        env.reset()
    except Exception as error:
        pytest.skip(f"no OpenGL backend for MuJoCo rendering, set MUJOCO_GL ({error})")
    yield env
    env.close()
