"""The import surface downstream packages rely on."""

from __future__ import annotations

import importlib
from importlib.metadata import version

import pytest

import rua

CONSUMED = {
    "rua.direct": [
        "Content",
        "DirectControl",
        "Recording",
        "SETTINGS",
        "Task",
        "Tick",
        "create_direct_agent",
        "grade",
        "overview",
        "supports_image_turns",
    ],
    "rua.code": ["CODE_SETTINGS", "CodeControl", "create_code_agent", "read_code_settings"],
    "rua.sim": ["GymBridge", "RobotBridge", "RobotEndpoint", "attach_gym"],
    "rua.orientation": [
        "angular_distance",
        "euler_to_xyzw",
        "find_orientations",
        "matrix_to_xyzw",
        "rotvec_to_xyzw",
        "xyzw_to_euler",
        "xyzw_to_matrix",
    ],
    "rua.embodiments.contract": ["ContractEmbodiment"],
    "rua.capabilities": ["RobotClient", "packb", "robot_capability", "unpackb"],
    "rua.telemetry.recorder": ["TraceRecorder", "to_numpy"],
    "rua.telemetry.steps": ["ROBOT_STEP_SCHEMA", "RobotStepSource"],
    "rua.telemetry.video": ["SegmentEncoder", "VideoStreamer"],
}


@pytest.mark.parametrize(("module", "names"), CONSUMED.items(), ids=list(CONSUMED))
def test_every_name_downstream_imports_resolves(module: str, names: list[str]) -> None:
    imported = importlib.import_module(module)

    assert [name for name in names if not hasattr(imported, name)] == []


def test_the_package_version_matches_its_metadata() -> None:
    assert rua.__version__ == version("rua")
