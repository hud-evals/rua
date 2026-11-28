"""The import surface downstream repos rely on (rua-envs, rua-synthetics)."""

from __future__ import annotations

import importlib
from importlib.metadata import version

import pytest

import rua

CONSUMED = {
    "rua.agents": [
        "Adapter",
        "BatchedAgent",
        "BatchedModel",
        "DatasetWriter",
        "LeRobotAdapter",
        "LeRobotModel",
        "Model",
        "OpenPIAdapter",
        "RemoteModel",
        "RobotAgent",
        "create_direct_agent",
        "overview",
    ],
    "rua.embodiments.contract": ["ContractEmbodiment"],
    "rua.environment": [
        "DirectControl",
        "GymBridge",
        "RobotBridge",
        "RobotEndpoint",
        "attach_gym",
        "wrap",
    ],
    "rua.environment.control": [
        "Content",
        "DirectControl",
        "Recording",
        "Settings",
        "Task",
        "Tick",
        "grade",
    ],
    "rua.environment.orientation": [
        "angular_distance",
        "euler_to_xyzw",
        "find_orientations",
        "matrix_to_xyzw",
        "rotvec_to_xyzw",
        "xyzw_to_euler",
        "xyzw_to_matrix",
    ],
    "rua.capabilities": ["RobotClient", "packb", "robot_capability", "unpackb"],
    "rua.telemetry.recorder": ["JobRecorder", "TraceRecorder", "to_numpy"],
    "rua.telemetry.steps": ["ROBOT_STEP_SCHEMA", "RobotStepSource"],
    "rua.telemetry.video": ["SegmentEncoder", "VideoStreamer"],
}


@pytest.mark.parametrize(("module", "names"), CONSUMED.items(), ids=list(CONSUMED))
def test_every_name_downstream_imports_resolves(module: str, names: list[str]) -> None:
    imported = importlib.import_module(module)

    assert [name for name in names if not hasattr(imported, name)] == []


def test_the_package_version_matches_its_metadata() -> None:
    assert rua.__version__ == version("rua") == "0.1.0"
