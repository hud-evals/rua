"""Robotics on HUD, and the rua-bench eval interface.

``agents`` drive a ``robot`` env, ``environment`` serves one, ``telemetry`` records it, and
``capabilities`` holds the ``openpi/0`` wire both sides share. The eval interface
(``Robot``, ``Agent``, ``run`` and the types they exchange) is re-exported from ``interface``.
"""

from __future__ import annotations

from hud.clients import register_client

from .capabilities import RobotClient
from .interface import (
    Action,
    Agent,
    Observation,
    Robot,
    ScriptedAgent,
    Step,
    Tool,
    Trajectory,
    run,
)

__version__ = "0.1.0"
__all__ = [
    "Action",
    "Agent",
    "Observation",
    "Robot",
    "ScriptedAgent",
    "Step",
    "Tool",
    "Trajectory",
    "run",
]

register_client(RobotClient)
