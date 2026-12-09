"""Robotics on HUD, and the rua-bench eval interface.

``sim`` serves a sim as a ``robot`` env. ``direct`` and ``code`` let a language model control
it, each with its agent. ``embodiments`` describe the robots, ``telemetry`` records a run, and
``capabilities`` holds the ``rua/0`` wire. The eval interface (``Robot``, ``Agent``, ``run`` and
the types they exchange) is re-exported from ``interface``.
"""

from __future__ import annotations

from hud.clients import register_client

from ._version import __version__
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

__all__ = [
    "__version__",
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
