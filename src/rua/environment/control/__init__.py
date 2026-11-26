"""Direct control (standard v0.2): an LLM drives a ``robot`` capability through MCP motion tools.

The agent gets one motion tool per robot, picked by the contract's action mode, and
a ``wait`` tool:

- ``move_to`` - absolute end-effector targets (position, wrist roll/pitch/yaw, gripper).
- ``move_joints`` - absolute joint positions (and gripper); this is how an agent sets
  the arm's posture.
- ``move_by`` - end-effector displacements, served only for controllers that take
  nothing else (e.g. OSC delta).

The modules are the parts a harness can swap or reuse:

- ``modes`` - which contract actions map to which tool.
- ``dimensions`` - tool dimensions, standard names and the contract columns behind them.
- ``motion`` - path (straight line through waypoints) and timing (designer speed).
- ``ending`` - when a move ends and where the next one starts: ``Arrival`` or ``Playout``.
- ``report`` - the reply: ``MoveReport`` and its text.
- ``direct`` - ``DirectControl``, which serves the tools and plays each call on the wire.
"""

from rua.environment.control.direct import (
    DEFAULT_TIMEOUT_S,
    IMAGE_TYPES,
    MAX_WAIT_S,
    DirectControl,
)
from rua.environment.control.ending import Arrival, EndRule, Playout
from rua.environment.control.modes import (
    EE_ABS,
    EE_DELTA,
    JOINT_ABS,
    STANDARD_MODES,
    Mode,
    resolve_mode,
)
from rua.environment.control.report import Content, MoveReport

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "EE_ABS",
    "EE_DELTA",
    "IMAGE_TYPES",
    "JOINT_ABS",
    "MAX_WAIT_S",
    "STANDARD_MODES",
    "Arrival",
    "Content",
    "DirectControl",
    "EndRule",
    "Mode",
    "MoveReport",
    "Playout",
    "resolve_mode",
]
