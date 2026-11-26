"""Direct control (standard v0.2): an LLM drives a ``robot`` capability through MCP motion tools.

The contract's action mode picks one motion tool, served beside a ``wait`` tool:

- ``move_to`` - absolute end-effector targets (position, wrist roll/pitch/yaw, gripper).
- ``move_joints`` - absolute joint positions (and gripper); this is how an agent sets
  the arm's posture.
- ``move_by`` - end-effector displacements, served only for controllers that take
  nothing else (e.g. OSC delta).

Modules:

- ``modes`` - which contract actions map to which tool.
- ``dimensions`` - tool dimensions, standard names and the contract columns behind them.
- ``motion`` - path (a straight line) and timing (the designer speed).
- ``ending`` - when a move ends: the target is held until the arm settles.
- ``report`` - the reply: ``MoveReport`` and its text.
- ``direct`` - ``DirectControl``, which serves the tools and plays each call on the wire.
"""

from rua.environment.control.direct import DEFAULT_TIMEOUT_S, DirectControl
from rua.environment.control.report import Content, MoveReport

__all__ = ["DEFAULT_TIMEOUT_S", "Content", "DirectControl", "MoveReport"]
