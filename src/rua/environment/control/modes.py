"""The ways an agent may command a robot under direct control (standard v0.2).

v0.2 has two standard modes: an absolute end-effector target (``move_to``) and
absolute joint positions (``move_joints``). Joint targets are how an agent sets
the arm's posture, which an end-effector target leaves to the controller. A
third mode, end-effector displacement (``move_by``), is served only for
controllers that take nothing else, such as an operational-space (OSC) delta
controller. Every other contract action has no tool.

A contract names its action's mode with ``state_type`` (Spec v0), else with the
coarse ``type``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class Mode:
    """One way of commanding the robot: the tool that serves it and what its numbers mean."""

    name: str
    tool: str
    absolute: bool  # targets the arm is driven to; else displacements, played once
    quantity: str | None  # what a plain scalar dimension measures; None: there is no target


EE_ABS = Mode("ee_abs", "move_to", absolute=True, quantity="position")
JOINT_ABS = Mode("joint_abs", "move_joints", absolute=True, quantity="joint")
EE_DELTA = Mode("ee_delta", "move_by", absolute=False, quantity=None)

STANDARD_MODES = (EE_ABS, JOINT_ABS)

STATE_TYPES: dict[str, Mode] = {
    "EE_ABS_POSE": EE_ABS,
    "EE_ABS_POS": EE_ABS,
    "JOINT_ABS_POS": JOINT_ABS,
    "EE_DEL_POSE": EE_DELTA,
    "EE_DEL_POS": EE_DELTA,
}

ACTION_TYPES: dict[str, Mode] = {"ee_abs": EE_ABS, "joint_pos": JOINT_ABS, "ee_del": EE_DELTA}


def resolve_mode(action: Mapping[str, Any]) -> Mode:
    """The mode of a contract's action feature; ``ValueError`` when v0.2 has none for it."""
    state_type = action.get("state_type")
    mode = STATE_TYPES.get(state_type) if state_type else ACTION_TYPES.get(action.get("type") or "")
    if mode is None:
        raise ValueError(
            "direct control serves end-effector or joint targets, and end-effector "
            f"displacements for controllers that need them: an action state_type in "
            f"{sorted(STATE_TYPES)} or a type in {sorted(ACTION_TYPES)}, got "
            f"{state_type or action.get('type')!r}"
        )
    return mode
