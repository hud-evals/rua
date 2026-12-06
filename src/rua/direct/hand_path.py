"""Follow a path of end-effector poses along a kinematic chain, inside its joint limits.

Plain NumPy, with no simulator and no mink dependency. An embodiment describes its arm as a
``Chain`` and gets back the joints for every pose of a hand path, or a ``Stalled`` where the arm
cannot follow, which ``blocked_veto`` turns into a ``Veto`` with a ``Blocked`` cause. Each pose is
tracked from the previous pose's joints, so the joints never jump between arm configurations.

The formulation (frame task, configuration limit as a bound on ``dq``, damped QP objective)
follows mink, https://github.com/kevinzakka/mink, Copyright (c) Kevin Zakka and mink
contributors, licensed under the Apache License, Version 2.0 (see ``NOTICE``). The code here
is a NumPy rewrite with its own box-constrained QP solver. The damped-QP differential IK
itself goes back to pink, https://github.com/stephane-caron/pink (Apache-2.0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from rua.direct.curve import Blocked, BlockingJoint, Veto
from rua.orientation import euler_to_matrix

Matrix = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class Joint:
    """One joint: the transform from its parent frame to its own at zero, its axis and limits.

    ``low`` and ``high`` are radians for a revolute joint and metres for a prismatic one.
    """

    name: str
    origin: Matrix
    axis: Matrix
    low: float
    high: float
    kind: Literal["revolute", "prismatic"] = "revolute"


@dataclass(frozen=True, eq=False)
class Chain:
    """Joints from a base frame to an end effector, then the fixed transform ``tool``."""

    joints: tuple[Joint, ...]
    tool: Matrix = field(default_factory=lambda: np.eye(4))

    @property
    def low(self) -> Matrix:
        return np.array([joint.low for joint in self.joints])

    @property
    def high(self) -> Matrix:
        return np.array([joint.high for joint in self.joints])

    def fk(self, q: Matrix) -> Matrix:
        """The end effector in the base frame."""
        return self.kinematics(q)[0]

    def jacobian(self, q: Matrix) -> Matrix:
        """The 6 by n Jacobian of the end effector: linear rows, then angular, in the base frame."""
        return self.kinematics(q)[1]

    def kinematics(self, q: Matrix) -> tuple[Matrix, Matrix]:
        """``fk`` and ``jacobian`` from one pass over the joints."""
        transform = np.eye(4)
        axes, points = [], []
        for joint, value in zip(self.joints, q, strict=True):
            transform = transform @ joint.origin
            axes.append(transform[:3, :3] @ joint.axis)
            points.append(transform[:3, 3].copy())
            motion = np.eye(4)
            if joint.kind == "revolute":
                motion[:3, :3] = _axis_angle(joint.axis, float(value))
            else:
                motion[:3, 3] = joint.axis * value
            transform = transform @ motion
        end = transform @ self.tool
        jacobian = np.zeros((6, len(self.joints)))
        for index, joint in enumerate(self.joints):
            if joint.kind == "revolute":
                jacobian[:3, index] = np.cross(axes[index], end[:3, 3] - points[index])
                jacobian[3:, index] = axes[index]
            else:
                jacobian[:3, index] = axes[index]
        return end, jacobian


@dataclass(frozen=True)
class Tolerance:
    """The position and rotation error under which a pose counts as reached."""

    position_m: float = 1e-3
    rotation_rad: float = math.radians(0.5)


TOLERANCE = Tolerance()
BAND = Tolerance(position_m=3e-3, rotation_rad=math.radians(1.0))


@dataclass(frozen=True, eq=False)
class Stalled:
    """Where tracking stopped.

    ``joints`` are the joints at the stop, ``error`` the pose left (position metres, then the
    rotation vector in radians, target minus reached, base frame) and ``joint`` the index of a
    joint held at its limit that the pose pulls past, or None. ``reachable_elsewhere`` says
    whether the pose at ``tick`` is reachable from any of several other starting joints.
    """

    tick: int
    joints: Matrix
    error: Matrix
    joint: int | None
    reachable_elsewhere: bool


_DAMPING = 1e-4
_MAX_STEP_RAD = 0.5
_TRACK_ITERATIONS = 60
_SEARCH_ITERATIONS = 200
_SEARCH_SEEDS = 16
_RAMP_STEPS = 40
_ANOTHER_CONFIGURATION_RAD = 0.1

_ANOTHER_WAY = (
    "The pose is reachable in another arm configuration: add a keyframe at an intermediate pose "
    "so the arm changes configuration on the way."
)


def urdf_origin(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> Matrix:
    """A URDF ``<origin>`` as a 4 by 4 transform."""
    out = np.eye(4)
    out[:3, :3] = euler_to_matrix(*rpy)
    out[:3, 3] = xyz
    return out


def follow(
    chain: Chain,
    targets: NDArray[np.float64],
    start: Matrix,
    tolerance: Tolerance = TOLERANCE,
    band: Tolerance = BAND,
) -> Matrix | Stalled:
    """Joints ``(N, n)`` putting the end effector on each pose of ``targets`` (``(N, 4, 4)``).

    ``targets`` are in the base frame. Each pose starts from the previous one's joints, the first
    from ``start``. A pose the limits keep ``tolerance`` away is played at the closest reachable
    joints when that is within ``band``; the first pose beyond ``band`` returns a ``Stalled``.
    """
    rows = np.zeros((len(targets), len(chain.joints)))
    q = np.clip(np.asarray(start, dtype=np.float64), chain.low, chain.high)
    for tick, target in enumerate(targets):
        q, error = _track(chain, target, q, tolerance, _TRACK_ITERATIONS)
        if not _arrived(error, band):
            return Stalled(
                tick,
                q,
                error,
                _blocking_joint(chain, target, q, tolerance),
                _reachable_elsewhere(chain, target, q, tolerance),
            )
        rows[tick] = q
    return rows


def closest(
    chain: Chain,
    targets: NDArray[np.float64],
    stalled: Stalled,
    tolerance: Tolerance = TOLERANCE,
) -> Stalled:
    """The ``Stalled`` at the last of ``targets``, the closest the arm gets to that pose.

    ``targets`` are the poses from ``stalled.tick`` on. Tracking carries on from the stop through
    every pose, whatever the error, and the result is ``stalled`` itself when the arm still ends
    within ``BAND`` of the last pose.
    """
    q = stalled.joints
    for target in targets:
        q, error = _track(chain, target, q, tolerance, _TRACK_ITERATIONS)
    if _arrived(error, BAND):
        return stalled
    return Stalled(
        stalled.tick + len(targets) - 1,
        q,
        error,
        _blocking_joint(chain, targets[-1], q, tolerance),
        _reachable_elsewhere(chain, targets[-1], q, tolerance),
    )


def joints_at(
    chain: Chain, pose: Matrix, start: Matrix, tolerance: Tolerance = TOLERANCE
) -> Matrix | Stalled:
    """Joints ``(n,)`` putting the end effector on ``pose``, found along a ramp from ``start``.

    The ramp is straight from where ``start`` puts the end effector, in steps small enough to stay
    on one arm configuration. It is for a robot whose state is a measured pose, not joints.
    """
    begin = chain.fk(start)
    turn = _rotation_vector(pose[:3, :3], begin[:3, :3])
    angle = float(np.linalg.norm(turn))
    axis = turn / angle if angle > 1e-12 else turn
    targets = np.tile(np.eye(4), (_RAMP_STEPS, 1, 1))
    for index, fraction in enumerate(np.linspace(0.0, 1.0, _RAMP_STEPS + 1)[1:]):
        targets[index, :3, :3] = _axis_angle(axis, fraction * angle) @ begin[:3, :3]
        targets[index, :3, 3] = begin[:3, 3] + fraction * (pose[:3, 3] - begin[:3, 3])
    followed = follow(chain, targets, start, tolerance, tolerance)
    return followed if isinstance(followed, Stalled) else followed[-1]


def blocked_veto(
    chain: Chain,
    stalled: Stalled,
    part: str,
    keyframe: int,
    time: float,
    target: NDArray[np.float64],
    reached: NDArray[np.float64],
) -> Veto:
    """A veto naming where the path stopped and why.

    It names the joint held at its limit, if any, and whether another posture reaches the pose.
    ``target`` and ``reached`` are the setpoint at ``time`` and the closest pose the arm got to,
    on the part's own dimensions.
    """
    joint = None
    if stalled.joint is not None:
        link = chain.joints[stalled.joint]
        value = float(stalled.joints[stalled.joint])
        limit = link.high if abs(value - link.high) < abs(value - link.low) else link.low
        joint = BlockingJoint(link.name, value, limit, "m" if link.kind == "prismatic" else "rad")
    short = (
        f"{np.linalg.norm(stalled.error[:3]) * 1000:.0f} mm and "
        f"{np.degrees(np.linalg.norm(stalled.error[3:])):.1f} deg short"
    )
    where = f"{part}, keyframe {keyframe} at t={time:.2f} s"
    if not stalled.reachable_elsewhere:
        reason = (
            f"{where}: pose unreachable. No arm configuration reaches it; "
            f"the closest the arm got is {short}."
        )
        return Veto(
            reason, blocked=Blocked("unreachable", part, keyframe, time, target, reached, joint)
        )
    if joint is None:
        cause = "The arm cannot follow it from its current configuration."
    elif joint.unit == "m":
        cause = f"{joint.name} is held at its {joint.limit:.3f} m limit."
    else:
        cause = f"{joint.name} is held at its {np.degrees(joint.limit):.1f} deg limit."
    reason = f"{where}: path blocked, {short}. {cause} {_ANOTHER_WAY}"
    return Veto(
        reason, blocked=Blocked("path_blocked", part, keyframe, time, target, reached, joint)
    )


def _axis_angle(axis: Matrix, angle: float) -> Matrix:
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + s * k + (1.0 - c) * (k @ k)


def _rotation_vector(target: Matrix, current: Matrix) -> Matrix:
    """The rotation vector taking rotation ``current`` to ``target``, in the base frame."""
    delta = target @ current.T
    axis = np.array(
        [delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]]
    )
    norm = float(np.linalg.norm(axis))
    angle = math.atan2(norm / 2.0, (np.trace(delta) - 1.0) / 2.0)
    if angle < 1e-12:
        return np.zeros(3)
    if norm < 1e-9:
        values, vectors = np.linalg.eigh((delta + np.eye(3)) / 2.0)
        return vectors[:, int(np.argmax(values))] * angle
    return axis / norm * angle


def _box_qp(H: Matrix, g: Matrix, low: Matrix, high: Matrix, iterations: int = 50) -> Matrix:
    """Minimise ``0.5 x'Hx - g'x`` for positive definite ``H`` within ``low <= x <= high``.

    ``low <= 0 <= high`` is required.
    """
    x = np.zeros_like(g)
    for _ in range(iterations):
        grad = H @ x - g
        free = ~(((x <= low) & (grad > 0)) | ((x >= high) & (grad < 0)))
        if not free.any() or np.abs(grad[free]).max() < 1e-10:
            break
        step = np.zeros_like(x)
        step[free] = np.linalg.solve(H[np.ix_(free, free)], -grad[free])
        cost = 0.5 * x @ H @ x - g @ x
        scale = 1.0
        while True:
            moved = np.clip(x + scale * step, low, high)
            gain = 1e-4 * grad @ (moved - x)
            if 0.5 * moved @ H @ moved - g @ moved <= cost + gain or scale < 1e-12:
                break
            scale *= 0.5
        x = moved
    return x


def _pose_error(chain: Chain, target: Matrix, q: Matrix) -> tuple[Matrix, Matrix]:
    end, jacobian = chain.kinematics(q)
    error = np.concatenate(
        [target[:3, 3] - end[:3, 3], _rotation_vector(target[:3, :3], end[:3, :3])]
    )
    return error, jacobian


def _arrived(error: Matrix, tolerance: Tolerance) -> bool:
    return bool(
        np.linalg.norm(error[:3]) < tolerance.position_m
        and np.linalg.norm(error[3:]) < tolerance.rotation_rad
    )


def _weights(tolerance: Tolerance) -> Matrix:
    """Row weights that count a rotation error as much as the position error as far off."""
    return np.r_[np.ones(3), np.full(3, tolerance.position_m / tolerance.rotation_rad)]


def _newton(
    chain: Chain, target: Matrix, q: Matrix, tolerance: Tolerance
) -> tuple[Matrix, Matrix, Matrix]:
    error, jacobian = _pose_error(chain, target, q)
    weights = _weights(tolerance)
    weighted = weights[:, None] * jacobian
    return (
        error,
        weighted.T @ weighted + _DAMPING * np.eye(len(q)),
        weighted.T @ (weights * error),
    )


def _track(
    chain: Chain, target: Matrix, q: Matrix, tolerance: Tolerance, iterations: int
) -> tuple[Matrix, Matrix]:
    low, high = chain.low, chain.high
    for _ in range(iterations):
        error, H, g = _newton(chain, target, q, tolerance)
        if _arrived(error, tolerance):
            return q, error
        dq = _box_qp(H, g, np.maximum(low - q, -_MAX_STEP_RAD), np.minimum(high - q, _MAX_STEP_RAD))
        if np.abs(dq).max() < 1e-9:
            break
        q = np.clip(q + dq, low, high)
    error, _ = _pose_error(chain, target, q)
    return q, error


def _blocking_joint(chain: Chain, target: Matrix, q: Matrix, tolerance: Tolerance) -> int | None:
    """The joint at a limit whose unconstrained step would go furthest past it."""
    _, H, g = _newton(chain, target, q, tolerance)
    wanted = np.linalg.solve(H, g)
    pinned = ((q <= chain.low) & (wanted < 0)) | ((q >= chain.high) & (wanted > 0))
    if not pinned.any():
        return None
    return int(np.argmax(np.where(pinned, np.abs(wanted), 0.0)))


def _reachable_elsewhere(
    chain: Chain, target: Matrix, stalled: Matrix, tolerance: Tolerance
) -> bool:
    """Whether ``target`` is reached at other joints than ``stalled``, from spread-out seeds."""
    low = np.maximum(chain.low, -math.pi)
    high = np.minimum(chain.high, math.pi)
    turns = (chain.high - chain.low) > 2 * math.pi + 1e-6
    seeds = np.random.default_rng(0).uniform(low, high, (_SEARCH_SEEDS, len(low)))
    for seed in seeds:
        q, error = _track(chain, target, seed, tolerance, _SEARCH_ITERATIONS)
        gap = q - stalled
        gap[turns] = np.arctan2(np.sin(gap[turns]), np.cos(gap[turns]))
        if _arrived(error, tolerance) and np.abs(gap).max() > _ANOTHER_CONFIGURATION_RAD:
            return True
    return False
