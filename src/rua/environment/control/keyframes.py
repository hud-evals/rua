"""Turn one tool call's raw waypoints into a ``Call`` or a ``Refusal``. Pure."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from rua.environment.control.spaces import TOOLS
from rua.environment.orientation import euler_to_xyzw, matrix_to_xyzw, xyzw_to_euler, xyzw_to_matrix

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from rua.environment.control.settings import Settings
    from rua.environment.control.spaces import Space, ToolName


@dataclass(frozen=True)
class Call:
    """A parsed call. ``targets`` are absolute, in metres and radians, one row per keyframe."""

    tool: ToolName
    times: NDArray[np.float64]
    targets: NDArray[np.float64]
    note: str | None


@dataclass(frozen=True)
class Refusal:
    """A bad call. Nothing plays and the agent gets the reason."""

    reason: str


def parse(
    tool: ToolName,
    waypoints: list[dict[str, float | None]],
    note: str | None,
    *,
    space: Space,
    start: NDArray[np.float64],
    settings: Settings,
    rate: float,
) -> Call | Refusal:
    """Resolve keyframes against ``start``. Angles arrive in degrees and leave in radians."""
    per_tick = settings.path_density == "per_tick"
    if not waypoints:
        return Refusal("waypoints is empty. Give at least one keyframe.")
    if not per_tick and len(waypoints) > settings.max_keyframes:
        return Refusal(
            f"{len(waypoints)} keyframes is too many. At most {settings.max_keyframes} per call."
        )
    known = {dim.name for dim in space.dims} | {"t"}
    offsets = TOOLS[tool][1]
    groups = space.rotation_groups() if offsets else []
    rotating = {i for group in groups for i in group}
    command = _initial_command(space, start, offsets)
    target = np.array(start, dtype=np.float64)
    times: list[float] = []
    targets: list[NDArray[np.float64]] = []

    for number, waypoint in enumerate(waypoints, start=1):
        label = f"keyframe {number}"
        unknown = sorted(set(waypoint) - known)
        if unknown:
            return Refusal(f"{label}: unknown dimension {unknown[0]!r}.")
        for i, dim in enumerate(space.dims):
            raw = waypoint.get(dim.name)
            if raw is None:
                continue
            if not _finite(raw):
                return Refusal(f"{label}: {dim.name} must be a finite number, got {raw!r}.")
            command[i] = math.radians(raw) if dim.is_angle else float(raw)

        previous = target
        target = np.array(command, dtype=np.float64)
        if offsets:
            for i, dim in enumerate(space.dims):
                if dim.relative and i not in rotating:
                    target[i] = start[i] + command[i]
            for group in groups:
                target[list(group)] = _compose(command[list(group)], start[list(group)])
        for i, dim in enumerate(space.dims):
            if dim.wraps:
                target[i] = previous[i] + _wrap(target[i] - previous[i])
            elif not dim.is_angle and not dim.low <= target[i] <= dim.high:
                return Refusal(
                    f"{label}: {dim.name}={target[i]:.4g} is outside the range "
                    f"[{dim.low:.4g}, {dim.high:.4g}]."
                )

        given = waypoint.get("t")
        previous_time = times[-1] if times else 0.0
        if per_tick:
            if given is not None:
                return Refusal(f"{label}: t is not allowed, keyframes play one per tick.")
            time = number / rate
        elif given is None:
            time = previous_time + _default_step(previous, target, space, settings, rate)
        elif (
            isinstance(given, bool)
            or not isinstance(given, int | float)
            or not math.isfinite(given)
        ):
            return Refusal(f"{label}: t must be a finite number, got {given!r}.")
        elif given <= 0:
            return Refusal(
                f"{label}: t={given:g} must be above 0. t counts seconds from the call start, "
                "where the hand already is, so give the time each keyframe is reached."
            )
        elif given <= previous_time:
            return Refusal(
                f"{label}: t={given:g} must be above the previous keyframe's {previous_time:g}."
            )
        else:
            time = float(given)
        times.append(time)
        targets.append(target)

    return Call(tool, np.array(times), np.vstack(targets), note)


def _initial_command(
    space: Space, start: NDArray[np.float64], offsets: bool
) -> NDArray[np.float64]:
    command = np.array(start, dtype=np.float64)
    if offsets:
        for i, dim in enumerate(space.dims):
            if dim.relative:
                command[i] = 0.0
    return command


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _matrix(rpy: NDArray[np.float64]) -> NDArray[np.float64]:
    return xyzw_to_matrix(euler_to_xyzw(float(rpy[0]), float(rpy[1]), float(rpy[2])))


def _compose(offset: NDArray[np.float64], start: NDArray[np.float64]) -> NDArray[np.float64]:
    """Roll, pitch, yaw of ``R(offset) @ R(start)``, a rotation about the fixed base axes."""
    rotation = _matrix(offset) @ _matrix(start)
    return np.array(xyzw_to_euler(matrix_to_xyzw(rotation)), dtype=np.float64)


def _default_step(
    previous: NDArray[np.float64],
    target: NDArray[np.float64],
    space: Space,
    settings: Settings,
    rate: float,
) -> float:
    steps = [
        abs(target[i] - previous[i])
        / (settings.default_speed * (2 * math.pi if dim.is_angle else dim.high - dim.low))
        for i, dim in enumerate(space.dims)
    ]
    return max(max(steps), 1.0 / rate)
