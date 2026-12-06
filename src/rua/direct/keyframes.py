"""Turn one tool call's raw keyframes into a ``Call`` or a ``Refusal``. Pure."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from rua.direct import rotation
from rua.direct.settings import MAX_OBSERVED
from rua.direct.spaces import SPACES
from rua.orientation import euler_to_xyzw, matrix_to_xyzw, xyzw_to_euler, xyzw_to_matrix

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from rua.direct.settings import Settings
    from rua.direct.spaces import Part, RobotSpec

_RANGE_SLACK = 1e-9


@dataclass(frozen=True)
class Call:
    """A parsed call. ``targets`` are absolute, flat on the spec's columns, in metres and
    radians, one row per keyframe. ``start`` is where the curve begins: the held value (the last
    command, or the measured value before the first) for every column but an offset, which begins
    at its measured value. ``named`` are the parts the call gave a value. ``observe`` marks the
    keyframes whose motion the reply shows."""

    times: NDArray[np.float64]
    targets: NDArray[np.float64]
    start: NDArray[np.float64]
    named: frozenset[str]
    note: str | None
    observe: tuple[bool, ...]


@dataclass(frozen=True)
class Refusal:
    """A bad call. Nothing plays and the agent gets the reason."""

    reason: str


def parse(
    keyframes: list[dict[str, Any]],
    note: str | None,
    *,
    spec: RobotSpec,
    start: NDArray[np.float64],
    settings: Settings,
    rate: float,
    held: NDArray[np.float64] | None = None,
    origins: Mapping[str, NDArray[np.float64]] | None = None,
) -> Call | Refusal:
    """Resolve keyframes against ``start``, the measured value of every column.

    A grip part is a bare number and every other part an object of dimensions. A part or
    dimension that is missing or null keeps its previous value: ``held`` (each column's last
    command, ``start`` by default) until a keyframe sets it. A column the call never sets stays
    at its held value for the whole call. Angles arrive in degrees and leave in radians. An
    offset part (``ee_delta``) is added to ``start``, not to the previous keyframe, so an offset
    left out stays at the measured pose. ``observe`` is a keyframe key only when
    ``settings['observe']`` is on, and at most ``MAX_OBSERVED`` keyframes may set it.

    An ``ee_abs`` part's orientation keys follow ``settings['rotation']`` (see
    ``rua.direct.rotation``) and are converted to the embodiment's own roll, pitch and yaw.
    ``origins`` holds each part's roll, pitch and yaw at the episode's start, which the
    ``offsets`` format needs.
    """
    held = np.array(start if held is None else held, dtype=np.float64)
    per_tick = settings["path_density"] == "per_tick"
    if not keyframes:
        return Refusal("keyframes is empty. Give at least one keyframe.")
    if not per_tick and len(keyframes) > settings["max_keyframes"]:
        return Refusal(
            f"{len(keyframes)} keyframes is too many. At most {settings['max_keyframes']} per call."
        )
    parts = {part.name: part for part in spec.parts}
    offsets = np.zeros(len(spec.columns), dtype=bool)
    for part in spec.parts:
        offsets[spec.slices[part.name]] = SPACES[part.space].offsets
    command = np.where(offsets, 0.0, held)
    wraps = np.array([column.dim.wraps for column in spec.columns], dtype=bool)
    named: set[str] = set()
    times: list[float] = []
    targets: list[NDArray[np.float64]] = []
    observe: list[bool] = []
    keys = {"t", "observe"} if settings["observe"] else {"t"}

    for number, keyframe in enumerate(keyframes, start=1):
        label = f"keyframe {number}"
        unknown = sorted(set(keyframe) - set(parts) - keys)
        if unknown:
            return Refusal(
                f"{label}: unknown part {unknown[0]!r}. The parts are {', '.join(parts)}."
            )
        watch = keyframe.get("observe")
        if watch is not None and not isinstance(watch, bool):
            return Refusal(f"{label}: observe must be true, false or null, got {watch!r}.")
        observe.append(bool(watch))
        if sum(observe) > MAX_OBSERVED:
            return Refusal(
                f"{label}: observe is set on more than {MAX_OBSERVED} keyframes. At most "
                f"{MAX_OBSERVED} keyframes of a call may observe."
            )
        touched: set[int] = set()
        for part in spec.parts:
            raw = keyframe.get(part.name)
            if raw is None:
                continue
            error = _assign(
                command,
                spec.slices[part.name],
                part,
                raw,
                touched,
                settings["rotation"],
                (origins or {}).get(part.name),
            )
            if error is not None:
                return Refusal(f"{label}: {error}")
            named.add(part.name)

        target = _absolute(spec, command, start)
        for i, column in enumerate(spec.columns):
            dim = column.dim
            if (
                not dim.wraps
                and i in touched
                and not (dim.low - _RANGE_SLACK <= target[i] <= dim.high + _RANGE_SLACK)
            ):
                return Refusal(
                    f"{label}: {column.part.name} {dim.name}={_shown(dim.is_angle, target[i])} is "
                    f"outside the range [{_shown(dim.is_angle, dim.low)}, "
                    f"{_shown(dim.is_angle, dim.high)}]."
                )

        given = keyframe.get("t")
        previous_time = times[-1] if times else 0.0
        if per_tick:
            if given is not None:
                return Refusal(f"{label}: t is not allowed, keyframes play one per tick.")
            time = number / rate
        elif given is None:
            return Refusal(
                f"{label}: t is required. Give the seconds from the call start at which this "
                "keyframe is reached."
            )
        elif not _finite(given):
            return Refusal(f"{label}: t must be a finite number, got {given!r}.")
        elif given <= 0:
            return Refusal(
                f"{label}: t={given:g} must be above 0. t counts seconds from the call start, "
                "where the robot already is, so give the time each keyframe is reached."
            )
        elif given <= previous_time:
            return Refusal(
                f"{label}: t={given:g} must be above the previous keyframe's {previous_time:g}."
            )
        else:
            time = float(given)
        times.append(time)
        targets.append(target)

    # A hand or grip held back by contact or a compliant controller measures short of its command;
    # restarting from the measurement would first move the setpoint back to it.
    begin = np.where(offsets, start, held)
    rows = np.vstack(targets)
    previous = begin
    for row in rows:
        row[wraps] = previous[wraps] + _wrap(row[wraps] - previous[wraps])
        previous = row
    return Call(np.array(times), rows, begin, frozenset(named), note, tuple(observe))


def _assign(
    command: NDArray[np.float64],
    span: slice,
    part: Part,
    raw: object,
    touched: set[int],
    fmt: str,
    origin: NDArray[np.float64] | None,
) -> str | None:
    """Write one part's values into ``command``. Returns the refusal reason on a bad value."""
    first = span.start
    if part.space == "grip":
        values: dict[str, object] = {"grip": raw}
        if isinstance(raw, dict):
            return f"{part.name} is a bare number from 0 (open) to 1 (closed), not an object."
    elif isinstance(raw, dict):
        values = raw
    else:
        return f"{part.name} must be an object of its dimensions, got {raw!r}."
    turns = rotation.rotates(part)
    angles = rotation.keys(part, fmt) if turns else ()
    names = [dim.name for dim in part.dims]
    allowed = [name for name in names if not (turns and name in rotation.ANGLES)] + list(angles)
    unknown = sorted(set(values) - set(allowed))
    if unknown:
        return (
            f"{part.name} has no dimension {unknown[0]!r}. Its dimensions are {', '.join(allowed)}."
        )
    for i, dim in enumerate(part.dims):
        value = values.get(dim.name)
        if value is None or (turns and dim.name in rotation.ANGLES):
            continue
        if not _finite(value):
            return f"{part.name} {dim.name} must be a finite number, got {value!r}."
        command[first + i] = math.radians(value) if dim.is_angle else float(value)  # type: ignore[arg-type]
        touched.add(first + i)
    given = {name: values[name] for name in angles if values.get(name) is not None}
    if given:
        assert part.rotation is not None
        rows = [first + i for i in part.rotation]
        result = rotation.assign(part, fmt, given, command[rows], origin)
        if isinstance(result, str):
            return result
        command[rows] = result
        touched.update(rows)
    return None


def _absolute(
    spec: RobotSpec, command: NDArray[np.float64], start: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The command as absolute values: an offset part is added to its start, a rotation composed."""
    target = np.array(command)
    for part in spec.parts:
        if not SPACES[part.space].offsets:
            continue
        span = spec.slices[part.name]
        target[span] = start[span] + command[span]
        if (group := part.rotation) is not None:
            rows = [span.start + i for i in group]
            target[rows] = _compose(command[rows], start[rows])
    return target


def _finite(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _shown(angle: bool, value: float) -> str:
    return f"{math.degrees(value):.4g} deg" if angle else f"{value:.4g}"


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _matrix(rpy: NDArray[np.float64]) -> NDArray[np.float64]:
    return xyzw_to_matrix(euler_to_xyzw(float(rpy[0]), float(rpy[1]), float(rpy[2])))


def _compose(offset: NDArray[np.float64], start: NDArray[np.float64]) -> NDArray[np.float64]:
    """Roll, pitch, yaw of ``R(offset) @ R(start)``, a rotation about the fixed base axes."""
    rotation = _matrix(offset) @ _matrix(start)
    return np.array(xyzw_to_euler(matrix_to_xyzw(rotation)), dtype=np.float64)
