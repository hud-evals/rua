"""``robot.preview``: the checks of ``robot.move`` on a fresh observation, with nothing played.

The handler asks the parent's planning (schema, parse, speed and acceleration vetoes, the
embodiment's ``realize``) the question ``move`` asks, and stops before the first tick. It opens no
recording, pushes no frame and changes no held value, so a preview leaves the episode exactly as
it was. A refusal or a veto is an answer here, not an exception.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
from jsonschema import ValidationError, validate

from rua.capabilities import RobotClient
from rua.direct import rotation as orientation
from rua.direct.reply import _values

if TYPE_CHECKING:
    from collections.abc import Mapping

    from rua.code.control import CodeControl
    from rua.direct import RobotSpec


async def serve_preview(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    keyframes = args["keyframes"]
    try:
        validate({"keyframes": keyframes}, control.move_tool.parameters)
    except ValidationError as exc:
        where = "/".join(str(step) for step in exc.absolute_path)
        return _no(False, f"{where}: {exc.message}" if where else exc.message)

    lock, robot, plan = control._lock, control._robot, control._plan  # noqa: SLF001
    async with lock:
        client = await RobotClient.connect(robot)
        try:
            # What ``move`` plans from, so the answer is the one ``move`` would give.
            obs = await client.get_observation(privileged=True)
        finally:
            await client.close()
        measured = control.embodiment.measure(obs["data"])
        control.origins(measured)
        outcome, rows, poses, _ = plan(keyframes, None, obs, measured)

    if outcome.status != "completed":
        return _no(outcome.status == "vetoed", outcome.reason)
    if obs["terminated"]:
        return _no(False, "the episode has ended")
    return _planned(control, outcome.target, rows, poses)


def _no(vetoed: bool, reason: str | None) -> dict[str, Any]:
    from rua.code.control import _least_seconds  # noqa: PLC0415

    return {
        "ok": False,
        "reason": reason,
        "min_duration_s": _least_seconds(reason) if vetoed else None,
        "duration_s": None,
        "steps": 0,
        "end": None,
        "path": None,
        "columns": [],
    }


def _planned(control: CodeControl, target: Any, rows: Any, poses: Any) -> dict[str, Any]:
    spec = control._spec  # noqa: SLF001
    fmt, origins = control.settings["rotation"], control._episode.origins  # noqa: SLF001
    ticks = min(len(rows), control._max_ticks)  # noqa: SLF001
    end: dict[str, Any] = {}
    for name, values in spec.split(np.asarray(target)).items():
        part = spec.part(name)
        shown = _values(part, values, fmt, origins.get(name))
        end[name] = shown if isinstance(shown, dict) else {part.dims[0].name: shown}
    columns, path = _path(spec, np.asarray(poses, dtype=np.float64)[:ticks], fmt, origins)
    return {
        "ok": True,
        "reason": None,
        "min_duration_s": None,
        "duration_s": round(ticks / control.rate, 4),
        "steps": ticks,
        "end": end,
        "path": path,
        "columns": columns,
    }


def _path(
    spec: RobotSpec, poses: Any, fmt: str, origins: Mapping[str, Any]
) -> tuple[list[str], np.ndarray]:
    """The setpoint of each tick with orientations in the ``fmt`` format, angles in degrees."""
    columns: list[str] = []
    blocks: list[np.ndarray] = []
    for part in spec.parts:
        block = poses[:, spec.slices[part.name]]
        turns = orientation.rotates(part)
        for index, dim in enumerate(part.dims):
            if not (turns and dim.name in orientation.ANGLES):
                columns.append(f"{part.name}.{dim.name}")
                blocks.append(block[:, index] * (math.degrees(1.0) if dim.is_angle else 1.0))
        if turns:
            rows = list(part.rotation or ())
            shown = [
                _flatten(orientation.show(part, fmt, row[rows], origins.get(part.name)))
                for row in block
            ]
            for key in shown[0]:
                columns.append(f"{part.name}.{key}")
                blocks.append(np.array([entry[key] for entry in shown]))
    return columns, np.stack(blocks, axis=1) if blocks else np.empty((len(poses), 0))


def _flatten(shown: Mapping[str, Any]) -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in shown.items():
        if isinstance(value, dict):
            flat.update({f"{key}.{inner}": number for inner, number in value.items()})
        else:
            flat[key] = value
    return flat
