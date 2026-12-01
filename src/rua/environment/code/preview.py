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
from rua.environment.control.reply import _values

if TYPE_CHECKING:
    from rua.environment.code.control import CodeControl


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
        outcome, rows, poses, _ = plan(
            keyframes, None, obs, control.embodiment.measure(obs["data"])
        )

    if outcome.status != "completed":
        return _no(outcome.status == "vetoed", outcome.reason)
    if obs["terminated"]:
        return _no(False, "the episode has ended")
    return _planned(control, outcome.target, rows, poses)


def _no(vetoed: bool, reason: str | None) -> dict[str, Any]:
    from rua.environment.code.control import _least_seconds  # noqa: PLC0415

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
    ticks = min(len(rows), control._max_ticks)  # noqa: SLF001
    path = np.asarray(poses, dtype=np.float64)[:ticks]
    scale = np.array([math.degrees(1.0) if column.dim.is_angle else 1.0 for column in spec.columns])
    end: dict[str, Any] = {}
    for name, values in spec.split(np.asarray(target)).items():
        part = spec.part(name)
        shown = _values(part, values)
        end[name] = shown if isinstance(shown, dict) else {part.dims[0].name: shown}
    return {
        "ok": True,
        "reason": None,
        "min_duration_s": None,
        "duration_s": round(ticks / control.rate, 4),
        "steps": ticks,
        "end": end,
        "path": path * scale,
        "columns": [f"{column.part.name}.{column.dim.name}" for column in spec.columns],
    }
