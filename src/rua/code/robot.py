"""The workspace's ``robot`` client: result types, exceptions and one method per request.

A cell sees ``robot`` and nothing else of the robot. A script gets the same handle from
``rua.connect()``, and a cell's ``show``, ``segment`` and ``track`` as ``rua.show`` and so on.
Each call is one request over a unix socket to the control, which checks it and plays it, one
request at a time for the episode. The workspace loads this file as the
top-level modules ``robot`` and ``rua``, next to ``wire.py``, so it names only the standard
library and numpy.

To add a call, write a method with ``@request("<name>")``. The method exists only when the control
serves a request of that name, so a call a setting switches off is not in the namespace at all.
"""

from __future__ import annotations

import json
import socket
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import wire

if TYPE_CHECKING:
    from collections.abc import Callable

SETTINGS = Path("/run/rua/kernel.json")
HELPERS: dict[str, Any] = {}  # the kernel's own, else this process's once a script asks
RUN = f"script {uuid.uuid4().hex[:8]}"  # what the result counts calls by; the kernel's is the cell


class MoveError(Exception):
    """A request the control refused. ``reason`` is the text direct control gives."""

    __module__ = "robot"

    def __init__(self, reason: str, **extra: Any) -> None:
        super().__init__(reason)
        self.reason = reason
        for name, value in extra.items():
            setattr(self, name, value)


class Refused(MoveError):
    """The call is not valid, or asks for something outside the robot's ranges. Nothing moved."""

    __module__ = "robot"


class Vetoed(MoveError):
    """The robot cannot do this motion as asked. Nothing moved. ``min_duration_s`` is the least
    time the whole motion needs, or ``None`` when the reason names none."""

    __module__ = "robot"
    min_duration_s: float | None = None


class EpisodeOver(MoveError):
    """The episode has ended, so the robot takes no more motion."""

    __module__ = "robot"


class ServiceError(Exception):
    """A model service gave no usable answer: it is down, it was too slow or it sent something
    that does not match. ``service`` names it. The robot is unaffected and the kernel keeps
    running, so the cell may carry on without it."""

    __module__ = "robot"
    service: str | None = None

    def __init__(self, reason: str, **extra: Any) -> None:
        super().__init__(reason)
        self.reason = reason
        for name, value in extra.items():
            setattr(self, name, value)


ERRORS: dict[str, type[Exception]] = {
    "Refused": Refused,
    "Vetoed": Vetoed,
    "EpisodeOver": EpisodeOver,
    "ServiceError": ServiceError,
}


@dataclass(frozen=True)
class Camera:
    """One camera's image. The fields after ``rgb`` are ``None`` until the env gives them.

    ``K`` is the pinhole intrinsics in pixels, ``pose`` the 4 by 4 camera-to-``frame`` transform
    (camera x right, y down, z forward) and ``depth`` the z-depth in metres, NaN where nothing
    was hit.
    """

    rgb: np.ndarray
    depth: np.ndarray | None = None
    depth_source: str | None = None
    K: np.ndarray | None = None
    pose: np.ndarray | None = None
    frame: str | None = None


@dataclass(frozen=True)
class Observation:
    """The robot now. ``state`` maps a part name to its dimensions and their values, in the
    units of the ``move`` call. ``t`` is episode seconds and ``step`` the ticks played."""

    state: dict[str, Any]
    cameras: dict[str, Camera]
    t: float
    step: int
    ended: bool = False


@dataclass(frozen=True)
class MoveResult:
    """What direct control's reply body says about a move, as attributes. ``parts`` holds each
    part's measured state and, for the parts the move named, its gap to the target. A part is
    also an attribute: ``result.arm`` is ``result.parts["arm"]``."""

    status: str
    elapsed_s: float
    steps: int
    parts: dict[str, Any]
    state: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    settle: Any = None

    def __getattr__(self, name: str) -> Any:
        parts = self.__dict__.get("parts", {})
        if name in parts:
            return parts[name]
        raise AttributeError(name)


@dataclass(frozen=True)
class StepResult:
    """The robot after one step: ``state`` as in an ``Observation``, ``step`` the ticks played,
    ``t`` the episode seconds and ``ended`` whether the episode has ended."""

    state: dict[str, Any]
    step: int
    t: float
    ended: bool = False


@dataclass(frozen=True)
class Preview:
    """What ``robot.move`` would do with the same keyframes from the state now, with nothing
    played. When ``ok`` is false, ``reason`` is the text ``move`` would raise with, and
    ``min_duration_s`` is the least time a veto names. Otherwise ``steps`` and ``duration_s`` are
    the planned setpoints, ``end`` the planned end value of each part, and ``path`` the setpoint
    of each tick, one row per tick and one column per entry of ``columns`` (``"arm.x"``), in the
    units of ``robot.spec``."""

    ok: bool
    reason: str | None
    min_duration_s: float | None
    duration_s: float | None
    steps: int
    end: dict[str, Any] | None
    path: np.ndarray | None
    columns: list[str]


@dataclass(frozen=True)
class Spec:
    """The robot's parts with ranges, units and frames, the same text the move tool states."""

    text: str
    control_rate: float
    parts: dict[str, Any]

    def __str__(self) -> str:
        return self.text


def request(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Mark a ``Robot`` method as the client of the control's request ``name``."""

    def mark(function: Callable[..., Any]) -> Callable[..., Any]:
        function.request = name  # type: ignore[attr-defined]
        return function

    return mark


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not a number, string, list or dict")


def __getattr__(name: str) -> Any:
    if name not in ("show", "segment", "track"):
        raise AttributeError(f"module 'rua' has no attribute {name!r}")
    if not HELPERS:
        import helpers  # noqa: PLC0415

        settings = json.loads(SETTINGS.read_text())
        HELPERS.update(
            helpers.served(
                connect()._call,  # noqa: SLF001
                settings["enabled"],
                Path(settings["workspace"]),
                settings["max_images"],
                script=True,
            )
        )
    if name not in HELPERS:
        raise AttributeError(f"rua.{name} needs its model service, which is not configured")
    return HELPERS[name]


def connect() -> Robot:
    """The robot, as a cell's ``robot`` is: the calls the control serves, on its socket."""
    settings = json.loads(SETTINGS.read_text())
    return Robot(settings["socket"], settings["enabled"])


class Robot:
    """The one handle on the robot. Its calls block until the control has answered."""

    Refused = Refused
    Vetoed = Vetoed
    EpisodeOver = EpisodeOver
    MoveError = MoveError
    ServiceError = ServiceError

    def __init__(self, path: str, enabled: list[str]) -> None:
        self._path = path
        self._enabled = frozenset(enabled)
        self._spec: Spec | None = None

    def __getattribute__(self, name: str) -> Any:
        value = object.__getattribute__(self, name)
        served = getattr(value, "request", None)
        if served is not None and served not in object.__getattribute__(self, "_enabled"):
            raise AttributeError(f"'robot' has no attribute {name!r}")
        return value

    def __dir__(self) -> list[str]:
        served = object.__getattribute__(self, "_enabled")
        return [
            name
            for name in dir(type(self))
            if not name.startswith("_")
            and getattr(getattr(type(self), name), "request", None) in {None, *served}
        ]

    def __repr__(self) -> str:
        return "<robot>"

    def _call(self, name: str, **args: Any) -> Any:
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(self._path)
            wire.send(sock, {"name": name, "args": args, "run": RUN})
            reply = wire.recv(sock)
        if reply is None:
            raise MoveError("the control closed the connection without an answer")
        if "error" in reply:
            error = reply["error"]
            kind = ERRORS.get(error["kind"], MoveError)
            raise kind(error["reason"], **error.get("extra", {}))
        return reply["value"]

    @property
    def spec(self) -> Spec:
        """The parts, dimensions, ranges, units, frames and control rate."""
        if self._spec is None:
            self._spec = Spec(**self._call("spec"))
        return self._spec

    @request("observe")
    def observe(self) -> Observation:
        """The state and every camera now. Plays no tick."""
        value = self._call("observe")
        cameras = {name: Camera(**fields) for name, fields in value.pop("cameras").items()}
        return Observation(cameras=cameras, **value)

    @request("move")
    def move(self, keyframes: list[dict[str, Any]]) -> MoveResult:
        """Play keyframes exactly as the ``move`` tool would, and return when the motion ends.

        Raises ``robot.Refused`` or ``robot.Vetoed`` with the tool's reason, and then the robot
        has not moved.
        """
        plain = json.loads(json.dumps(keyframes, default=_plain))
        return MoveResult(**self._call("move", keyframes=plain))

    @request("step")
    def step(self, targets: dict[str, Any]) -> StepResult:
        """Play one control tick toward ``targets``, one keyframe without ``t``.

        The tick is checked against the previous command, not the measured value. Raises
        ``robot.Refused`` or ``robot.Vetoed`` and plays nothing when it is not allowed.
        """
        plain = json.loads(json.dumps(targets, default=_plain))
        return StepResult(**self._call("step", targets=plain))

    @request("preview")
    def preview(self, keyframes: list[dict[str, Any]]) -> Preview:
        """Check keyframes as ``robot.move`` would and play nothing. A refusal or a veto comes
        back as ``ok=False`` with its reason, and is not raised."""
        plain = json.loads(json.dumps(keyframes, default=_plain))
        return Preview(**self._call("preview", keyframes=plain))
