"""Ablation settings for direct control. Each field has one standard default."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, get_args

if TYPE_CHECKING:
    from collections.abc import Mapping

PathDensity = Literal["keyframes", "per_tick"]
FrameUnit = Literal["steps", "seconds"]

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class Settings:
    """One field per ablation factor or open decision. Robot constants live in embodiments."""

    path_density: PathDensity = "keyframes"
    frame_history: tuple[float, ...] = (0.0,)
    frame_unit: FrameUnit = "steps"
    max_call_s: float = 10.0
    max_keyframes: int = 10
    notes: bool = True
    hindsight: bool = False
    settle: bool = False
    describe_cameras: bool = True
    observe_frames: int = 0

    def __post_init__(self) -> None:
        if self.path_density not in get_args(PathDensity):
            raise ValueError(f"path_density must be one of {get_args(PathDensity)}")
        if self.frame_unit not in get_args(FrameUnit):
            raise ValueError(f"frame_unit must be one of {get_args(FrameUnit)}")
        history = self.frame_history
        if not history or history[-1] != 0 or any(a >= b for a, b in pairwise(history)):
            raise ValueError("frame_history must increase and end at 0 (now)")
        if self.max_call_s <= 0 or self.max_keyframes < 1:
            raise ValueError("max_call_s and max_keyframes must be positive")
        if self.observe_frames < 0:
            raise ValueError("observe_frames must be 0 (off) or more")

    def images_per_reply(self, cameras: int) -> int:
        """The most images one reply carries: the history frames and every observed moment."""
        return cameras * (len(self.frame_history) + self.observe_frames)

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> Settings:
        """Read ``RUA_DC_<FIELD>`` variables. An unset one keeps its default."""
        values: dict[str, object] = {}
        for name, parse in _PARSERS.items():
            variable = f"RUA_DC_{name.upper()}"
            raw = environ.get(variable)
            if raw is None:
                continue
            try:
                values[name] = parse(raw)
                cls(**{name: values[name]})  # type: ignore[arg-type]
            except ValueError as error:
                raise ValueError(f"{variable}={raw!r}: {error}") from error
        return cls(**values)  # type: ignore[arg-type]


def _flag(raw: str) -> bool:
    word = raw.strip().lower()
    if word in _TRUE:
        return True
    if word in _FALSE:
        return False
    raise ValueError("expected 0 or 1")


def _numbers(raw: str) -> tuple[float, ...]:
    return tuple(float(part) for part in raw.split(","))


_PARSERS = {
    "path_density": str.strip,
    "frame_history": _numbers,
    "frame_unit": str.strip,
    "max_call_s": float,
    "max_keyframes": int,
    "notes": _flag,
    "hindsight": _flag,
    "settle": _flag,
    "describe_cameras": _flag,
    "observe_frames": int,
}
