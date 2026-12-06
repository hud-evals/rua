"""Interface settings for direct control: one default each, set in code or by ``RUA_DC_<NAME>``."""

from __future__ import annotations

import os
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from rua.direct.rotation import FORMATS

if TYPE_CHECKING:
    from collections.abc import Mapping

Settings = dict[str, Any]

MAX_OBSERVED = 5

SETTINGS: Settings = {
    "path_density": "keyframes",
    "frame_history": (0.0,),
    "frame_unit": "steps",
    "max_call_s": 10.0,
    "max_keyframes": 10,
    "notes": True,
    "hindsight": False,
    "settle": False,
    "describe_cameras": True,
    "observe": False,
    "rotation": "offsets",
    "gimbal_note": False,
}

_CHOICES = {
    "path_density": ("keyframes", "per_tick"),
    "frame_unit": ("steps", "seconds"),
    "rotation": FORMATS,
    "sandbox": ("auto", "bwrap", "none"),
}
_WORDS = {"1": True, "true": True, "yes": True, "on": True}
_WORDS |= {"0": False, "false": False, "no": False, "off": False}


def read_settings(
    overrides: Mapping[str, Any] | None = None, environ: Mapping[str, str] | None = None
) -> Settings:
    """Every setting: its ``overrides`` value, else ``RUA_DC_<NAME>`` in ``environ``, else default.

    ``environ`` is the process environment unless given. An unknown name or a value that does not
    parse raises a ``ValueError`` that names it.
    """
    settings = resolve(SETTINGS, "RUA_DC_", overrides, environ)
    _check(settings)
    return settings


def resolve(
    defaults: Settings,
    prefix: str,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Each setting of ``defaults``: its ``overrides`` value, else ``<prefix><NAME>`` in
    ``environ``, else its default, parsed as the type of its default."""
    overrides = dict(overrides or {})
    environ = os.environ if environ is None else environ
    for name in overrides:
        if name not in defaults:
            raise ValueError(f"unknown setting {name!r}. The settings are {', '.join(defaults)}")
    for variable in environ:
        if variable.startswith(prefix) and variable[len(prefix) :].lower() not in defaults:
            raise ValueError(f"{variable} is not a setting. The settings are {', '.join(defaults)}")
    settings: Settings = {}
    for name, default in defaults.items():
        variable = f"{prefix}{name.upper()}"
        source = f"setting {name!r}"
        value = overrides.get(name, default)
        if name not in overrides and variable in environ:
            source, value = f"{variable}={environ[variable]!r}", environ[variable]
        try:
            settings[name] = _coerce(name, default, value)
        except ValueError as error:
            raise ValueError(f"{source}: {error}") from error
    return settings


def _coerce(name: str, default: object, value: Any) -> object:
    if isinstance(default, bool):
        if isinstance(value, str):
            word = value.strip().lower()
            if word not in _WORDS:
                raise ValueError("expected 0 or 1")
            return _WORDS[word]
        if not isinstance(value, bool):
            raise ValueError("expected a bool")
        return value
    if isinstance(default, tuple):
        parts = value.split(",") if isinstance(value, str) else value
        return tuple(float(part) for part in parts)
    if default is None:
        return None if value is None else str(value).strip() or None
    if isinstance(default, str):
        text = str(value).strip()
        if text not in _CHOICES[name]:
            raise ValueError(f"must be one of {_CHOICES[name]}")
        return text
    return type(default)(value)


def _check(settings: Settings) -> None:
    history = settings["frame_history"]
    if not history or history[-1] != 0 or any(a >= b for a, b in pairwise(history)):
        raise ValueError("setting 'frame_history': must increase and end at 0 (now)")
    if settings["gimbal_note"] and settings["rotation"] == "axes":
        raise ValueError(
            "setting 'gimbal_note': the axes rotation format has no roll, pitch or yaw to lock; "
            "use rotation 'euler' or 'offsets', or turn gimbal_note off"
        )
    if settings["max_call_s"] <= 0 or settings["max_keyframes"] < 1:
        raise ValueError("settings 'max_call_s' and 'max_keyframes' must be positive")
