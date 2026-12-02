"""Code Control's settings: direct control's plus its own, read from ``RUA_CC_<NAME>``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from rua.direct.settings import SETTINGS, Settings, read_settings, resolve

if TYPE_CHECKING:
    from collections.abc import Mapping

SandboxMode = Literal["auto", "bwrap", "none"]

CODE_SETTINGS: Settings = {
    "sandbox": "auto",
    "sandbox_memory_mb": 4096,
    "sandbox_file_mb": 1024,
    "cell_timeout_s": 300.0,
    "output_chars": 20000,
    "max_images_per_cell": 8,
    "preview": True,
    "step": False,
    "hybrid": False,
    "segment_url": None,
    "track": False,
    "track_url": None,
    "learned_depth": False,
    "depth_url": None,
    "service_timeout_s": 60.0,
    "service_retries": 2,
}


def read_code_settings(
    overrides: Mapping[str, object] | None = None, environ: Mapping[str, str] | None = None
) -> Settings:
    """Every setting of Code Control: its ``overrides`` value, else its variable in ``environ``,
    else its default.

    Direct control's settings read ``RUA_DC_<NAME>`` and the rest ``RUA_CC_<NAME>``. ``environ`` is
    the process environment unless given. An unknown name or a value that does not parse raises a
    ``ValueError`` that names it.
    """
    overrides = dict(overrides or {})
    for name in overrides:
        if name not in SETTINGS and name not in CODE_SETTINGS:
            raise ValueError(
                f"unknown setting {name!r}. The settings are "
                f"{', '.join([*SETTINGS, *CODE_SETTINGS])}"
            )
    settings = {
        **read_settings({n: v for n, v in overrides.items() if n in SETTINGS}, environ),
        **resolve(
            CODE_SETTINGS,
            "RUA_CC_",
            {n: v for n, v in overrides.items() if n in CODE_SETTINGS},
            environ,
        ),
    }
    _check(settings)
    return settings


def served_services(settings: Settings) -> dict[str, str]:
    """The model services Code Control calls, by name: the ones with a URL that are on."""
    found = {
        "segment": settings["segment_url"],
        "track": settings["track_url"] if settings["track"] else None,
        "depth": settings["depth_url"] if settings["learned_depth"] else None,
    }
    return {name: url for name, url in found.items() if url is not None}


def _check(settings: Settings) -> None:
    if settings["observe"]:
        raise ValueError(
            "setting 'observe' must be off: a cell's reply carries no frames of a move, "
            "so unset RUA_DC_OBSERVE for Code Control"
        )
    if settings["cell_timeout_s"] <= 0:
        raise ValueError(
            f"setting 'cell_timeout_s' must be positive, got {settings['cell_timeout_s']}"
        )
    if settings["sandbox_memory_mb"] < 64 or settings["sandbox_file_mb"] < 1:
        raise ValueError(
            "settings 'sandbox_memory_mb' must be at least 64 and 'sandbox_file_mb' at least 1"
        )
    if settings["output_chars"] < 1 or settings["max_images_per_cell"] < 0:
        raise ValueError(
            "settings 'output_chars' must be at least 1 and 'max_images_per_cell' at least 0"
        )
    for name in ("segment_url", "track_url", "depth_url"):
        url = settings[name]
        if url is not None and urlsplit(url).scheme not in ("http", "https"):
            raise ValueError(f"setting {name!r} must be an http or https URL, got {url!r}")
    if settings["track"] and settings["track_url"] is None:
        raise ValueError("setting 'track' needs 'track_url'")
    if settings["learned_depth"] and settings["depth_url"] is None:
        raise ValueError("setting 'learned_depth' needs 'depth_url'")
    if settings["service_timeout_s"] <= 0 or settings["service_retries"] < 0:
        raise ValueError(
            "setting 'service_timeout_s' must be positive and 'service_retries' at least 0"
        )
