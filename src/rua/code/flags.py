"""Interface flags for Code Control: direct control's plus its own, read from ``RUA_CC_<NAME>``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from rua.direct.flags import FLAGS, Flags, read_flags, resolve

if TYPE_CHECKING:
    from collections.abc import Mapping

SandboxMode = Literal["auto", "bwrap", "none"]

CODE_FLAGS: Flags = {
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


def read_code_flags(
    overrides: Mapping[str, object] | None = None, environ: Mapping[str, str] | None = None
) -> Flags:
    """Every flag of Code Control: its ``overrides`` value, else its variable in ``environ``, else
    its default.

    Direct control's flags read ``RUA_DC_<NAME>`` and the rest ``RUA_CC_<NAME>``. ``environ`` is
    the process environment unless given. An unknown name or a value that does not parse raises a
    ``ValueError`` that names it.
    """
    overrides = dict(overrides or {})
    for name in overrides:
        if name not in FLAGS and name not in CODE_FLAGS:
            raise ValueError(
                f"unknown flag {name!r}. The flags are {', '.join([*FLAGS, *CODE_FLAGS])}"
            )
    flags = {
        **read_flags({n: v for n, v in overrides.items() if n in FLAGS}, environ),
        **resolve(
            CODE_FLAGS, "RUA_CC_", {n: v for n, v in overrides.items() if n in CODE_FLAGS}, environ
        ),
    }
    _check(flags)
    return flags


def served_services(flags: Flags) -> dict[str, str]:
    """The model services Code Control calls, by name: the ones with a URL that are on."""
    found = {
        "segment": flags["segment_url"],
        "track": flags["track_url"] if flags["track"] else None,
        "depth": flags["depth_url"] if flags["learned_depth"] else None,
    }
    return {name: url for name, url in found.items() if url is not None}


def _check(flags: Flags) -> None:
    if flags["observe"]:
        raise ValueError(
            "flag 'observe' must be off: a cell's reply carries no frames of a move, "
            "so unset RUA_DC_OBSERVE for Code Control"
        )
    if flags["cell_timeout_s"] <= 0:
        raise ValueError(f"flag 'cell_timeout_s' must be positive, got {flags['cell_timeout_s']}")
    if flags["sandbox_memory_mb"] < 64 or flags["sandbox_file_mb"] < 1:
        raise ValueError(
            "flags 'sandbox_memory_mb' must be at least 64 and 'sandbox_file_mb' at least 1"
        )
    if flags["output_chars"] < 1 or flags["max_images_per_cell"] < 0:
        raise ValueError(
            "flags 'output_chars' must be at least 1 and 'max_images_per_cell' at least 0"
        )
    for name in ("segment_url", "track_url", "depth_url"):
        url = flags[name]
        if url is not None and urlsplit(url).scheme not in ("http", "https"):
            raise ValueError(f"flag {name!r} must be an http or https URL, got {url!r}")
    if flags["track"] and flags["track_url"] is None:
        raise ValueError("flag 'track' needs 'track_url'")
    if flags["learned_depth"] and flags["depth_url"] is None:
        raise ValueError("flag 'learned_depth' needs 'depth_url'")
    if flags["service_timeout_s"] <= 0 or flags["service_retries"] < 0:
        raise ValueError(
            "flag 'service_timeout_s' must be positive and 'service_retries' at least 0"
        )
