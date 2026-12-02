"""Settings for Code Control, read from ``RUA_CC_<FIELD>`` next to direct control's ``RUA_DC_``.

A later feature replaces its comment slot in ``CodeSettings`` with its field and its slot in
``_PARSERS`` with one parser line. The other fields and their checks do not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, get_args
from urllib.parse import urlsplit

from rua.direct.flags import Flags, read_flags

if TYPE_CHECKING:
    from collections.abc import Mapping

SandboxMode = Literal["auto", "bwrap", "none"]

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class CodeSettings:
    """One field per ablation factor or open decision of Code Control.

    ``control`` is direct control's interface flags, used unchanged for the rules Code Control
    reuses: notes, ``done``, ``hindsight`` and the keyframe limits. It reads ``RUA_DC_<NAME>``
    when built.
    """

    control: Flags = field(default_factory=read_flags)
    sandbox: SandboxMode = "auto"
    sandbox_memory_mb: int = 4096
    sandbox_file_mb: int = 1024
    cell_timeout_s: float = 300.0
    output_chars: int = 20000
    max_images_per_cell: int = 8

    # Each feature replaces its own comment with its field. The blank lines keep two features'
    # edits from touching the same hunk.

    preview: bool = True

    step: bool = False

    hybrid: bool = False

    # services: segment_url, track, track_url, learned_depth, depth_url, service_timeout_s,
    # service_retries
    segment_url: str | None = None
    track: bool = False
    track_url: str | None = None
    learned_depth: bool = False
    depth_url: str | None = None
    service_timeout_s: float = 60.0
    service_retries: int = 2

    def __post_init__(self) -> None:
        object.__setattr__(self, "control", read_flags(self.control))
        if self.control["observe"]:
            raise ValueError(
                "control.observe must be off: a cell's reply carries no frames of a move, "
                "so unset RUA_DC_OBSERVE for Code Control"
            )
        if self.sandbox not in get_args(SandboxMode):
            raise ValueError(f"sandbox must be one of {get_args(SandboxMode)}")
        if self.cell_timeout_s <= 0:
            raise ValueError("cell_timeout_s must be positive")
        if self.sandbox_memory_mb < 64 or self.sandbox_file_mb < 1:
            raise ValueError("sandbox_memory_mb must be at least 64 and sandbox_file_mb at least 1")
        if self.output_chars < 1 or self.max_images_per_cell < 0:
            raise ValueError("output_chars must be at least 1 and max_images_per_cell at least 0")
        for name in ("segment_url", "track_url", "depth_url"):
            url = getattr(self, name)
            if url is not None and urlsplit(url).scheme not in ("http", "https"):
                raise ValueError(f"{name} must be an http or https URL")
        if self.track and self.track_url is None:
            raise ValueError("track needs track_url")
        if self.learned_depth and self.depth_url is None:
            raise ValueError("learned_depth needs depth_url")
        if self.service_timeout_s <= 0 or self.service_retries < 0:
            raise ValueError("service_timeout_s must be positive and service_retries at least 0")

    @property
    def services(self) -> dict[str, str]:
        """The model services this control calls, by name: the ones with a URL that are on."""
        found = {
            "segment": self.segment_url,
            "track": self.track_url if self.track else None,
            "depth": self.depth_url if self.learned_depth else None,
        }
        return {name: url for name, url in found.items() if url is not None}

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> CodeSettings:
        """Read ``RUA_CC_<FIELD>`` variables, and direct control's ``RUA_DC_`` ones into
        ``control``. An unset variable keeps its default."""
        values: dict[str, object] = {"control": read_flags(environ=environ)}
        for name, parse in _PARSERS.items():
            variable = f"RUA_CC_{name.upper()}"
            raw = environ.get(variable)
            if raw is None:
                continue
            try:
                values[name] = parse(raw)
                if name not in _NEEDS_URL:
                    cls(**{name: values[name]})  # type: ignore[arg-type]
            except ValueError as error:
                raise ValueError(f"{variable}={raw!r}: {error}") from error
        return cls(**values)  # type: ignore[arg-type]


# A flag that needs another variable is checked with the others, once all are read.
_NEEDS_URL = frozenset({"track", "learned_depth"})


def _url(raw: str) -> str | None:
    return raw.strip() or None


def _flag(raw: str) -> bool:
    word = raw.strip().lower()
    if word in _TRUE:
        return True
    if word in _FALSE:
        return False
    raise ValueError("expected 0 or 1")


_PARSERS = {
    "sandbox": str.strip,
    "sandbox_memory_mb": int,
    "sandbox_file_mb": int,
    "cell_timeout_s": float,
    "output_chars": int,
    "max_images_per_cell": int,
    "preview": _flag,
    "step": _flag,
    "hybrid": _flag,
    # services: "segment_url" .. "service_retries"
    "segment_url": _url,
    "track": _flag,
    "track_url": _url,
    "learned_depth": _flag,
    "depth_url": _url,
    "service_timeout_s": float,
    "service_retries": int,
}
