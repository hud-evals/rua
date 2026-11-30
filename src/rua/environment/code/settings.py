"""Settings for Code Control, read from ``RUA_CC_<FIELD>`` next to direct control's ``RUA_DC_``.

A later feature replaces its comment slot in ``CodeSettings`` with its field and its slot in
``_PARSERS`` with one parser line. The other fields and their checks do not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, get_args

from rua.environment.control.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Mapping

SandboxMode = Literal["auto", "bwrap", "none"]

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class CodeSettings:
    """One field per ablation factor or open decision of Code Control.

    ``control`` is direct control's own ``Settings``, used unchanged for the rules Code Control
    reuses: notes, ``done``, ``hindsight`` and the keyframe limits.
    """

    control: Settings = field(default_factory=Settings)
    sandbox: SandboxMode = "auto"
    sandbox_memory_mb: int = 4096
    sandbox_file_mb: int = 1024
    cell_timeout_s: float = 300.0
    output_chars: int = 20000
    max_images_per_cell: int = 8

    # Each feature replaces its own comment with its field. The blank lines keep two features'
    # edits from touching the same hunk.

    # preview: bool = True

    step: bool = False

    # hybrid: bool = False

    # services: learned_depth: bool = False, track: bool = False

    def __post_init__(self) -> None:
        if self.sandbox not in get_args(SandboxMode):
            raise ValueError(f"sandbox must be one of {get_args(SandboxMode)}")
        if self.cell_timeout_s <= 0:
            raise ValueError("cell_timeout_s must be positive")
        if self.sandbox_memory_mb < 64 or self.sandbox_file_mb < 1:
            raise ValueError("sandbox_memory_mb must be at least 64 and sandbox_file_mb at least 1")
        if self.output_chars < 1 or self.max_images_per_cell < 0:
            raise ValueError("output_chars must be at least 1 and max_images_per_cell at least 0")

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> CodeSettings:
        """Read ``RUA_CC_<FIELD>`` variables, and direct control's ``RUA_DC_`` ones into
        ``control``. An unset variable keeps its default."""
        values: dict[str, object] = {"control": Settings.from_env(environ)}
        for name, parse in _PARSERS.items():
            variable = f"RUA_CC_{name.upper()}"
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


_PARSERS = {
    "sandbox": str.strip,
    "sandbox_memory_mb": int,
    "sandbox_file_mb": int,
    "cell_timeout_s": float,
    "output_chars": int,
    "max_images_per_cell": int,
    # preview: "preview": _flag,
    "step": _flag,
    # hybrid: "hybrid": _flag,
    # services: "learned_depth": _flag, "track": _flag,
}
