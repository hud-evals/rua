"""How the kernel is launched. Core runs it as a plain child process, which is mode ``none``.

The Sandbox feature adds ``bwrap`` here: a mode in ``resolve`` and its command in ``command``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rua.environment.code.settings import SandboxMode


def resolve(requested: SandboxMode) -> str:
    """The mode that will run: ``auto`` takes the best one that can launch."""
    if requested == "bwrap":
        raise RuntimeError(
            "sandbox 'bwrap' is not built into Code Control yet; use 'auto' or 'none'"
        )
    return "none"


def command(mode: str, argv: list[str]) -> list[str]:
    """``argv`` as the command that starts the kernel under ``mode``."""
    if mode == "none":
        return argv
    raise ValueError(f"unknown sandbox mode {mode!r}")
