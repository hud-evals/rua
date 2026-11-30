"""Skills for rua's agents: how to operate an interface, as text a prompt can carry."""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).parent


def skill_text(name: str) -> str:
    """The body of skill ``name`` (``<name>/SKILL.md`` here) without its front matter."""
    path = HERE / name / "SKILL.md"
    text = path.read_text()
    if text.startswith("---\n"):
        text = text.split("\n---\n", 1)[1]
    return text.strip()
