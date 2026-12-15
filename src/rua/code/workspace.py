"""The agent's workspace: a HUD ``Workspace`` that the episode's kernel and the agent's shell run
in.

Inside, under bubblewrap, a process sees ``/workspace``, writable; the system directories and the
Python prefix, read-only, with the env's own packages hidden; the four kernel files at
``/opt/rua``, with the robot's client also as ``rua.py``, so a script can ``import rua``; and the
robot's socket, the kernel's settings and the ``rua`` command at ``/run/rua``. Every process
starts with the workspace's own variables and none of the env's, so a token of the env never
reaches it. It has a network and a process list of its own, so it cannot reach the bridge or the
internet, or signal any process of the env. Where bubblewrap cannot run, the workspace does not
start, and so neither does the env.

When the env runs as root, every process in the workspace runs as uid and gid 1000, as in HUD's
code tasks, so a file of the env that only root may read stays closed to the agent even where a
mount shows it. Off root, processes keep the env's own uid.

Bubblewrap needs unprivileged user namespaces and a mountable ``/proc``. Docker's default seccomp
profile refuses both.
"""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from hud.environment.workspace import DEFAULT_SYSTEM_MOUNTS, Mount, Workspace

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

HERE = Path(__file__).parent
KERNEL_FILES = ("kernel.py", "helpers.py", "robot.py", "wire.py")
KERNEL_DIR = "/opt/rua"
RUN_DIR = "/run/rua"
GUEST = "/workspace"
PROFILE = "profile"  # in the run directory, mounted read-only as the workspace's ~/.bash_profile
AGENT_UID = AGENT_GID = 1000


def build(root: Path, run: Path, hidden: Iterable[Path] = ()) -> Workspace:
    """A workspace on ``root`` with the kernel files and ``run`` mounted, and each directory of
    ``hidden`` that the Python prefix would show replaced by an empty one."""
    mounts = [
        Mount("ro", src=str(HERE / name), dst=f"{KERNEL_DIR}/{name}") for name in KERNEL_FILES
    ]
    mounts.append(Mount("ro", src=str(HERE / "robot.py"), dst=f"{KERNEL_DIR}/rua.py"))
    mounts.append(Mount("ro", src=str(run), dst=RUN_DIR))
    mounts += _python([_package("rua"), *hidden])
    profile = Mount("ro", src=str(run / PROFILE), dst=f"{GUEST}/.bash_profile")
    return _OwnEnvironment(
        root,
        mounts=[*_parents(mounts), *mounts, profile],
        network=False,
        require_isolation=True,
        env=environment(),
        shell_uid=AGENT_UID,
        shell_gid=AGENT_GID,
    )


def hand_over(*paths: Path) -> None:
    """Give each of ``paths`` to the agent's uid, which the workspace runs as when the env is
    root. Off root this does nothing."""
    if os.geteuid() == 0:
        for path in paths:
            os.lchown(path, AGENT_UID, AGENT_GID)


class _OwnEnvironment(Workspace):
    """A workspace whose commands and shell sessions start from its own variables alone. HUD's
    start from the env's, less its ``HUD_`` ones."""

    def _command_env(self, env: Mapping[str, str] | None = None, **_: Any) -> dict[str, str]:
        return {**self.env, **(env or {})}


def environment() -> dict[str, str]:
    """What every process in the workspace starts with, with the workspace as home."""
    return {
        "PATH": f"{RUN_DIR}/bin:{Path(sys.executable).parent}:/usr/local/bin:/usr/bin:/bin",
        "HOME": GUEST,
        "MPLCONFIGDIR": f"{GUEST}/.matplotlib",
        "LANG": "C.UTF-8",
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": KERNEL_DIR,
    }


def login_profile(memory_mb: int, file_mb: int) -> str:
    """The workspace's ``~/.bash_profile``, which the agent cannot change. HUD runs every command
    and shell session as ``bash -l``, so every process in the workspace starts here: ``PATH``,
    which Debian's ``/etc/profile`` resets, and hard caps on memory and file size that no child
    can lift. Memory is the data segment, so an allocation past it raises ``MemoryError`` in
    Python."""
    return (
        f"export PATH={shlex.quote(environment()['PATH'])}\n"
        f"ulimit -d {memory_mb << 10} -f {file_mb << 10} -c 0\n"
    )


def package_of(module: str) -> Path | None:
    """The directory of ``module``'s top-level package, or ``None`` for a lone module."""
    name = module.partition(".")[0]
    try:
        found = sys.modules.get(name) or __import__(name)
    except ImportError:
        return None
    if not hasattr(found, "__path__") or getattr(found, "__file__", None) is None:
        return None
    return _package(name)


def _package(name: str) -> Path:
    found = sys.modules.get(name) or __import__(name)
    return Path(found.__file__).resolve().parent  # type: ignore[arg-type]


def _python(hidden: Iterable[Path]) -> list[Mount]:
    """The interpreter's prefixes the system mounts miss, read-only, and ``hidden`` emptied."""
    bound = [
        Path(mount.src).resolve() for mount in DEFAULT_SYSTEM_MOUNTS if mount.kind in ("ro", "rw")
    ]
    mounts = []
    for prefix in _prefixes():
        if not any(prefix.is_relative_to(root) for root in bound):
            mounts.append(Mount("ro", src=str(prefix), dst=str(prefix)))
            bound.append(prefix)
    mounts += [
        Mount("symlink", src=os.readlink(link), dst=str(link))
        for link in _links(Path(sys.executable))
        if not any(link.is_relative_to(root) for root in bound)
    ]
    mounts += [
        Mount("tmpfs", dst=str(path))
        for path in hidden
        if path.is_dir() and any(path.is_relative_to(root) for root in bound)
    ]
    return mounts


def _parents(mounts: Iterable[Mount]) -> list[Mount]:
    """An empty, world-readable tmpfs on each directory above ``mounts`` that nothing else
    mounts. Bubblewrap makes the directories it creates for a mount root-only, so the agent's uid
    could not reach the mount through them."""
    mounts = list(mounts)
    every = [*DEFAULT_SYSTEM_MOUNTS, *mounts]
    points = {PurePosixPath("/"), *(PurePosixPath(m.dst) for m in every)}
    trees = [PurePosixPath(m.dst) for m in every if m.kind in ("ro", "rw")]
    parents: set[PurePosixPath] = set()
    for mount in mounts:
        for parent in PurePosixPath(mount.dst).parents:
            if parent not in points and not any(parent.is_relative_to(t) for t in trees):
                parents.add(parent)
    return [Mount("tmpfs", dst=str(path)) for path in sorted(parents, key=lambda p: len(p.parts))]


def _prefixes() -> list[Path]:
    """The interpreter's prefixes, outermost first so that a nested one is not bound twice."""
    found = {Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}
    found.add(Path(sys.executable).resolve().parent.parent)
    ordered = sorted(found, key=lambda path: len(path.parts))
    return [p for i, p in enumerate(ordered) if not any(p.is_relative_to(q) for q in ordered[:i])]


def _links(path: Path) -> list[Path]:
    """Every symlink on the way from ``path`` to its real file, outermost first."""
    for link in (*reversed(path.parents), path):
        if link.is_symlink():
            target = Path(os.path.normpath(link.parent / os.readlink(link)))
            return [link, *_links(target / path.relative_to(link))]
    return []
