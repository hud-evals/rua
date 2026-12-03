"""How the kernel is launched: as a plain child process (``none``) or under bubblewrap (``bwrap``).

Under bubblewrap the kernel sees a root that holds only the system directories and the Python
prefix, read-only; the four files of the kernel; a private ``/tmp``; its workspace, writable;
and the directory of the request socket. It shares no network, process list or IPC with the
env, so it cannot reach the robot's ports or the internet, read the env's files, or signal any
process but its own. Memory and file size are capped by rlimits that the kernel sets on itself.

Bubblewrap needs unprivileged user namespaces and a mountable ``/proc``. Docker's default
seccomp profile refuses both, and so does gVisor, which is how HUD runs containers on Modal.
``auto`` therefore launches a probe first and takes ``none`` when it fails.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rua.code.settings import SandboxMode

HERE = Path(__file__).parent
KERNEL_FILES = ("kernel.py", "helpers.py", "robot.py", "wire.py")
KERNEL_DIR = "/rua-kernel"
SYSTEM_DIRS = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32")
SYSTEM_FILES = ("/etc/ld.so.cache", "/etc/localtime")
PROBE_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class Launch:
    """What one kernel is given to see and use."""

    workspace: Path
    socket_dir: Path
    memory_mb: int
    file_mb: int


def resolve(requested: SandboxMode) -> str:
    """The mode that will run. ``auto`` is ``bwrap`` when bubblewrap launches, else ``none``;
    ``bwrap`` raises when it cannot launch."""
    if requested == "none":
        return "none"
    failure = unavailable()
    if failure is None:
        return "bwrap"
    if requested == "bwrap":
        raise RuntimeError(f"sandbox 'bwrap' cannot launch here: {failure}")
    return "none"


@functools.cache
def unavailable() -> str | None:
    """Why bubblewrap cannot launch the kernel's own command here, or ``None`` when it can."""
    if shutil.which("bwrap") is None:
        return "bubblewrap (bwrap) is not installed"
    with tempfile.TemporaryDirectory(prefix="rua-code-probe-") as root:
        workspace, sockets = Path(root, "workspace"), Path(root, "sock")
        workspace.mkdir()
        sockets.mkdir()
        argv = command("bwrap", ["-c", "pass"], Launch(workspace, sockets, 0, 0), module=True)
        try:
            done = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=PROBE_TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return "a probe launch did not finish"
    if done.returncode == 0:
        return None
    return (done.stderr.strip().splitlines() or [f"exit status {done.returncode}"])[-1]


def command(
    mode: str, kernel_args: list[str], launch: Launch, *, module: bool = False
) -> list[str]:
    """The command that starts the kernel with ``kernel_args`` under ``mode``. With ``module``,
    ``kernel_args`` are the interpreter's own arguments, which is how the probe runs."""
    if mode == "none":
        return [sys.executable, "-I", str(HERE / "kernel.py"), *kernel_args]
    if mode != "bwrap":
        raise ValueError(f"unknown sandbox mode {mode!r}")
    program = ["-I", *kernel_args]
    if not module:
        program = [
            "-I",
            f"{KERNEL_DIR}/kernel.py",
            *kernel_args,
            "--memory-mb",
            str(launch.memory_mb),
            "--file-mb",
            str(launch.file_mb),
        ]
    return [
        "bwrap",
        "--die-with-parent",
        "--unshare-all",
        *_system(),
        "--tmpfs",
        "/tmp",  # noqa: S108
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        *(arg for name in KERNEL_FILES for arg in ("--ro-bind", str(HERE / name), _kernel(name))),
        "--bind",
        str(launch.workspace),
        str(launch.workspace),
        "--bind",
        str(launch.socket_dir),
        str(launch.socket_dir),
        "--remount-ro",
        "/",
        "--chdir",
        str(launch.workspace),
        "--",
        sys.executable,
        *program,
    ]


def _kernel(name: str) -> str:
    return f"{KERNEL_DIR}/{name}"


def _system() -> list[str]:
    """The read-only part of the root: system directories and the interpreter's prefixes."""
    args: list[str] = []
    for path in SYSTEM_DIRS:
        if os.path.islink(path):
            args += ["--symlink", os.readlink(path), path]
        elif os.path.isdir(path):
            args += ["--ro-bind", path, path]
    args += [
        arg for path in SYSTEM_FILES if os.path.exists(path) for arg in ("--ro-bind", path, path)
    ]
    bound = [Path(path).resolve() for path in SYSTEM_DIRS if os.path.isdir(path)]
    for prefix in _prefixes():
        if not any(prefix.is_relative_to(root) for root in bound):
            args += ["--ro-bind", str(prefix), str(prefix)]
            bound.append(prefix)
    for link in _links(Path(sys.executable)):
        if not any(link.is_relative_to(root) for root in bound):
            args += ["--symlink", os.readlink(link), str(link)]
    for hidden in _env_code():
        if any(hidden.is_relative_to(root) for root in bound):
            args += ["--tmpfs", str(hidden)]
    return args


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


def _env_code() -> list[Path]:
    """The env's own package, which an installed (not editable) copy puts inside the prefix."""
    import rua  # noqa: PLC0415

    return [Path(rua.__file__).resolve().parent]
