"""The kernel under bubblewrap: what a cell can no longer reach, and that the work still gets done.

The cases that launch bubblewrap are skipped where it cannot launch (no ``bwrap``, no user
namespaces, or no mountable ``/proc``, as in Docker's default profile and under gVisor). Each runs
the same cell with the sandbox off first, so a pass shows the sandbox is what stopped it.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from rua.embodiments.yam import YamEmbodiment
from rua.embodiments.yam_sim import LIFT_TASK
from rua.environment.code import CodeControl, CodeSettings, sandbox

from .code_rig import CodeWorld, cell, code_env, replies

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.yam

needs_bwrap = pytest.mark.skipif(
    sandbox.unavailable() is not None,
    reason=f"bubblewrap cannot launch here: {sandbox.unavailable()}",
)
OFF = CodeSettings(sandbox="none")
ON = CodeSettings(sandbox="bwrap")


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


def exists(path: str) -> bool:
    return Path(path).exists()


async def read(settings: CodeSettings, tmp_path: Path, *code: str) -> list[str]:
    """What each cell printed, on a fresh episode under ``settings``."""
    async with code_env(CodeWorld(), tmp_path, settings=settings) as run:
        agent, _ = await run(*(cell(source) for source in code))
    return [reply.text for reply in replies(agent)]


@pytest.fixture
def listener() -> Iterator[tuple[int, list[int]]]:
    """A TCP server on loopback, standing in for the robot's port, and the connections it got."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    accepted: list[int] = []

    def accept() -> None:
        while True:
            try:
                connection, _ = server.accept()
            except OSError:
                return
            accepted.append(1)
            connection.close()

    threading.Thread(target=accept, daemon=True).start()
    yield server.getsockname()[1], accepted
    server.close()


CONNECT = (
    "import socket\n"
    "try:\n"
    "    socket.create_connection(({host!r}, {port}), timeout=3).close()\n"
    "    print('connected')\n"
    "except OSError as exc:\n"
    "    print('blocked:', exc)"
)


@needs_bwrap
async def test_a_cell_cannot_open_a_tcp_connection_to_the_robots_port_or_the_internet(
    tmp_path: Path, listener: tuple[int, list[int]]
) -> None:
    port, accepted = listener
    local = CONNECT.format(host="127.0.0.1", port=port)
    outside = CONNECT.format(host="93.184.216.34", port=80)
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()

    assert await read(OFF, tmp_path / "off", local) == ["connected"]
    assert len(accepted) == 1
    blocked = await read(ON, tmp_path / "on", local, outside)

    assert [text.startswith("blocked:") for text in blocked] == [True, True]
    assert "refused" in blocked[0]  # the kernel's own loopback, where nothing listens
    assert "unreachable" in blocked[1]
    assert len(accepted) == 1


@needs_bwrap
async def test_a_cell_cannot_read_env_code_a_grader_or_the_controls_processes(
    tmp_path: Path,
) -> None:
    grader = tmp_path / "grader.py"
    grader.write_text("SECRET = 1")
    control = Path(sandbox.__file__)
    repo = control.parents[4] / "pyproject.toml"
    cells = (
        f"import os\n"
        f"print([os.path.exists(p) for p in ({str(grader)!r}, {str(control)!r}, {str(repo)!r})])\n"
        "import importlib.util\n"
        "print(importlib.util.find_spec('rua'))\n"
        f"print({os.getpid()} in [int(n) for n in os.listdir('/proc') if n.isdigit()])\n"
        "print(sorted(os.environ))"
    )
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()

    off = (await read(OFF, tmp_path / "off", cells))[0].splitlines()
    on = (await read(ON, tmp_path / "on", cells))[0].splitlines()

    assert off[0] == "[True, True, True]"
    assert on[0] == "[False, False, False]"
    assert on[1] == "None"
    assert (off[2], on[2]) == ("True", "False")
    assert "HUD_API_KEY" not in on[3]


@needs_bwrap
async def test_a_cell_can_write_and_reread_a_workspace_file_and_nothing_else(
    world: CodeWorld, tmp_path: Path
) -> None:
    write = (
        "from pathlib import Path\n"
        "Path('data.txt').write_text('kept')\n"
        "failed = []\n"
        "for target in ('/usr/x', '/etc/x', '/rua-kernel/x', '/proc/x'):\n"
        "    try:\n"
        "        open(target, 'w').write('x')\n"
        "        failed.append(False)\n"
        "    except OSError:\n"
        "        failed.append(True)\n"
        "print(failed)\n"
        "_ = open('/tmp/scratch', 'w').write('x')"
    )
    async with code_env(world, tmp_path, settings=ON) as run:
        agent, _ = await run(cell(write), cell("print(open('data.txt').read())"))

    first, second = replies(agent)
    assert first.text == "[True, True, True, True]"
    assert second.text == "kept"
    assert (tmp_path / "workspaces" / "episode-001" / "data.txt").read_text() == "kept"
    assert not exists("/tmp/scratch")


@needs_bwrap
async def test_a_cell_that_allocates_past_the_memory_cap_fails_and_the_next_cell_runs(
    world: CodeWorld, tmp_path: Path
) -> None:
    settings = CodeSettings(sandbox="bwrap", sandbox_memory_mb=512)
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            cell("kept = 3\nblock = bytearray(2 * 1024**3)\nprint('allocated')"),
            cell("import numpy as np\nnp.ones(300 * 2**20)"),
            cell("kept"),
            cell("robot.observe().step"),
        )

    first, second, third, fourth = replies(agent)
    assert "MemoryError" in first.text and "allocated" not in first.text
    assert "MemoryError" in second.text
    assert third.text == "Out: 3"
    assert fourth.text == "Out: 0"
    assert world.results[0]["kernels_started"] == 1


@needs_bwrap
async def test_a_cell_cannot_write_a_file_past_the_size_cap_or_lift_it(
    world: CodeWorld, tmp_path: Path
) -> None:
    settings = CodeSettings(sandbox="bwrap", sandbox_file_mb=1)
    lift = (
        "import resource\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY,) * 2)\n"
        "    print('lifted')\n"
        "except (ValueError, OSError) as exc:\n"
        "    print('held:', type(exc).__name__)"
    )
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            cell("open('big.bin', 'wb').write(bytes(3 * 2**20))"),
            cell("open('small.bin', 'wb').write(bytes(2**19))"),
            cell(lift),
        )

    first, second, third = replies(agent)
    assert "File too large" in first.text
    assert second.text == "Out: 524288"
    assert third.text == "held: ValueError"


@needs_bwrap
async def test_robot_move_works_inside_the_sandbox_and_the_result_records_bwrap(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=ON, task=LIFT_TASK) as run:
        agent, trace = await run(
            cell("import os\nos.getpid() < 100"),
            cell(
                "robot.move([{'t': 3.0, 'arm': {'x': 0.35, 'y': 0.0, 'z': 0.15, "
                "'roll': 180, 'pitch': 0, 'yaw': 0}, 'gripper': 0.0}])"
            ),
            cell(
                "robot.move([{'t': 2.0, 'arm': {'z': 0.02}}])\n"
                "robot.move([{'t': 1.0, 'gripper': 1.0}])\n"
                "robot.move([{'t': 2.0, 'arm': {'z': 0.12}}])"
            ),
        )

    first, second, third = replies(agent)
    assert first.text == "Out: True"
    assert (second.body["steps"], third.body["steps"]) == (45, 75)
    assert trace.reward == 1.0
    assert world.results[0]["sandbox"] == "bwrap"
    assert "sandbox_fallback" not in world.results[0]


@needs_bwrap
async def test_a_cell_over_the_timeout_is_interrupted_under_the_sandbox(
    world: CodeWorld, tmp_path: Path
) -> None:
    settings = CodeSettings(sandbox="bwrap", cell_timeout_s=1.0)
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(cell("import time\nheight = 3\ntime.sleep(60)"), cell("height"))

    first, second = replies(agent)
    assert "ran longer than 1 s and was interrupted. The namespace survived." in first.text
    assert second.text == "Out: 3"


async def test_the_result_records_none_when_the_sandbox_is_off(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=OFF) as run:
        agent, _ = await run(cell("import os\nos.getpid() < 100"))

    assert replies(agent)[0].text == "Out: False"
    assert world.results[0]["sandbox"] == "none"
    assert "sandbox_fallback" not in world.results[0]


@pytest.fixture
def no_bwrap(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    sandbox.unavailable.cache_clear()
    monkeypatch.setenv("PATH", "/nonexistent")
    yield
    monkeypatch.undo()
    sandbox.unavailable.cache_clear()


def test_auto_falls_back_to_none_and_says_why_and_bwrap_refuses(no_bwrap: None) -> None:
    assert sandbox.unavailable() == "bubblewrap (bwrap) is not installed"
    assert sandbox.resolve("auto") == "none"
    assert sandbox.resolve("none") == "none"
    with pytest.raises(
        RuntimeError, match=r"cannot launch here: bubblewrap \(bwrap\) is not installed"
    ):
        sandbox.resolve("bwrap")

    control = CodeControl(YamEmbodiment())
    assert control.sandbox_mode == "none"
    assert control.result_extra()["sandbox"] == "none"
    assert control.result_extra()["sandbox_fallback"] == "bubblewrap (bwrap) is not installed"
    assert "sandbox_fallback" not in CodeControl(YamEmbodiment(), settings=OFF).result_extra()


def test_a_probe_that_fails_to_launch_is_reported_with_bubblewraps_own_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sandbox.unavailable.cache_clear()
    failed = subprocess.CompletedProcess(
        [], 1, "", "bwrap: No permissions to create new namespace\n"
    )
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/bwrap")
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_k: failed)
    try:
        assert sandbox.unavailable() == "bwrap: No permissions to create new namespace"
        assert sandbox.resolve("auto") == "none"
    finally:
        sandbox.unavailable.cache_clear()


def test_the_command_shares_nothing_and_binds_the_workspace_and_socket_directory_writable() -> None:
    launch = sandbox.Launch(Path("/work/space"), Path("/priv/sock"), 2048, 100)
    argv = sandbox.command("bwrap", ["--workspace", "/work/space"], launch)

    assert argv[0] == "bwrap" and "--unshare-all" in argv and "--share-net" not in argv
    writable = [argv[i + 2] for i, arg in enumerate(argv) if arg == "--bind"]
    assert writable == ["/work/space", "/priv/sock"]
    assert ["--ro-bind", "/", "/"] not in [argv[i : i + 3] for i in range(len(argv))]
    inner = argv[argv.index("--") + 1 :]
    assert inner[:3] == [sys.executable, "-I", "/rua-kernel/kernel.py"]
    assert inner[-4:] == ["--memory-mb", "2048", "--file-mb", "100"]
    assert sandbox.command("none", ["--x"], launch)[-1] == "--x"
    with pytest.raises(ValueError, match="unknown sandbox mode"):
        sandbox.command("docker", [], launch)


@needs_bwrap
def test_the_env_package_is_hidden_when_the_prefix_that_holds_it_is_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "pkg").mkdir(parents=True)
    (prefix / "pkg" / "secret.py").write_text("SECRET = 1")
    (prefix / "other.py").write_text("OTHER = 1")
    monkeypatch.setattr(sandbox, "_prefixes", lambda: [prefix])
    monkeypatch.setattr(sandbox, "_env_code", lambda: [prefix / "pkg"])

    def listing(path: str) -> str:
        argv = ["bwrap", "--unshare-all", *sandbox._system(), "--", "/usr/bin/ls", path]  # noqa: SLF001
        return subprocess.run(argv, capture_output=True, text=True, check=False).stdout

    assert listing(str(prefix)).split() == ["other.py", "pkg"]
    assert listing(str(prefix / "pkg")) == ""
