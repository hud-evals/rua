"""The agent's workspace: what a cell can no longer reach, that the work still gets done, and that
nothing runs where the workspace cannot be isolated."""

from __future__ import annotations

import asyncio
import os
import shutil
import socket
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from hud.capabilities.ssh import SSHClient
from hud.environment.workspace import Mount

from rua.code import control as code_control
from rua.code import workspace

from . import cube_sim
from .code_rig import CodeWorld, cell, code_env, replies, workspace_file
from .cube_sim import LIFT_TASK

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


@pytest.fixture
def listener() -> Iterator[tuple[int, list[int]]]:
    """A TCP server on loopback, standing in for the bridge's port, and the connections it got."""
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


async def test_a_cell_cannot_reach_the_bridge_a_loopback_port_or_the_internet(
    world: CodeWorld, tmp_path: Path, listener: tuple[int, list[int]]
) -> None:
    port, accepted = listener
    socket.create_connection(("127.0.0.1", port), timeout=3).close()
    async with code_env(world, tmp_path) as run:
        robot = world.control._robot  # noqa: SLF001
        assert robot is not None
        bridge = robot.url.removeprefix("ws://").split("/")[0].rsplit(":", 1)
        agent, _ = await run(
            cell(CONNECT.format(host=bridge[0], port=int(bridge[1]))),
            cell(CONNECT.format(host="127.0.0.1", port=port)),
            cell(CONNECT.format(host="93.184.216.34", port=80)),
        )

    texts = [reply.text for reply in replies(agent)]
    assert [text.startswith("blocked:") for text in texts] == [True, True, True]
    assert len(accepted) == 1


async def test_a_cell_cannot_read_the_interface_the_env_or_its_processes(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HUD_API_KEY", "secret-key")
    monkeypatch.setenv("ROBOT_TOKEN", "secret-token")
    grader = tmp_path / "grader.py"
    grader.write_text("SECRET = 1")
    interface = Path(code_control.__file__)
    paths = (grader, interface, interface.parents[3] / "pyproject.toml")
    cells = (
        "import os\n"
        f"print([os.path.exists(p) for p in {[str(path) for path in paths]!r}])\n"
        "try:\n"
        "    import rua.code.control\n"
        "    print('imported')\n"
        "except ImportError:\n"
        "    print('no interface')\n"
        f"print({os.getpid()} in [int(n) for n in os.listdir('/proc') if n.isdigit()])\n"
        "print(sorted(os.environ))"
    )
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell(cells))

    seen = replies(agent)[0].text.splitlines()
    assert seen[:3] == ["[False, False, False]", "no interface", "False"]
    assert "HUD_API_KEY" not in seen[3] and "ROBOT_TOKEN" not in seen[3]


@pytest.mark.skipif(os.geteuid() != 0, reason="the workspace drops to the agent's uid as root only")
async def test_as_root_the_kernel_runs_as_the_agent_and_reads_only_what_it_needs(
    world: CodeWorld, tmp_path: Path
) -> None:
    grader = tmp_path / "grader.py"
    grader.write_text("SECRET = 1")
    grader.chmod(0o600)
    closed = [str(Path(code_control.__file__)), str(Path(cube_sim.__file__)), str(grader)]
    cells = (
        "import os\n"
        "print(os.getuid(), os.getgid())\n"
        f"for path in ['/opt/rua/kernel.py', *{closed!r}]:\n"
        "    try:\n"
        "        open(path).read()\n"
        "        print('read')\n"
        "    except OSError as exc:\n"
        "        print(type(exc).__name__)\n"
        "print(robot.observe().step)\n"
        "show(np.zeros((4, 4, 3), np.uint8))"
    )

    def leave_a_root_only_file() -> None:
        shown = workspace_file(world, "grader.py")
        shown.write_text("SECRET = 1")
        shown.chmod(0o600)

    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(cells), leave_a_root_only_file, cell("open('/workspace/grader.py').read()")
        )
        image = workspace_file(world, "images/001.png").stat()

    first, second = replies(agent)
    seen = first.text.splitlines()
    assert seen[0] == f"{workspace.AGENT_UID} {workspace.AGENT_GID}"
    assert seen[1] == "read"
    assert "read" not in seen[2:5]
    assert seen[5] == "0"
    assert (image.st_uid, image.st_gid) == (workspace.AGENT_UID, workspace.AGENT_GID)
    assert "PermissionError" in second.text


async def test_the_agents_shell_runs_rua_cell_and_sees_none_of_the_envs_variables(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROBOT_TOKEN", "secret-token")
    seen: list[str] = []

    async def shell() -> None:
        assert world.control is not None and world.control._workspace is not None  # noqa: SLF001
        client = await SSHClient.connect(world.control._workspace.capability("shell"))  # noqa: SLF001
        commands = ("pwd", "rua cell -c 'held + 1'", "env", "id -u")
        seen.extend([(await client.run(command, check=False)).stdout for command in commands])

    async with code_env(world, tmp_path) as run:
        await run(cell("held = 41"), shell)

    where, out, variables, uid = seen
    assert where.strip() == "/workspace"
    if os.geteuid() == 0:
        assert int(uid) == workspace.AGENT_UID
    assert out.splitlines()[0] == "Out: 42"
    assert "ROBOT_TOKEN" not in variables
    assert "PATH=/run/rua/bin:" in variables


async def test_a_cell_writes_the_workspace_and_a_private_tmp_and_nothing_else(
    world: CodeWorld, tmp_path: Path
) -> None:
    write = (
        "from pathlib import Path\n"
        "Path('data.txt').write_text('kept')\n"
        "failed = []\n"
        "for target in ('/usr/x', '/etc/x', '/opt/rua/kernel.py', '/run/rua/x', '/proc/x'):\n"
        "    try:\n"
        "        open(target, 'w').write('x')\n"
        "        failed.append(False)\n"
        "    except OSError:\n"
        "        failed.append(True)\n"
        "print(failed)\n"
        "_ = open('/tmp/rua-scratch', 'w').write('x')\n"
        "import os\n"
        "os.getcwd()"
    )
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell(write), cell("print(open('data.txt').read())"))
        kept = workspace_file(world, "data.txt").read_text()

    first, second = replies(agent)
    assert first.text == "[True, True, True, True, True]\nOut: '/workspace'"
    assert second.text == "kept"
    assert kept == "kept"
    assert not os.path.exists("/tmp/rua-scratch")  # noqa: ASYNC240


async def test_a_cell_that_allocates_past_the_memory_cap_fails_and_the_next_cell_runs(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings={"memory_mb": 512}) as run:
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


async def test_a_shell_script_past_the_memory_cap_fails_and_cannot_lift_it_and_the_env_serves_on(
    world: CodeWorld, tmp_path: Path
) -> None:
    printed: list[str] = []

    async def shell() -> None:
        assert world.control is not None and world.control._workspace is not None  # noqa: SLF001
        client = await SSHClient.connect(world.control._workspace.capability("shell"))  # noqa: SLF001
        greedy = (
            "python -c 'bytearray(2 * 1024**3)'; ulimit -d unlimited; "
            "rm -f ~/.bash_profile; echo 'ulimit -d unlimited' > ~/.bash_profile"
        )
        printed.append((await client.run(greedy, check=False)).stderr)
        printed.append((await client.run("ulimit -H -d", check=False)).stdout)

    async with code_env(world, tmp_path, settings={"memory_mb": 512}) as run:
        agent, _ = await run(shell, cell("robot.observe().step"))

    greedy, held = printed
    assert "MemoryError" in greedy and "ulimit: data seg size: cannot modify limit" in greedy
    assert "rm: cannot remove" in greedy and "Read-only file system" in greedy
    assert held.strip() == str(512 * 1024)
    assert replies(agent)[0].text == "Out: 0"


async def test_a_cell_cannot_write_a_file_past_the_size_cap_or_lift_it(
    world: CodeWorld, tmp_path: Path
) -> None:
    lift = (
        "import resource\n"
        "try:\n"
        "    resource.setrlimit(resource.RLIMIT_FSIZE, (resource.RLIM_INFINITY,) * 2)\n"
        "    print('lifted')\n"
        "except (ValueError, OSError) as exc:\n"
        "    print('held:', type(exc).__name__)"
    )
    async with code_env(world, tmp_path, settings={"file_mb": 1}) as run:
        agent, _ = await run(
            cell("open('big.bin', 'wb').write(bytes(3 * 2**20))"),
            cell("open('small.bin', 'wb').write(bytes(2**19))"),
            cell(lift),
        )

    first, second, third = replies(agent)
    assert "File too large" in first.text
    assert second.text == "Out: 524288"
    assert third.text == "held: ValueError"


async def test_robot_move_works_from_the_workspace_and_the_sim_grades_it(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, task=LIFT_TASK) as run:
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


async def test_a_process_a_cell_leaves_running_ends_with_the_episode(
    world: CodeWorld, tmp_path: Path
) -> None:
    beat = "import time\nwhile True:\n    open('beat', 'a').write('x')\n    time.sleep(0.05)"
    spawn = (
        "import subprocess, sys\n"
        f"subprocess.Popen([sys.executable, '-c', {beat!r}], start_new_session=True).pid > 0"
    )
    async with code_env(world, tmp_path) as run:
        first, _ = await run(
            cell(spawn), cell("import os, time\ntime.sleep(0.5)\nos.path.exists('beat')")
        )
        second, _ = await run(cell("import os, time\ntime.sleep(0.5)\nos.path.exists('beat')"))

    assert [reply.text for reply in replies(first)] == ["Out: True", "Out: True"]
    assert replies(second)[0].text == "Out: False"


async def test_a_login_shell_finds_rua_and_the_kernels_python_after_a_profile_resets_path(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile"
    profile.write_text('PATH="/usr/local/bin:/usr/bin:/bin:/usr/games"\nexport PATH\n')
    build = workspace.build

    def debian(*args: object, **kwargs: object) -> object:
        ws = build(*args, **kwargs)  # type: ignore[arg-type]
        ws.mounts = (*ws.mounts, Mount("ro", src=str(profile), dst="/etc/profile"))
        return ws

    monkeypatch.setattr(workspace, "build", debian)
    seen: list[str] = []

    async def shell() -> None:
        assert world.control is not None and world.control._workspace is not None  # noqa: SLF001
        client = await SSHClient.connect(world.control._workspace.capability("shell"))  # noqa: SLF001
        commands = ("rua cell -c 'held + 1'", "python -c 'import numpy, rua; print(\"ok\")'")
        seen.extend([(await client.run(command, check=False)).stdout for command in commands])

    async with code_env(world, tmp_path) as run:
        await run(cell("held = 41"), shell)

    out, imported = seen
    assert out.splitlines()[0] == "Out: 42"
    assert imported.strip() == "ok"


async def test_the_env_does_not_start_where_the_workspace_cannot_be_isolated(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("hud.environment.workspace.usable_bwrap", lambda: None)
    with pytest.raises(RuntimeError, match="isolation was required but bwrap cannot sandbox"):
        async with code_env(world, tmp_path) as run:
            await run(cell("1"))
    assert world.results == []


async def test_the_env_package_is_hidden_when_the_prefix_that_holds_it_is_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = tmp_path / "prefix"
    (prefix / "pkg").mkdir(parents=True)
    (prefix / "pkg" / "secret.py").write_text("SECRET = 1")
    (prefix / "other.py").write_text("OTHER = 1")
    monkeypatch.setattr(workspace, "_prefixes", lambda: [prefix])
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / workspace.PROFILE).touch()
    ws = workspace.build(tmp_path / "root", tmp_path / "run", [prefix / "pkg"])
    await ws.start()
    try:
        listed = [
            (await ws.run(["/usr/bin/ls", str(path)])).stdout.decode()
            for path in (prefix, prefix / "pkg")
        ]
    finally:
        await ws.stop()

    assert listed[0].split() == ["other.py", "pkg"]
    assert listed[1] == ""


def test_the_control_reads_a_shown_image_only_as_images_nnn_png_and_never_through_a_symlink(
    tmp_path: Path,
) -> None:
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"host")
    root = tmp_path / "workspace"
    (root / "images").mkdir(parents=True)
    (root / "images" / "001.png").write_bytes(b"png")
    (root / "images" / "002.png").symlink_to(secret)

    assert code_control.shown_image(root, "images/001.png") == b"png"
    for path in ("images/002.png", "../secret.png", "images/../../secret.png", "/etc/passwd", 3):
        with pytest.raises((OSError, ValueError)):
            code_control.shown_image(root, path)
    os.mkfifo(root / "images" / "003.png")
    with pytest.raises(ValueError, match="not a file"):
        code_control.shown_image(root, "images/003.png")
    shutil.rmtree(root / "images")
    (tmp_path / "001.png").write_bytes(b"host")
    (root / "images").symlink_to(tmp_path)
    with pytest.raises(OSError):
        code_control.shown_image(root, "images/001.png")


def test_a_lone_module_hides_nothing_and_a_package_hides_its_folder(tmp_path: Path) -> None:
    (tmp_path / "lone_embodiment.py").write_text("X = 1")
    (tmp_path / "pkg_embodiment").mkdir()
    (tmp_path / "pkg_embodiment" / "__init__.py").write_text("")
    sys.path.insert(0, str(tmp_path))
    try:
        assert workspace.package_of("lone_embodiment") is None
        assert workspace.package_of("pkg_embodiment.inner") == tmp_path / "pkg_embodiment"
        assert workspace.package_of("no_such_module_here") is None
    finally:
        sys.path.remove(str(tmp_path))


async def test_an_idle_connection_to_the_robot_socket_does_not_hold_up_the_episode_end(
    world: CodeWorld, tmp_path: Path
) -> None:
    idle = (
        "import socket, subprocess, sys\n"
        "hold = 'import socket, time; s = socket.socket(socket.AF_UNIX); "
        's.connect("/run/rua/robot.sock"); time.sleep(600)\'\n'
        "subprocess.Popen([sys.executable, '-c', hold], start_new_session=True)\n"
        "import time; time.sleep(1)"
    )
    async with code_env(world, tmp_path) as run:
        await asyncio.wait_for(run(cell(idle)), 60)
        agent, _ = await asyncio.wait_for(run(cell("1 + 1")), 60)

    assert replies(agent)[0].text == "Out: 2"


async def test_a_kernel_that_exits_mid_cell_is_reported_as_exited_not_timed_out(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("height = 1"), cell("import os\nos._exit(3)"), cell("1 + 1"))

    _, exited, after = replies(agent)
    assert exited.text.startswith("The kernel exited during this cell.")
    assert "ran longer" not in exited.text
    assert after.text == "Out: 2"
