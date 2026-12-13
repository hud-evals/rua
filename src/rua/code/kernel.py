"""The kernel: one Python process per episode, inside the workspace, that runs the agent's cells,
and ``rua cell``, the command that sends it one.

``rua cell`` runs ``python -I kernel.py cell``. It reads a cell from a file, from ``-c`` or from
stdin, starts the kernel if none is listening, sends the cell, and prints the reply: what the
cell printed, its error, the value of its last expression, a JSON body with the robot's state
afterwards, and the images it showed. Every shell call reaches the same kernel, so names,
imports and threads carry from one cell to the next. Interrupting ``rua cell`` interrupts its
cell. A cell that runs past its timeout is interrupted, and a kernel that does not stop is killed.

``python -I kernel.py serve`` is the kernel. It listens on ``.rua/kernel.sock`` in the workspace,
its working directory. Each connection is one cell: the code arrives as one frame and the reply
goes back as one frame. Cells run one at a time, in the order they arrive, in the kernel's main
thread, with stdout and stderr, including a subprocess's, going to ``outputs/NNN.txt``. A frame
``{"interrupt": true}``, or the connection closing, while its cell runs raises
``KeyboardInterrupt`` in the cell.

Both read the robot's socket and the settings they need from ``/run/rua/kernel.json``. They load
``wire``, ``robot`` and ``helpers`` as top-level modules, and ``rua`` is ``robot``, as it is for
a script in the workspace.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import fcntl
import io
import json
import linecache
import os
import queue
import select
import signal
import socket
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SETTINGS = Path("/run/rua/kernel.json")
KERNEL_SOCKET = Path(".rua/kernel.sock")
KERNEL_LOG = Path(".rua/kernel.log")
KERNEL_PID = Path(".rua/kernel.pid")
COUNT = Path(".rua/count")
START_S = 60.0
INTERRUPT_GRACE_S = 5.0
HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="rua")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve", help="be the kernel")
    run = commands.add_parser("cell", help="run one cell in the episode's kernel")
    run.add_argument("file", nargs="?", help="a file with the cell, else -c or stdin")
    run.add_argument("-c", dest="code", help="the cell's source")
    run.add_argument("--timeout", type=float, help="seconds before the cell is interrupted")
    run.add_argument("--json", action="store_true", help="print the reply as one JSON object")
    args = parser.parse_args()
    config = json.loads(SETTINGS.read_text())
    sys.path.insert(0, str(HERE))
    if args.command == "serve":
        serve(config)
        return
    if args.code is not None:
        code = args.code
    elif args.file is not None:
        code = Path(args.file).read_text()
    else:
        code = sys.stdin.read()
    sys.exit(cell(code, config, args.timeout or config["cell_timeout_s"], as_json=args.json))


def cell(code: str, config: dict[str, Any], timeout: float, *, as_json: bool) -> int:
    """Run ``code`` in the kernel, print its reply, and return 1 when it raised, else 0."""
    import robot  # noqa: PLC0415
    import wire  # noqa: PLC0415

    workspace = Path(config["workspace"])
    handle = robot.connect()
    before = handle._call("cell", phase="begin")  # noqa: SLF001
    notices: list[str] = []
    reply: dict[str, Any] | None = None
    try:
        with _connect(workspace) as kernel:
            wire.send(kernel, {"code": code})
            reply = _await_reply(kernel, timeout, wire)
            if reply is None:
                notices.append(_gone(timeout, killed=True))
                _kill(workspace)
            elif reply.get("timed_out"):
                notices.append(_gone(timeout, killed=False))
    except (OSError, ValueError):
        reply = None
        notices.append(
            "The kernel exited during this cell. The namespace is gone and the next cell starts "
            "a new kernel. Files in the working directory remain."
        )
    finally:
        shown = (reply or {}).get("images", [])
        after = handle._call("cell", phase="end", images=shown)  # noqa: SLF001
    reply = reply or {"error": None, "value": None, "images": [], "unshown": []}
    text = _text(reply, notices, config, workspace)
    played = after.pop("step") - before["step"]
    body = {"elapsed_s": round(played / before["rate"], 2), "steps": played, **after}
    if as_json:
        sys.stdout.write(json.dumps({"text": text, "body": body, "images": reply["images"]}) + "\n")
    else:
        lines = [text] if text else []
        lines.append(json.dumps(body))
        lines += [_caption(image) for image in reply["images"]]
        sys.stdout.write("\n".join(lines) + "\n")
    return 1 if reply["error"] else 0


def _connect(workspace: Path) -> socket.socket:
    """A connection to the kernel, started first when none is listening."""
    path = workspace / KERNEL_SOCKET
    with contextlib.suppress(OSError):
        return _dial(path)
    path.parent.mkdir(exist_ok=True)
    with (workspace / ".rua/kernel.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with contextlib.suppress(OSError):
            return _dial(path)
        path.unlink(missing_ok=True)
        _spawn(workspace)
        deadline = time.monotonic() + START_S
        while True:
            try:
                return _dial(path)
            except OSError:
                if time.monotonic() > deadline:
                    log = (workspace / KERNEL_LOG).read_text(errors="replace")[-2000:]
                    raise OSError(f"the kernel did not start: {log or 'no output'}") from None
                time.sleep(0.05)


def _dial(path: Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock.connect(str(path))
    except OSError:
        sock.close()
        raise
    return sock


def _spawn(workspace: Path) -> None:
    """Start the kernel in a session of its own, so it outlives this command."""
    child = os.fork()
    if child == 0:
        try:
            os.setsid()
            if os.fork() == 0:
                null = os.open(os.devnull, os.O_RDWR)
                for fd in (0, 1, 2):
                    os.dup2(null, fd)
                os.chdir(workspace)
                kernel = [sys.executable, "-I", str(HERE / "kernel.py"), "serve"]
                os.execv(sys.executable, kernel)  # noqa: S606
        finally:
            os._exit(0)
    os.waitpid(child, 0)


def _await_reply(kernel: socket.socket, timeout: float, wire: Any) -> dict[str, Any] | None:
    """The kernel's reply, interrupting the cell after ``timeout``. ``None`` is a kernel that
    did not stop within the grace after the interrupt. A kernel that exits raises
    ``ConnectionError``."""
    timed_out = not select.select([kernel], [], [], timeout)[0]
    if timed_out:
        wire.send(kernel, {"interrupt": True})
        if not select.select([kernel], [], [], INTERRUPT_GRACE_S)[0]:
            return None
    reply = wire.recv(kernel)
    if reply is None:
        raise ConnectionError("the kernel exited")
    if timed_out:
        reply["timed_out"] = True
    return reply


def _kill(workspace: Path) -> None:
    with contextlib.suppress(OSError, ValueError):
        os.kill(int((workspace / KERNEL_PID).read_text()), signal.SIGKILL)
    (workspace / KERNEL_SOCKET).unlink(missing_ok=True)


def _gone(timeout: float, *, killed: bool) -> str:
    return f"The cell ran longer than {timeout:g} s and was " + (
        "stopped by ending the kernel. The namespace is gone and the next cell starts a new "
        "kernel. Files in the working directory remain."
        if killed
        else "interrupted. The namespace survived."
    )


def _text(
    reply: dict[str, Any], notices: list[str], config: dict[str, Any], workspace: Path
) -> str:
    """The reply's text, with its middle cut past ``output_chars`` and saved whole."""
    output = workspace / reply["output"] if reply.get("output") else None
    blocks = []
    if output is not None and output.exists():
        blocks.append(output.read_text(errors="replace").rstrip())
    if reply["error"]:
        blocks.append(reply["error"])
    if reply["value"] is not None:
        blocks.append(f"Out: {reply['value']}")
    if reply["unshown"]:
        blocks.append(
            f"{len(reply['unshown'])} more images were saved and not shown, because a cell "
            f"shows at most {config['max_images']}: " + ", ".join(reply["unshown"])
        )
    text = "\n".join(block for block in [*blocks, *notices] if block)
    limit = config["output_chars"]
    if len(text) <= limit or output is None:
        if output is not None:
            output.unlink(missing_ok=True)
        return text
    output.write_text(text)
    head = limit // 2
    gone = len(text) - limit
    return (
        f"{text[:head]}\n[{gone} characters cut. The full text is in {reply['output']}]\n"
        f"{text[len(text) - (limit - head) :]}"
    )


def _caption(image: dict[str, str]) -> str:
    return f"image {image['path']}" + (f": {image['caption']}" if image["caption"] else "")


def serve(config: dict[str, Any]) -> None:
    workspace = Path.cwd()
    _detach(workspace / KERNEL_LOG)
    import helpers  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import robot  # noqa: PLC0415
    import wire  # noqa: PLC0415

    sys.path.remove(str(HERE))
    sys.path.insert(0, str(workspace))
    signal.signal(signal.SIGINT, signal.default_int_handler)
    _limit(config["memory_mb"], config["file_mb"])

    sys.modules["rua"] = robot
    served = config["enabled"]
    handle = robot.connect()
    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "np": np,
        "robot": handle,
        "show": helpers.Shower(workspace, config["max_images"]),
    }
    if "segment" in served:
        namespace["segment"] = helpers.Segment(handle._call)  # noqa: SLF001
    if "track" in served:
        namespace["track"] = helpers.Track(handle._call)  # noqa: SLF001
    streams = _Streams()
    jobs: queue.Queue[_Job] = queue.Queue()
    listener = socket.socket(socket.AF_UNIX)
    path = workspace / KERNEL_SOCKET
    path.unlink(missing_ok=True)
    listener.bind(str(path))
    listener.listen()
    (workspace / KERNEL_PID).write_text(str(os.getpid()))
    main_thread = threading.main_thread().ident
    assert main_thread is not None
    threading.Thread(
        target=_accept, args=(listener, jobs, main_thread, wire), daemon=True, name="calls"
    ).start()
    threading.Thread(target=handle._call, args=("kernel",), daemon=True).start()  # noqa: SLF001
    while True:
        job: _Job | None = None
        try:
            job = jobs.get()
            if job.abandoned:
                continue
            number = _next(workspace / COUNT)
            with job.lock:
                job.running = True
            try:
                reply = _run(number, job.message["code"], namespace, streams, robot.MoveError)
            finally:
                with job.lock:
                    job.running = False
            job.finish(reply)
        except KeyboardInterrupt:
            if job is not None:
                job.running = False
                job.finish(_interrupted())


@dataclass
class _Job:
    """One cell: its message, whether it runs now, whether its caller left, and its reply."""

    message: dict[str, Any]
    lock: threading.Lock = field(default_factory=threading.Lock)
    done: threading.Event = field(default_factory=threading.Event)
    running: bool = False
    abandoned: bool = False
    reply: dict[str, Any] | None = None

    def finish(self, reply: dict[str, Any]) -> None:
        if self.reply is None:
            self.reply = reply
        while not self.done.is_set():
            try:
                self.done.set()
            except KeyboardInterrupt:
                continue

    def interrupt(self, main_thread: int) -> None:
        with self.lock:
            if self.running:
                signal.pthread_kill(main_thread, signal.SIGINT)


def _accept(listener: socket.socket, jobs: queue.Queue[_Job], main_thread: int, wire: Any) -> None:
    while True:
        connection, _ = listener.accept()
        threading.Thread(
            target=_call, args=(connection, jobs, main_thread, wire), daemon=True
        ).start()


def _call(connection: socket.socket, jobs: queue.Queue[_Job], main_thread: int, wire: Any) -> None:
    """Queue one cell, interrupt it when its caller asks or leaves, and send its reply."""
    with connection:
        message = wire.recv(connection)
        if message is None:
            return
        job = _Job(message)
        jobs.put(job)

        def watch() -> None:
            while not job.done.is_set():
                try:
                    frame = wire.recv(connection)
                except (OSError, ValueError):
                    frame = None
                if job.done.is_set():
                    return
                if frame is None:
                    job.abandoned = True
                    job.interrupt(main_thread)
                    return
                job.interrupt(main_thread)

        threading.Thread(target=watch, daemon=True).start()
        job.done.wait()
        with contextlib.suppress(OSError):
            wire.send(connection, job.reply)


def _next(counter: Path) -> int:
    """The next cell's number, counted across the episode's kernels."""
    try:
        number = int(counter.read_text()) + 1
    except (OSError, ValueError):
        number = 1
    counter.write_text(str(number))
    return number


def _interrupted() -> dict[str, Any]:
    return {"error": "KeyboardInterrupt", "value": None, "images": [], "unshown": []}


def _detach(log: Path) -> None:
    """Point stdin at ``/dev/null`` and stdout and stderr at ``log``, so whoever started the
    kernel need not read them."""
    log.parent.mkdir(exist_ok=True)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


def _limit(memory_mb: int, file_mb: int) -> None:
    """Cap this process's memory and file size. Both limits are hard, so a cell cannot lift them.
    Memory is the data segment, so an allocation past it raises ``MemoryError`` in the cell."""
    import resource  # noqa: PLC0415

    for which, megabytes in ((resource.RLIMIT_DATA, memory_mb), (resource.RLIMIT_FSIZE, file_mb)):
        if megabytes > 0:
            resource.setrlimit(which, (megabytes << 20, megabytes << 20))
    if memory_mb > 0 or file_mb > 0:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


class _Streams:
    """stdout and stderr as one file per cell. Both are unbuffered, so their order is kept."""

    def __init__(self) -> None:
        self.saved = (os.dup(1), os.dup(2))
        sys.stdout = io.TextIOWrapper(
            io.FileIO(1, "w", closefd=False), encoding="utf-8", errors="replace", write_through=True
        )
        sys.stderr = io.TextIOWrapper(
            io.FileIO(2, "w", closefd=False), encoding="utf-8", errors="replace", write_through=True
        )

    def capture(self, path: str) -> None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)

    def release(self) -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self.saved[0], 1)
        os.dup2(self.saved[1], 2)


def _run(
    number: int,
    code: str,
    namespace: dict[str, Any],
    streams: _Streams,
    move_error: type[Exception],
) -> dict[str, Any]:
    """Run one cell. A robot call that raised and was not caught says the line it stopped on."""
    name = f"<cell {number}>"
    output = f"outputs/{number:03d}.txt"
    linecache.cache[name] = (len(code), None, code.splitlines(keepends=True), name)
    namespace["show"].begin()
    streams.capture(output)
    error: str | None = None
    value: str | None = None
    try:
        tree = ast.parse(code, name)
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, name, "exec"), namespace)  # noqa: S102
        if last is not None:
            result = eval(compile(ast.Expression(last.value), name, "eval"), namespace)  # noqa: S307
            value = None if result is None else repr(result)
    except SyntaxError as exc:
        error = "".join(traceback.format_exception_only(type(exc), exc)).rstrip()
    except BaseException as exc:
        own = [frame for frame in traceback.extract_tb(exc.__traceback__) if frame.filename == name]
        if isinstance(exc, move_error) and own:
            error = f"Code ran until line {own[0].lineno}. robot.{type(exc).__name__}: {exc}"
        else:
            error = (
                "Traceback (most recent call last):\n"
                + "".join(traceback.format_list(own))
                + "".join(traceback.format_exception_only(type(exc), exc))
            ).rstrip()
    finally:
        streams.release()
    shower = namespace["show"]
    return {
        "cell": number,
        "output": output,
        "error": error,
        "value": value,
        "images": shower.shown,
        "unshown": shower.unshown,
    }


if __name__ == "__main__":
    main()
