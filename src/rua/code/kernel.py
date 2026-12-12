"""The kernel: one Python process per episode, inside the workspace, that runs the agent's cells.

``python -I kernel.py serve`` listens on ``.rua/kernel.sock`` in the workspace, its working
directory. Each connection is one call: the cell arrives as one frame and its reply goes back as
one frame. Calls run one at a time, in the order they arrive, in this process's main thread, with
stdout and stderr, including a subprocess's, going to a file named in the call. Names, imports and
threads carry from one cell to the next. A frame ``{"interrupt": true}``, or the connection
closing, while its cell runs raises ``KeyboardInterrupt`` in the cell.

The robot's socket and what the control serves are read from ``/run/rua/kernel.json``. The
kernel loads ``wire``, ``robot`` and ``helpers`` as top-level modules, so none of them may name
``rua``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import linecache
import os
import queue
import signal
import socket
import sys
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RUN_DIR = Path("/run/rua")
KERNEL_SOCKET = Path(".rua/kernel.sock")
KERNEL_LOG = Path(".rua/kernel.log")


def main() -> None:
    parser = argparse.ArgumentParser(prog="kernel")
    parser.add_argument("command", choices=["serve"])
    parser.parse_args()
    serve(json.loads((RUN_DIR / "kernel.json").read_text()))


def serve(config: dict[str, Any]) -> None:
    workspace = Path.cwd()
    _detach(workspace / KERNEL_LOG)
    here = str(Path(__file__).parent)
    sys.path.insert(0, here)
    import helpers  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import robot  # noqa: PLC0415
    import wire  # noqa: PLC0415

    sys.path.remove(here)
    sys.path.insert(0, str(workspace))
    signal.signal(signal.SIGINT, signal.default_int_handler)
    _limit(config["memory_mb"], config["file_mb"])

    served = config["enabled"]
    handle = robot.Robot(config["socket"], served)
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
    main_thread = threading.main_thread().ident
    assert main_thread is not None
    threading.Thread(
        target=_accept, args=(listener, jobs, main_thread, wire), daemon=True, name="calls"
    ).start()
    while True:
        job: _Job | None = None
        try:
            job = jobs.get()
            if job.abandoned:
                continue
            with job.lock:
                job.running = True
            try:
                reply = _run(job.message, namespace, streams)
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
    """One call: the cell, whether it runs now, whether its caller left, and its reply."""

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
    """Queue one call, interrupt it when its caller asks or leaves, and send its reply."""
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


def _run(message: dict[str, Any], namespace: dict[str, Any], streams: _Streams) -> dict[str, Any]:
    name = f"<cell {message['id']}>"
    code: str = message["code"]
    linecache.cache[name] = (len(code), None, code.splitlines(keepends=True), name)
    namespace["robot"]._cell = message["id"]  # noqa: SLF001
    namespace["show"].begin()
    streams.capture(message["output"])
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
        error = (
            "Traceback (most recent call last):\n"
            + "".join(traceback.format_list(own))
            + "".join(traceback.format_exception_only(type(exc), exc))
        ).rstrip()
    finally:
        namespace["robot"]._cell = 0  # noqa: SLF001
        streams.release()
    shower = namespace["show"]
    return {"error": error, "value": value, "images": shower.shown, "unshown": shower.unshown}


if __name__ == "__main__":
    main()
