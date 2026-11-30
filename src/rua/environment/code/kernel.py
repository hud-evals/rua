"""The kernel: one Python process per episode that runs the agent's cells.

The control starts it as ``python -I kernel.py`` with a cleaned environment and gives it a
channel for cells and a unix socket path for ``robot`` requests. A cell runs in this process's
main thread with stdout and stderr, including a subprocess's, going to a file the control reads.
Names, imports and threads carry from one cell to the next.

It loads ``wire``, ``robot`` and ``helpers`` as top-level modules, so none of them may name
``rua``.
"""

from __future__ import annotations

import argparse
import ast
import io
import linecache
import os
import signal
import socket
import sys
import threading
import traceback
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--socket", required=True)
    parser.add_argument("--channel-fd", type=int, required=True)
    parser.add_argument("--interrupt-fd", type=int, required=True)
    parser.add_argument("--memory-mb", type=int, default=0, help="data segment cap, 0 for none")
    parser.add_argument("--file-mb", type=int, default=0, help="largest file written, 0 for none")
    parser.add_argument("--enabled", required=True, help="the requests the control serves")
    parser.add_argument("--max-images", type=int, required=True)
    args = parser.parse_args()

    workspace = Path(args.workspace)
    here = str(Path(__file__).parent)
    sys.path.insert(0, here)
    import helpers  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415
    import robot  # noqa: PLC0415
    import wire  # noqa: PLC0415

    sys.path.remove(here)
    sys.path.insert(0, str(workspace))
    os.chdir(workspace)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    _limit(args.memory_mb, args.file_mb)
    channel = socket.socket(fileno=args.channel_fd)
    _interruptible(socket.socket(fileno=args.interrupt_fd))

    served = args.enabled.split(",")
    handle = robot.Robot(args.socket, served)
    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "np": np,
        "robot": handle,
        "show": helpers.Shower(workspace, args.max_images),
    }
    if "segment" in served:
        namespace["segment"] = helpers.Segment(handle._call)  # noqa: SLF001
    if "track" in served:
        namespace["track"] = helpers.Track(handle._call)  # noqa: SLF001
    streams = _Streams()
    while True:
        try:
            message = wire.recv(channel)
            if message is None:
                return
            reply = _run(message, namespace, streams)
            wire.send(channel, reply)
        except KeyboardInterrupt:
            continue


def _limit(memory_mb: int, file_mb: int) -> None:
    """Cap this process's memory and file size. Both limits are hard, so a cell cannot lift them.
    Memory is the data segment, so an allocation past it raises ``MemoryError`` in the cell."""
    import resource  # noqa: PLC0415

    for which, megabytes in ((resource.RLIMIT_DATA, memory_mb), (resource.RLIMIT_FSIZE, file_mb)):
        if megabytes > 0:
            resource.setrlimit(which, (megabytes << 20, megabytes << 20))
    if memory_mb > 0 or file_mb > 0:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _interruptible(interrupts: socket.socket) -> None:
    """Raise ``KeyboardInterrupt`` in the main thread for each byte the control sends.

    The control cannot signal a kernel under a pid namespace, so it asks over a socket instead.
    """
    main = threading.main_thread().ident
    assert main is not None

    def listen() -> None:
        while interrupts.recv(1):
            signal.pthread_kill(main, signal.SIGINT)

    threading.Thread(target=listen, daemon=True, name="interrupts").start()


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
