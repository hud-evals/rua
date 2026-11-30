"""The frames the control and a kernel exchange: a JSON header and the raw bytes of its arrays.

The kernel imports this file as a top-level module, so it names only the standard library and
numpy. An array anywhere in a message travels as a blob, so a camera frame is never text.
"""

from __future__ import annotations

import asyncio
import json
import struct
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import socket

_HEAD = struct.Struct("!II")
_LIMIT = 1 << 30
_ARRAY = "__ndarray__"


class RequestError(Exception):
    """A request the control answers with an error. ``kind`` names the ``robot`` exception."""

    def __init__(self, kind: str, reason: str, **extra: Any) -> None:
        super().__init__(reason)
        self.kind = kind
        self.reason = reason
        self.extra = extra


def pack(message: Any) -> bytes:
    """``message`` as one frame. Arrays, numpy scalars and plain JSON values are accepted."""
    blobs: list[bytes] = []

    def lift(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            data = np.ascontiguousarray(value).tobytes()
            offset = sum(len(blob) for blob in blobs)
            blobs.append(data)
            return {_ARRAY: [str(value.dtype), list(value.shape), offset, len(data)]}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(key): lift(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [lift(item) for item in value]
        return value

    head = json.dumps(lift(message)).encode()
    blob = b"".join(blobs)
    return _HEAD.pack(len(head), len(blob)) + head + blob


def unpack(head: bytes, blob: bytes) -> Any:
    def drop(value: Any) -> Any:
        if isinstance(value, dict):
            if _ARRAY in value:
                dtype, shape, offset, size = value[_ARRAY]
                flat = np.frombuffer(
                    blob, dtype=dtype, count=size // np.dtype(dtype).itemsize, offset=offset
                )
                return flat.reshape(shape).copy()
            return {key: drop(item) for key, item in value.items()}
        if isinstance(value, list):
            return [drop(item) for item in value]
        return value

    return drop(json.loads(head))


def send(sock: socket.socket, message: Any) -> None:
    sock.sendall(pack(message))


def recv(sock: socket.socket) -> Any:
    """The next message, or ``None`` when the peer has closed."""
    prefix = _recv_exactly(sock, _HEAD.size)
    if prefix is None:
        return None
    head_size, blob_size = _checked(*_HEAD.unpack(prefix))
    body = _recv_exactly(sock, head_size + blob_size)
    if body is None:
        return None
    return unpack(body[:head_size], body[head_size:])


def _recv_exactly(sock: socket.socket, size: int) -> bytes | None:
    chunks: list[bytes] = []
    while size:
        chunk = sock.recv(min(size, 1 << 20))
        if not chunk:
            return None
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


async def asend(writer: asyncio.StreamWriter, message: Any) -> None:
    writer.write(pack(message))
    await writer.drain()


async def arecv(reader: asyncio.StreamReader) -> Any:
    """The next message, or ``None`` when the peer has closed."""
    try:
        prefix = await reader.readexactly(_HEAD.size)
        head_size, blob_size = _checked(*_HEAD.unpack(prefix))
        body = await reader.readexactly(head_size + blob_size)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None
    return unpack(body[:head_size], body[head_size:])


def _checked(head_size: int, blob_size: int) -> tuple[int, int]:
    if head_size + blob_size > _LIMIT:
        raise ValueError(f"a frame of {head_size + blob_size} bytes is over the {_LIMIT} limit")
    return head_size, blob_size
