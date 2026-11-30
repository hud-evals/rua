"""A stub of the model services Code Control calls: ``segment``, ``track`` and ``depth``.

``FakeServices`` serves the wire protocol written in ``rua.environment.code.services`` from a
thread on loopback, with answers that are easy to check, and records every request. A behaviour
makes one service fail: ``busy`` answers 503 that many times first, ``status`` answers that code,
``slow`` waits that many seconds, ``garbage`` sends an answer that does not match.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
from PIL import Image

DEPTH_BASE = 0.5
DEPTH_PER_ROW = 0.001
BLOCK = 11


@dataclass
class Behaviour:
    busy: int = 0
    status: int | None = None
    slow: float = 0.0
    garbage: bool = False


@dataclass
class Seen:
    service: str
    body: dict[str, Any]
    client: str


class _Server(ThreadingHTTPServer):
    daemon_threads = True


@dataclass
class FakeServices:
    behaviour: dict[str, Behaviour] = field(default_factory=dict)
    seen: list[Seen] = field(default_factory=list)
    server: _Server | None = None

    def __enter__(self) -> FakeServices:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                owner.handle(self)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = _Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc: object) -> None:
        assert self.server is not None
        self.server.shutdown()
        self.server.server_close()

    def url(self, name: str) -> str:
        assert self.server is not None
        return f"http://127.0.0.1:{self.server.server_port}/{name}"

    def count(self, name: str) -> int:
        return sum(item.service == name for item in self.seen)

    def requests(self, name: str) -> list[dict[str, Any]]:
        return [item.body for item in self.seen if item.service == name]

    def handle(self, request: BaseHTTPRequestHandler) -> None:
        name = request.path.strip("/")
        body = json.loads(request.rfile.read(int(request.headers["Content-Length"])))
        self.seen.append(Seen(name, body, request.client_address[0]))
        how = self.behaviour.get(name, Behaviour())
        if how.slow:
            time.sleep(how.slow)
        if how.busy and self.count(name) <= how.busy:
            return reply(request, 503, {"error": "busy"})
        if how.status is not None:
            return reply(request, how.status, {"error": "no"})
        answer = {"segment": segment, "track": track, "depth": depth}[name](body)
        if how.garbage:
            answer = {"masks": "not a list"} if name == "segment" else {}
        return reply(request, 200, answer)


def reply(request: BaseHTTPRequestHandler, status: int, answer: dict[str, Any]) -> None:
    data = json.dumps(answer).encode()
    request.send_response(status)
    request.send_header("Content-Type", "application/json")
    request.send_header("Content-Length", str(len(data)))
    request.end_headers()
    request.wfile.write(data)


def decode(item: dict[str, str]) -> np.ndarray:
    assert item["format"] == "png"
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(item["data"]))))


def encode(array: np.ndarray) -> dict[str, str]:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return {"format": "png", "data": base64.b64encode(buffer.getvalue()).decode()}


def block(height: int, width: int, x: float, y: float, size: int = BLOCK) -> np.ndarray:
    """A mask that is a square of ``size`` pixels around ``(x, y)``."""
    mask = np.zeros((height, width), dtype=bool)
    half = size // 2
    mask[max(0, int(y) - half) : int(y) + half + 1, max(0, int(x) - half) : int(x) + half + 1] = (
        True
    )
    return mask


def box_of(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def segment(body: dict[str, Any]) -> dict[str, Any]:
    """``text``: ``"none"`` finds nothing, ``"pair"`` two objects, anything else one at the
    image's centre. ``points`` and ``box`` give the object there."""
    height, width = decode(body["image"]).shape[:2]
    if body["text"] is not None:
        centres = {"none": [], "pair": [(width / 3, height / 2), (2 * width / 3, height / 2)]}.get(
            body["text"], [(width / 2, height / 2)]
        )
        masks = [block(height, width, x, y) for x, y in centres]
        labels = [body["text"]] * len(masks)
    elif body["box"] is not None:
        x0, y0, x1, y1 = body["box"]
        mask = np.zeros((height, width), dtype=bool)
        mask[int(y0) : int(y1), int(x0) : int(x1)] = True
        masks, labels = [mask], ["box"]
    else:
        x, y = next(p for p, on in zip(body["points"], body["point_labels"], strict=True) if on)
        masks, labels = [block(height, width, x, y)], ["points"]
    return {
        "masks": [encode(mask.astype(np.uint8) * 255) for mask in masks],
        "boxes": [box_of(mask) for mask in masks],
        "scores": [round(0.9 - 0.1 * i, 2) for i in range(len(masks))],
        "labels": labels,
    }


def track(body: dict[str, Any]) -> dict[str, Any]:
    """Every point moves one pixel right per frame and goes out of sight in the last frame."""
    points = np.asarray(body["points"], dtype=float)
    frames = len(body["frames"])
    shifts = [np.array([t - body["query_frame"], 0.0]) for t in range(frames)]
    moved = [(points + shift).tolist() for shift in shifts]
    visible = [[t < frames - 1] * len(points) for t in range(frames)]
    return {"tracks": moved, "visible": visible}


def depth(body: dict[str, Any]) -> dict[str, Any]:
    height, width = decode(body["image"]).shape[:2]
    rows = DEPTH_BASE + DEPTH_PER_ROW * np.arange(height, dtype=np.float32)
    values = np.repeat(rows[:, None], width, axis=1).astype("<f4")
    return {
        "depth": {
            "dtype": "float32",
            "shape": [height, width],
            "data": base64.b64encode(values.tobytes()).decode(),
        }
    }


def expected_depth(height: int, width: int) -> np.ndarray:
    rows = DEPTH_BASE + DEPTH_PER_ROW * np.arange(height, dtype=np.float32)
    return np.repeat(rows[:, None], width, axis=1).astype(np.float32)
