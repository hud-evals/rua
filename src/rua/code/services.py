"""Model services: ``segment``, ``track`` and learned depth, which the control asks over HTTP.

The kernel never opens a connection to a service. A helper sends a request over the unix socket
to this control, which posts to the configured URL with a deadline and retries and hands back the
decoded answer. A helper whose service is not configured is not in the kernel's namespace.

The wire protocol of a service. Every call is ``POST <url>`` with a JSON body and answers
``200`` with a JSON body. An image is ``{"format": "png", "data": "<base64>"}`` and has the
camera's size. A mask is a PNG image of that size in which a non-zero pixel is in the mask. Pixel
coordinates are ``[x, y]`` from the top left. ``5xx`` and ``429`` are retried, other statuses are
not.

``segment``
    request ``{"image": Image, "text": str | null, "points": [[x, y], ...] | null,
    "point_labels": [1 | 0, ...] | null, "box": [x0, y0, x1, y1] | null}``. Exactly one of
    ``text``, ``points`` and ``box`` is set. A point label of 1 is on the object, 0 is off it.
    response ``{"masks": [Image, ...], "boxes": [[x0, y0, x1, y1], ...], "scores": [float, ...],
    "labels": [str, ...]}`` with one entry per object, in the order the service ranks them.
    ``labels`` may be left out.

``track``
    request ``{"frames": [Image, ...], "points": [[x, y], ...], "query_frame": int}``. The points
    are in frame ``query_frame``. All frames have one size.
    response ``{"tracks": [[[x, y], ...], ...], "visible": [[bool, ...], ...]}`` with one row per
    frame and one entry per point.

``depth``
    request ``{"image": Image, "K": [[float, ...], ...] | null}``, with the camera's 3 x 3
    intrinsics when the env gives them.
    response ``{"depth": {"dtype": "float32", "shape": [height, width], "data": "<base64>"}}``,
    metric depth in metres along the camera's axis, little-endian, row-major. The control calls
    it for a camera with no sensor depth when ``learned_depth`` is on.

A service that is down, slow or sends an answer that does not match raises ``robot.ServiceError``
in the cell.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import io
import json
import time
import urllib.error
import urllib.request
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from rua.code import wire
from rua.code.settings import served_services

if TYPE_CHECKING:
    from rua.code.control import CodeControl
    from rua.direct.settings import Settings

MAX_ANSWER_BYTES = 512 << 20
RETRIED_STATUS = frozenset({429, 500, 502, 503, 504})
BACKOFF_S = 0.25
# Services run beside the env, so a proxy in the environment is never the way to reach one.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class _Unreachable(Exception):
    """One attempt failed in a way that another attempt may fix."""


def post_json(url: str, payload: Any, *, timeout_s: float, retries: int) -> Any:
    """The JSON answer of ``POST url``, trying up to ``retries + 1`` times inside ``timeout_s``.

    Raises ``wire.RequestError`` of kind ``ServiceError`` with a reason that names no URL.
    """
    body = json.dumps(payload).encode()
    deadline = time.monotonic() + timeout_s
    problem = ""
    attempts = 0
    while attempts <= retries and (left := deadline - time.monotonic()) > 0:
        attempts += 1
        try:
            return _post_once(url, body, left)
        except _Unreachable as exc:
            problem = str(exc)
        if attempts <= retries:
            time.sleep(max(0.0, min(BACKOFF_S * 2 ** (attempts - 1), deadline - time.monotonic())))
    raise wire.RequestError(
        "ServiceError",
        f"no answer within {timeout_s:g} s after {attempts} "
        f"{'try' if attempts == 1 else 'tries'}: {problem or 'the deadline passed'}",
    )


def _post_once(url: str, body: bytes, timeout_s: float) -> Any:
    request = urllib.request.Request(  # noqa: S310
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with _OPENER.open(request, timeout=timeout_s) as response:
            data = response.read(MAX_ANSWER_BYTES + 1)
    except urllib.error.HTTPError as exc:
        detail = _detail(exc)
        if exc.code in RETRIED_STATUS:
            raise _Unreachable(f"HTTP {exc.code}{detail}") from exc
        raise wire.RequestError(
            "ServiceError", f"the service refused the request: HTTP {exc.code}{detail}"
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise _Unreachable(f"{type(reason).__name__}: {reason}") from exc
    if len(data) > MAX_ANSWER_BYTES:
        raise wire.RequestError("ServiceError", "the answer is too large")
    try:
        return json.loads(data)
    except ValueError as exc:
        raise wire.RequestError("ServiceError", "the answer is not JSON") from exc


def _detail(error: urllib.error.HTTPError) -> str:
    try:
        text = error.read(400).decode(errors="replace").strip()
    except OSError:
        return ""
    return f" ({text[:200]})" if text else ""


class Services:
    """The configured model services of one control, and learned depth's cache."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.urls = served_services(settings)
        self._depth: dict[str, tuple[bytes, np.ndarray]] = {}

    def reset(self) -> None:
        """A new episode: forget the depth the last one computed."""
        self._depth.clear()

    async def call(self, name: str, payload: dict[str, Any]) -> dict[str, Any]:
        """The answer of the service ``name`` to ``payload``, as a dict."""
        timeout_s = self.settings["service_timeout_s"]
        try:
            answer = await asyncio.wait_for(
                asyncio.to_thread(
                    post_json,
                    self.urls[name],
                    payload,
                    timeout_s=timeout_s,
                    retries=self.settings["service_retries"],
                ),
                timeout=timeout_s + 1.0,
            )
        except wire.RequestError as exc:
            raise wire.RequestError(
                "ServiceError", f"the {name} service: {exc.reason}", service=name
            ) from exc
        except TimeoutError as exc:
            raise wire.RequestError(
                "ServiceError",
                f"the {name} service did not answer within {timeout_s:g} s",
                service=name,
            ) from exc
        if not isinstance(answer, dict):
            raise _invalid(name, "the answer is not a JSON object")
        return answer

    async def depth(self, name: str, fields: dict[str, Any]) -> np.ndarray:
        rgb = _rgb("depth", fields["rgb"])
        digest = hashlib.blake2b(np.ascontiguousarray(rgb).tobytes(), digest_size=16).digest()
        cached = self._depth.get(name)
        if cached is not None and cached[0] == digest:
            return cached[1]
        K = fields.get("K")
        answer = await self.call("depth", {"image": _png(rgb), "K": _plain(K)})
        try:
            item = answer["depth"]
            height, width = rgb.shape[:2]
            if item["dtype"] != "float32" or list(item["shape"]) != [height, width]:
                raise ValueError("dtype or shape")
            flat = np.frombuffer(base64.b64decode(item["data"], validate=True), dtype="<f4")
            depth = flat.reshape(height, width).astype(np.float32)
        except (KeyError, TypeError, ValueError, binascii.Error) as exc:
            raise _invalid("depth", f"depth as float32 of {rgb.shape[0]} x {rgb.shape[1]}") from exc
        self._depth[name] = (digest, depth)
        return depth


def _invalid(name: str, what: str) -> wire.RequestError:
    return wire.RequestError(
        "ServiceError",
        f"the {name} service sent an answer that does not match: {what}",
        service=name,
    )


def _png(array: np.ndarray) -> dict[str, str]:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return {"format": "png", "data": base64.b64encode(buffer.getvalue()).decode()}


def _rgb(name: str, value: Any) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.uint8
        or value.ndim != 3
        or value.shape[2] != 3
    ):
        raise wire.RequestError(
            "ServiceError", f"{name} needs a height x width x 3 uint8 image", service=name
        )
    return value


async def serve_segment(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    image = _rgb("segment", args.get("image"))
    height, width = image.shape[:2]
    payload = {
        "image": _png(image),
        "text": args.get("text"),
        "points": _plain(args.get("points")),
        "point_labels": _plain(args.get("point_labels")),
        "box": _plain(args.get("box")),
    }
    answer = await control.services.call("segment", payload)
    try:
        masks = [_mask(item, width, height) for item in answer["masks"]]
        count = len(masks)
        boxes = np.asarray(answer["boxes"], dtype=np.float32).reshape(count, 4)
        scores = np.asarray(answer["scores"], dtype=np.float32).reshape(count)
        labels = [str(label) for label in answer.get("labels", [""] * count)]
        if len(labels) != count:
            raise ValueError("labels")
    except (KeyError, TypeError, ValueError, binascii.Error, OSError) as exc:
        raise _invalid(
            "segment",
            _what(
                exc,
                "masks, boxes, scores and labels, one each per object, masks at the image's size",
            ),
        ) from exc
    return {
        "masks": np.stack(masks) if masks else np.zeros((0, height, width), dtype=bool),
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
    }


async def serve_track(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    frames = args.get("frames")
    if (
        not isinstance(frames, np.ndarray)
        or frames.dtype != np.uint8
        or frames.ndim != 4
        or frames.shape[3] != 3
    ):
        raise wire.RequestError(
            "ServiceError", "track needs frames of height x width x 3 uint8", service="track"
        )
    points = np.asarray(args["points"], dtype=np.float64).reshape(-1, 2)
    payload = {
        "frames": [_png(frame) for frame in frames],
        "points": points.tolist(),
        "query_frame": int(args.get("query_frame", 0)),
    }
    answer = await control.services.call("track", payload)
    count, total = len(points), len(frames)
    try:
        tracks = np.asarray(answer["tracks"], dtype=np.float32).reshape(total, count, 2)
        visible = np.asarray(answer["visible"], dtype=bool).reshape(total, count)
    except (KeyError, TypeError, ValueError) as exc:
        raise _invalid(
            "track",
            f"tracks of {total} frames x {count} points x 2 and visible of {total} x {count}",
        ) from exc
    return {"tracks": tracks, "visible": visible}


async def add_learned_depth(control: CodeControl, cameras: dict[str, dict[str, Any]]) -> None:
    """Fill ``depth`` and ``depth_source`` of each camera that has no depth. A camera that has
    sensor depth keeps it. Does nothing unless ``learned_depth`` is on."""
    if "depth" not in control.services.urls:
        return
    missing = [name for name, fields in cameras.items() if fields.get("depth") is None]
    depths = await asyncio.gather(
        *(control.services.depth(name, cameras[name]) for name in missing)
    )
    for name, depth in zip(missing, depths, strict=True):
        cameras[name]["depth"] = depth
        cameras[name]["depth_source"] = "learned"


def _mask(item: Any, width: int, height: int) -> np.ndarray:
    if item["format"] != "png":
        raise ValueError("mask format")
    with Image.open(io.BytesIO(base64.b64decode(item["data"], validate=True))) as image:
        if image.size != (width, height):
            raise ValueError(f"a mask of {image.size[0]} x {image.size[1]}")
        return np.asarray(image.convert("L")) > 0


def _plain(value: Any) -> Any:
    return value.tolist() if isinstance(value, np.ndarray) else value


def _what(exc: Exception, expected: str) -> str:
    detail = str(exc)
    return f"{expected}" + (f" ({detail})" if isinstance(exc, ValueError) and detail else "")
