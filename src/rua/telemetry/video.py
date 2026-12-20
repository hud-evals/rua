"""Per-camera H.264/CMAF video streaming for robot traces."""

from __future__ import annotations

import base64
import contextlib
import importlib
import logging
import queue
import struct
import threading
from collections import deque
from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from hud.types import VideoContent, VideoSegmentStep

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)

# Receives (segment index, bytes, first frame, end frame) on the encoder thread.
SegmentCallback = Callable[[int, bytes, int, int], None]
Outbox = Callable[[str, dict[str, Any]], None]

_FLUSH = object()
# A flush ends the container, and the next one restarts its clock at zero, so each fragment's
# decode time is rewritten to its first frame in units of 1/_FRAME_TICKS frame.
_FRAME_TICKS = 1000


class SegmentEncoder:
    """Encode one camera's frames to CMAF segments, passed to ``on_segment`` on the encoder thread.

    Segment 0 is the init segment; each later one is a fragment of about
    ``segment_seconds``, or less when ``flush`` cut it. The encoder is also the file-like sink
    PyAV muxes into, so ``write`` dispatches each segment as soon as it is whole.
    """

    def __init__(
        self,
        camera: str,
        on_segment: SegmentCallback,
        *,
        fps: int,
        segment_seconds: float = 2.0,
        crf: int = 23,  # x264 quality: 0=best, 51=worst
        max_queued_frames: int = 16,
        keep_every_frame: bool = False,
    ) -> None:
        self.camera = camera
        self.fps = max(1, int(fps))
        self._on_segment = on_segment
        self._gop = max(1, round(self.fps * segment_seconds))  # keyframe interval, in frames
        self._crf = int(crf)
        self._keep_every_frame = keep_every_frame
        self._queue: queue.Queue[Any] = queue.Queue(max_queued_frames)
        # Box-assembly state, touched only on the encoder thread.
        self._buf = bytearray()
        self._pos = self._scan = 0  # write position, and how far boxes have been parsed
        self._index = 0
        self._pending = b""
        self._encoded = self._frag = 0  # frames encoded, and those before the open fragment
        self._thread = threading.Thread(
            target=self._run, name=f"hud-robot-video-{camera}", daemon=True
        )
        self._thread.start()

    def submit(self, frame: NDArray[Any]) -> None:
        """Hand one frame to the encoder; under backpressure it is dropped, unless
        ``keep_every_frame``, which waits."""
        frame = np.array(frame, copy=True)
        if self._keep_every_frame:
            self._put_blocking(frame)
            return
        with contextlib.suppress(queue.Full):
            self._queue.put_nowait(frame)

    def cut(self) -> None:
        """Close the fragment being built, so the next frame starts a keyframe in a new one."""
        self._put_blocking(_FLUSH)

    def finalize(self, timeout: float = 15.0) -> None:
        """Flush the tail fragment and stop the encoder thread (best-effort)."""
        if self._keep_every_frame:
            self._put_blocking(None)
        else:
            try:
                self._queue.put_nowait(None)
            except queue.Full:  # make room for the stop sentinel rather than hang
                with contextlib.suppress(queue.Empty):
                    self._queue.get_nowait()
                self._queue.put_nowait(None)
        self._thread.join(timeout)

    def _put_blocking(self, item: object) -> None:
        while self._thread.is_alive():  # a dead encoder drains nothing, so stop waiting
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def write(self, b: bytes) -> int:
        """Called by PyAV to write bytes to the buffer."""
        end = self._pos + len(b)
        if end > len(self._buf):
            self._buf.extend(b"\x00" * (end - len(self._buf)))
        self._buf[self._pos : end] = b
        self._pos = end
        # ftyp+moov form the init segment (index 0); each moof+mdat is one fragment.
        while len(self._buf) - self._scan >= 8:
            # read the next box's size + type from its 8-byte header
            size = int.from_bytes(self._buf[self._scan : self._scan + 4], "big")
            btype = bytes(self._buf[self._scan + 4 : self._scan + 8])
            if size < 8 or len(self._buf) - self._scan < size:
                break  # box header/body not fully written yet
            box = bytes(self._buf[self._scan : self._scan + size])
            self._scan += size
            # the first moof closes the init segment → ship ftyp+moov; a container opened after
            # a flush repeats it, which is dropped
            if btype == b"moof":
                if not self._index:
                    self._dispatch(self._pending, 0, 0)
                self._pending, box = b"", self._timed(box)
            self._pending += box
            # mdat ends a fragment → ship this moof+mdat as one segment
            if btype == b"mdat":
                self._dispatch(self._pending, self._frag, self._encoded)
                self._pending, self._frag = b"", self._encoded
        return len(b)

    def _timed(self, moof: bytes) -> bytes:
        """``moof`` with its decode time (a 64-bit ``tfdt``) set to ``self._frag`` frames."""
        at = moof.index(b"tfdt") + 8
        return moof[:at] + struct.pack(">Q", self._frag * _FRAME_TICKS) + moof[at + 8 :]

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = (0, self._pos, len(self._buf))[whence] + offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def flush(self) -> None:  # PyAV/ffmpeg may call flush()
        pass

    def _dispatch(self, data: bytes, first: int, end: int) -> None:
        if not data:
            return
        try:
            self._on_segment(self._index, data, first, end)
        except Exception:  # a bad dispatch must not kill encoding
            logger.warning("video segment dispatch failed (camera %s)", self.camera, exc_info=True)
        self._index += 1

    def _run(self) -> None:
        container = stream = None
        try:
            av: Any = importlib.import_module("av")

            while (item := self._queue.get()) is not None:
                if item is _FLUSH:
                    self._close(container, stream)
                    container = None
                    continue
                frame = _to_rgb24(item)
                if frame is None:
                    continue
                if container is None:
                    h, w = frame.shape[:2]
                    container = av.open(
                        self,
                        mode="w",
                        format="mp4",
                        options={
                            "movflags": "+frag_keyframe+empty_moov+default_base_moof",
                            "video_track_timescale": str(self.fps * _FRAME_TICKS),
                        },
                    )
                    stream = container.add_stream("libx264", rate=self.fps)
                    stream.width, stream.height = w, h
                    stream.pix_fmt = "yuv420p"
                    stream.codec_context.time_base = Fraction(1, self.fps)
                    # Fixed GOP (scenecut off) → each fragment is a closed, seekable GOP;
                    # pinned Main/3.0 so the viewer's MSE codec string is fixed (avc1.4d401e).
                    stream.codec_context.options = {
                        "preset": "veryfast",
                        "tune": "zerolatency",
                        "profile": "main",
                        "level": "3.0",
                        "crf": str(self._crf),
                        "x264-params": f"keyint={self._gop}:min-keyint={self._gop}:scenecut=0",
                    }
                assert stream is not None
                vframe = av.VideoFrame.from_ndarray(frame, format="rgb24")
                vframe.pts, vframe.time_base = self._encoded, Fraction(1, self.fps)
                for packet in stream.encode(vframe):
                    container.mux(packet)
                self._encoded += 1
        except Exception:  # isolate encoder faults from the rollout
            logger.warning("video encode failed (camera %s)", self.camera, exc_info=True)
        finally:
            self._close(container, stream)

    @staticmethod
    def _close(container: Any, stream: Any) -> None:
        """Write the open container's last fragment and end it; the next frame opens a new one."""
        if container is not None and stream is not None:
            with contextlib.suppress(Exception):
                for packet in stream.encode(None):
                    container.mux(packet)
                container.close()


class VideoStreamer:
    """One ``SegmentEncoder`` thread per camera, sending each ``VideoSegmentStep`` to ``outbox``.

    ``fps`` is the video's frame rate. A segment's ``t0`` and ``t1`` are the microseconds of its
    first frame and of the frame after its last, on the video's clock.
    """

    def __init__(self, *, fps: int, outbox: Outbox, keep_every_frame: bool = False) -> None:
        try:
            importlib.import_module("av")
        except Exception as exc:
            raise RuntimeError(
                "robot video streaming requires PyAV (`av`), a rua dependency; reinstall rua"
            ) from exc
        self._fps = fps
        self._outbox = outbox
        self._keep_every_frame = keep_every_frame
        self._encoders: dict[str, SegmentEncoder] = {}

    def record(self, obs: dict[str, Any]) -> None:
        """Submit each camera frame in ``obs["data"]`` to that camera's encoder.

        Blocks only when ``keep_every_frame``. Only ``HxWxC`` arrays with 1, 3 or 4 channels
        count as frames, so batched ``[num_envs, dim]`` state is skipped.
        """
        for name, arr in obs.get("data", {}).items():
            shape = cast("tuple[int, ...]", getattr(arr, "shape", ()))
            if getattr(arr, "ndim", 0) != 3 or shape[-1] not in (1, 3, 4):
                continue
            if name not in self._encoders:
                self._encoders[name] = self._make_encoder(name)
            self._encoders[name].submit(arr)

    def flush(self) -> None:
        """Close every camera's current fragment, so the frames so far can be played."""
        for encoder in self._encoders.values():
            encoder.cut()

    def finalize(self) -> None:
        """Flush every camera's tail fragment at teardown (best-effort)."""
        for encoder in self._encoders.values():
            with contextlib.suppress(Exception):  # teardown must not mask the run result
                encoder.finalize()

    def _make_encoder(self, camera: str) -> SegmentEncoder:
        fps, outbox = self._fps, self._outbox

        def on_segment(index: int, data: bytes, first: int, end: int) -> None:
            step = VideoSegmentStep(
                camera=camera,
                index=index,
                t0=first * 1_000_000 // fps,
                t1=end * 1_000_000 // fps,
                segment=VideoContent(
                    type="video", data=base64.b64encode(data).decode("ascii"), mimeType="video/mp4"
                ),
            )
            outbox(step.source, step.model_dump(mode="json", exclude_none=True))

        return SegmentEncoder(camera, on_segment, fps=fps, keep_every_frame=self._keep_every_frame)


class Tape:
    """Each camera's init segment and latest fragments, kept from the ``video_segment`` records
    as they are outboxed, so the env cuts a clip without the rollout. Fragments past ``limit``
    bytes go, oldest first."""

    def __init__(self, limit: int = 64 << 20) -> None:
        self._limit = limit
        self._lock = threading.Lock()
        self._inits: dict[str, bytes] = {}
        self._fragments: deque[tuple[str, int, int, bytes]] = deque()
        self._bytes = 0

    def keep(self, segment: dict[str, Any]) -> None:
        """Keep one ``VideoSegmentStep`` payload."""
        data = base64.b64decode(segment["segment"]["data"])
        with self._lock:
            if segment["index"] == 0:
                self._inits[segment["camera"]] = data
                return
            self._fragments.append((segment["camera"], segment["t0"], segment["t1"], data))
            self._bytes += len(data)
            while self._bytes > self._limit:
                self._bytes -= len(self._fragments.popleft()[3])

    def reached(self, camera: str, t: int) -> bool:
        """Whether ``camera``'s fragments run to ``t``."""
        with self._lock:
            return any(c == camera and t1 >= t for c, _, t1, _ in self._fragments)

    def clip(self, camera: str, t0: int, t1: int) -> bytes | None:
        """``camera``'s init segment and its fragments that overlap ``t0..t1``, one playable MP4,
        or ``None`` when the tape has none of them."""
        with self._lock:
            init = self._inits.get(camera)
            inside = [d for c, a, b, d in self._fragments if c == camera and t0 < b and a < t1]
        if init is None or not inside:
            return None
        return b"".join([init, *inside])


def _to_rgb24(arr: NDArray[Any]) -> NDArray[np.uint8] | None:
    """Coerce a camera array to contiguous ``HxWx3`` uint8, or ``None`` if it is not an image.

    Odd heights and widths are cropped to even, which yuv420p needs.
    """
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3:
        return None
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] >= 4:
        arr = arr[:, :, :3]
    if arr.shape[2] != 3:
        return None
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    h, w = arr.shape[:2]
    if h % 2 or w % 2:
        arr = arr[: h - (h % 2), : w - (w % 2)]
    return np.ascontiguousarray(arr)
