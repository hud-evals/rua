"""Robot trace recording: numeric state, per-camera H.264 video, and each request's action rows."""

from __future__ import annotations

import base64
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from hud.types import ImageContent

from rua.telemetry.steps import ActionStep, ObservationStep, RequestStatus, StateFeature

from .video import Outbox, VideoStreamer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud.types import Step
    from numpy.typing import NDArray


def to_numpy(x: Any) -> NDArray[Any]:
    """Coerce a torch tensor / array / scalar to a numpy array (no torch dependency)."""
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


class TraceRecorder:
    """Hands one episode's robot telemetry to ``outbox``, a record at a time; lifecycle stays with
    the caller.

    Each record is a step's ``source`` and its JSON payload. Steps and video fragments share one
    clock, microseconds from the first video frame (see ``time``). ``obs_space`` labels
    observations from the env contract; ``state_names`` are the contract-free fallback labels.
    ``keep_every_video_frame`` makes ``record_observation`` wait for the encoder instead of
    dropping frames. ``video_fps`` encodes the video at that frame rate, below ``fps``, and records
    one state step per video frame, both from the tick nearest the frame's time, so video time
    stays sim time. The newest tick between two frames is held and emitted by
    ``flush_observation`` and ``close``, so a request's last tick always has its state.
    """

    def __init__(
        self,
        *,
        outbox: Outbox,
        fps: int = 10,
        obs_space: dict[str, Any] | None = None,
        state_names: dict[str, list[str]] | None = None,
        keep_every_video_frame: bool = False,
        video_fps: int | None = None,
    ) -> None:
        self._outbox = outbox
        self._fps = fps
        self._obs_space = obs_space
        self._state_names = state_names or {}
        self._keep_every_video_frame = keep_every_video_frame
        self._video_fps = fps if video_fps is None else min(video_fps, fps)
        if self._video_fps < 1:
            raise ValueError(f"video_fps must be at least 1, got {video_fps}")
        self._next_frame = 0
        self._held: ObservationStep | None = None
        self._last_data: dict[str, Any] | None = None  # the latest observation's data
        self._cut = 0  # where the last action ended
        self.reward = 0.0
        self._video: VideoStreamer | None = None  # lazy, one per episode

    def _emit(self, step: Step) -> None:
        self._outbox(step.source, step.model_dump(mode="json", exclude_none=True))

    def time(self, tick: int) -> int:
        """``tick`` in microseconds from the first video frame. A tick the video shows is its
        frame's time; any other is at ``tick / fps``."""
        frame = (2 * tick * self._video_fps + self._fps) // (2 * self._fps)
        if self._frame_tick(frame) == tick:
            return frame * 1_000_000 // self._video_fps
        return tick * 1_000_000 // self._fps

    @property
    def video_fps(self) -> int:
        return self._video_fps

    def video_end(self) -> int:
        """Microseconds from the first video frame to the frame the video records next."""
        return self._next_frame * 1_000_000 // self._video_fps

    def record_observation(
        self,
        data: dict[str, Any],
        *,
        tick: int,
        measured: Mapping[str, StateFeature] | None = None,
    ) -> None:
        """One tick's observation: numeric-state span + per-camera video.

        ``data`` maps feature names to per-env arrays; camera frames (``HxWxC``)
        go to the video path, flat numeric vectors become labelled state. ``measured``
        adds the embodiment's measured parts beside them. Camera frames and the state span are
        recorded on the ticks ``video_fps`` selects; the others are held until the next one.
        """
        if self._obs_space is not None:
            step = ObservationStep.from_obs(
                {"data": data}, t=self.time(tick), obs_space=self._obs_space
            )
        else:
            state: dict[str, StateFeature] = {}
            for name, val in data.items():
                arr = to_numpy(val)
                if arr.ndim >= 2:
                    continue  # camera frames travel as video
                flat = np.atleast_1d(arr).astype(float).ravel()
                if 0 < flat.size <= 512:
                    labels = self._state_names.get(name, [])
                    state[name] = StateFeature(
                        names=labels if len(labels) == flat.size else [], values=flat.tolist()
                    )
            step = ObservationStep(t=self.time(tick), state=state)
        step.state.update(measured or {})
        last, self._last_data = self._last_data, data
        if tick < self._frame_tick(self._next_frame):
            self._held = step
            return
        self._held = None
        self._emit(step)
        frames = 0
        while self._frame_tick(self._next_frame) <= tick:
            self._next_frame += 1
            frames += 1
        if self._video is None:
            self._video = VideoStreamer(
                fps=self._video_fps,
                outbox=self._outbox,
                keep_every_frame=self._keep_every_video_frame,
            )
        # Frames of ticks no one observed (a real-time sim holding) show the last observed scene.
        for _ in range(frames - 1 if last is not None else 0):
            self._video.record({"data": last})
        self._video.record({"data": data})

    def record_images(self, images: Mapping[str, bytes], *, tick: int) -> None:
        """PNG images the agent was shown at ``tick``, by name, as one observation step."""
        self.flush_observation()
        self._emit(
            ObservationStep(
                t=self.time(tick),
                images={
                    name: ImageContent(
                        type="image", data=base64.b64encode(png).decode(), mimeType="image/png"
                    )
                    for name, png in images.items()
                },
            )
        )

    def flush_observation(self) -> None:
        """Emit the newest tick's state when its video frame was skipped."""
        if self._held is not None:
            step, self._held = self._held, None
            self._emit(step)

    def _frame_tick(self, frame: int) -> int:
        """The tick nearest the time video frame ``frame`` shows."""
        return (2 * frame * self._fps + self._video_fps) // (2 * self._video_fps)

    def flush(self) -> None:
        """Close the video's fragments, so every frame so far can be played."""
        if self._video is not None:
            self._video.flush()

    def record_action(
        self,
        name: str,
        *,
        rows: Any = (),
        names: list[str] | None = None,
        status: RequestStatus | None = None,
        reason: str | None = None,
        started_at: datetime | None = None,
        ended: tuple[int, datetime] | None = None,
    ) -> dict[str, int]:
        """Record one request: the video it played since the last one, the ``[T, A]`` action
        ``rows`` it played, how it ended, and when it ran. A request recorded after it stopped
        playing passes ``ended``, its video end and wall time then. Returns that video as
        ``{"t0", "t1", "fps"}``."""
        t1, ended_at = ended or (self.video_end(), datetime.now(UTC))
        t0, self._cut = self._cut, t1
        played = to_numpy(rows).astype(float)
        self._emit(
            ActionStep(
                name=name,
                t0=t0,
                t1=self._cut,
                status=status,
                reason=reason,
                chunk=np.atleast_2d(played).tolist() if played.size else [],
                names=names or [],
                started_at=started_at.isoformat() if started_at else None,
                ended_at=ended_at.isoformat() if started_at else None,
            )
        )
        return {"t0": t0, "t1": self._cut, "fps": self._video_fps}

    def add_reward(self, reward: float) -> None:
        """Accumulate per-step reward into this trace's total."""
        self.reward += float(reward)

    def close(self) -> None:
        """Flush the held state and video tails (idempotent)."""
        self.flush_observation()
        if self._video is not None:
            self._video.finalize()
            self._video = None
