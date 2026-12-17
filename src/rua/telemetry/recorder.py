"""Robot trace recording: numeric state, per-camera H.264 video, and each request's action rows."""

from __future__ import annotations

import base64
import logging
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np
from hud.telemetry.context import get_current_trace_id
from hud.types import ImageContent, PromptMessage, Step, TextContent

from rua.telemetry.steps import InferenceStep, ObservationStep, RequestStatus, StateFeature

from .video import VideoStreamer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hud import Run
    from numpy.typing import NDArray

logger = logging.getLogger(__name__)


def _iso(at: datetime) -> str:
    return at.isoformat().replace("+00:00", "Z")


def to_numpy(x: Any) -> NDArray[Any]:
    """Coerce a torch tensor / array / scalar to a numpy array (no torch dependency)."""
    if hasattr(x, "detach"):  # torch.Tensor
        x = x.detach().cpu().numpy()
    return np.asarray(x)


class TraceRecorder:
    """Streams one trace's robot telemetry; lifecycle stays with the caller.

    Construct with ``trace_id`` (spans emitted explicitly — any thread, no
    ambient context) or ``run`` (steps recorded through it, so they also land
    on ``run.trace``). ``obs_space`` labels observations from the env contract;
    ``state_names``/``action_names`` are the contract-free fallback labels.
    ``sim_clock`` stamps each observation at ``tick / fps`` after the first, so the
    viewer's clock follows the video even when the sim idles between ticks.
    ``keep_every_video_frame`` makes ``record_observation`` wait for the encoder instead of
    dropping frames. ``video_fps`` encodes the video at that frame rate, below ``fps``, and records
    one state span per video frame, both from the tick nearest the frame's time, so video time
    stays sim time and each segment's ``fps`` still counts ticks. The newest tick between two
    frames is held and emitted by ``flush_observation`` and ``close``, so a request's last tick
    always has its state.
    """

    def __init__(
        self,
        *,
        trace_id: str | None = None,
        run: Run | None = None,
        fps: int = 10,
        prompt: str | None = None,
        obs_space: dict[str, Any] | None = None,
        action_names: list[str] | None = None,
        state_names: dict[str, list[str]] | None = None,
        sim_clock: bool = False,
        keep_every_video_frame: bool = False,
        video_fps: int | None = None,
    ) -> None:
        assert trace_id or run, "TraceRecorder needs a trace_id or a run"
        self._run = run
        # Video encodes on a background thread without the trace context, so resolve the id now.
        self.trace_id = trace_id or (run.trace.trace_id if run else None) or get_current_trace_id()
        self._fps = fps
        self._obs_space = obs_space
        self._action_names = action_names or []
        self._state_names = state_names or {}
        self._sim_clock = sim_clock
        self._clock_start: datetime | None = None
        self._keep_every_video_frame = keep_every_video_frame
        self._video_fps = fps if video_fps is None else min(video_fps, fps)
        if self._video_fps < 1:
            raise ValueError(f"video_fps must be at least 1, got {video_fps}")
        self._next_frame = 0
        self._held: ObservationStep | None = None
        self._last_data: dict[str, Any] | None = None  # the latest observation's data
        self.reward = 0.0
        self._video: VideoStreamer | None = None  # lazy, one per trace
        # A Run records its own prompt step, so only the bare-trace path emits one.
        if prompt and run is None:
            self._emit(
                Step(
                    source="user",
                    messages=[
                        PromptMessage(role="user", content=TextContent(type="text", text=prompt))
                    ],
                )
            )

    def _emit(self, step: Step) -> None:
        if self._run is not None:
            self._run.record(step)
        else:
            step.emit(trace_id=self.trace_id)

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
            step = ObservationStep.from_obs({"data": data}, tick=tick, obs_space=self._obs_space)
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
            step = ObservationStep(tick=tick, state=state)
        step.state.update(measured or {})
        if self._sim_clock:
            self._clock_start = self._clock_start or datetime.now(UTC)
            at = self._clock_start + timedelta(seconds=tick / self._fps)
            step.started_at = step.ended_at = _iso(at)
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
                tick_rate=self._fps,
                trace_id=self.trace_id,
                keep_every_frame=self._keep_every_video_frame,
            )
        # Frames of ticks no one observed (a real-time sim holding) show the last observed scene.
        for _ in range(frames - 1 if last is not None else 0):
            self._video.record({"data": last})
        self._video.record({"data": data})

    def record_images(self, images: Mapping[str, bytes], *, tick: int) -> None:
        """PNG images the agent was shown at ``tick``, by name, as one observation step."""
        step = ObservationStep(
            tick=tick,
            images={
                name: ImageContent(
                    type="image", data=base64.b64encode(png).decode(), mimeType="image/png"
                )
                for name, png in images.items()
            },
        )
        if self._sim_clock:
            self._clock_start = self._clock_start or datetime.now(UTC)
            at = self._clock_start + timedelta(seconds=tick / self._fps)
            step.started_at = step.ended_at = _iso(at)
        self.flush_observation()
        self._emit(step)

    def flush_observation(self) -> None:
        """Emit the newest tick's state when its video frame was skipped."""
        if self._held is not None:
            step, self._held = self._held, None
            self._emit(step)

    def _frame_tick(self, frame: int) -> int:
        """The tick nearest the time video frame ``frame`` shows."""
        return (2 * frame * self._fps + self._video_fps) // (2 * self._video_fps)

    def record_inference(
        self,
        chunk: Any,
        *,
        tick: int,
        status: RequestStatus | None = None,
        reason: str | None = None,
        played: int | None = None,
        started_at: datetime | None = None,
    ) -> None:
        """Record one request's ``[T, A]`` action rows; a single action is a length-1 chunk.

        A direct-control request passes how it ended, and ``started_at`` so the step spans the
        request; a refused or vetoed one has no rows.
        """
        rows = to_numpy(chunk).astype(float)
        rows = rows.reshape(0, 0) if rows.size == 0 else np.atleast_2d(rows)
        self._emit(
            InferenceStep(
                tick=tick,
                chunk=rows.tolist(),
                chunk_length=len(rows),
                names=self._action_names,
                status=status,
                reason=reason,
                played=played,
                started_at=_iso(started_at) if started_at else None,
                ended_at=_iso(datetime.now(UTC)) if started_at else None,
            )
        )

    def add_reward(self, reward: float) -> None:
        """Accumulate per-step reward into this trace's total."""
        self.reward += float(reward)

    def close(self) -> None:
        """Flush the held state and video tails (idempotent)."""
        self.flush_observation()
        if self._video is not None:
            self._video.finalize()
            self._video = None
