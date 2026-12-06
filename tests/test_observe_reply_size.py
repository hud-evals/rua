"""A RoboDojo-sized reply (three 640x480 cameras, five observed snapshots) fits in one reply.

RoboDojo renders its head and wrist cameras at 640x480. The frames are synthetic scenes of
smooth shading, discs and a little sensor noise, tuned so three PNGs come to about 700 KiB of
base64, as a RoboDojo reply's did.
"""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from rua.direct.frames import Frame
from rua.direct.reply import REPLY_IMAGE_BUDGET, SNAPSHOT_SCALES, Outcome, render

from .cube_sim import cube_embodiment

OLD_BUDGET = 768 * 1024
CAMERAS = ("head", "left_wrist", "right_wrist")
SPEC = cube_embodiment().spec()
MEASURED = {part.name: np.zeros(len(part.dims)) for part in SPEC.parts}
RATE = 15.0


def scene(seed: int, sigma: float = 0.15) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:480, 0:640]
    shade = np.stack(
        [
            60 + 100 * x / 640,
            80 + 90 * y / 480,
            120 + 40 * np.sin(x / 37 + seed) * np.cos(y / 53),
        ],
        axis=-1,
    )
    for _ in range(12):
        cx, cy, radius = rng.integers(0, 640), rng.integers(0, 480), rng.integers(15, 70)
        shade[(x - cx) ** 2 + (y - cy) ** 2 < radius**2] = rng.integers(0, 255, 3)
    shade += rng.normal(0, sigma, shade.shape)
    return np.clip(shade, 0, 255).astype(np.uint8)


def snapshot(tick: int, sigma: float = 0.15) -> list[Frame]:
    return [
        Frame(camera, (tick - 75) / RATE, scene(tick * 3 + i, sigma), call_s=tick / RATE)
        for i, camera in enumerate(CAMERAS)
    ]


def now(sigma: float = 0.15) -> list[Frame]:
    return [Frame(camera, 0.0, scene(900 + i, sigma)) for i, camera in enumerate(CAMERAS)]


def png_bytes(frames: list[Frame]) -> int:
    total = 0
    for frame in frames:
        buffer = io.BytesIO()
        Image.fromarray(frame.pixels).save(buffer, format="PNG")
        total += len(base64.b64encode(buffer.getvalue()))
    return total


def image_bytes(content: list) -> int:
    return sum(len(block.data) for block in content if block.type == "image")


def reply(snapshots: list[list[Frame]], frames: list[Frame]) -> tuple[dict, list]:
    content = render(
        Outcome("completed", 75, 5.0), MEASURED, {}, frames, SPEC, snapshots, rotation="euler"
    )
    return json.loads(content[0].text), content


def test_five_snapshots_of_three_robodojo_cameras_fit_in_one_reply_as_full_size_jpeg():
    frames, snapshots = now(), [snapshot(tick) for tick in (15, 30, 45, 60, 70)]

    body, content = reply(snapshots, frames)

    pngs = png_bytes(frames) + sum(png_bytes(s) for s in snapshots)
    sent = image_bytes(content)
    total = sum(len(block.model_dump_json()) for block in content)
    assert pngs > OLD_BUDGET
    assert body["status"] == "completed"
    assert [b.mime_type for b in content if b.type == "image"].count("image/jpeg") == 15
    assert not any("scaled to" in b.text for b in content if b.type == "text")
    assert sent <= REPLY_IMAGE_BUDGET
    assert total <= REPLY_IMAGE_BUDGET + 16 * 1024
    assert sent < pngs / 2


def test_frames_that_do_not_fit_at_full_size_are_scaled_down_together_and_say_so():
    frames = now()
    snapshots = [snapshot(tick, sigma=60.0) for tick in (15, 30, 45, 60, 70)]

    body, content = reply(snapshots, frames)

    assert body["status"] == "completed"
    assert image_bytes(content) <= REPLY_IMAGE_BUDGET
    scaled = [b.text for b in content if b.type == "text" and "scaled to" in b.text]
    assert len(scaled) == 15
    assert len({text.split("scaled to ")[1] for text in scaled}) == 1


def test_snapshots_that_fit_at_no_scale_fail_the_call_and_none_are_sent():
    frames = [Frame("head", 0.0, scene(1, sigma=70.0))] * 3
    snapshots = [snapshot(tick, sigma=90.0) for tick in (15, 30, 45, 60, 70)]
    assert png_bytes(frames) > REPLY_IMAGE_BUDGET

    body, content = reply(snapshots, frames)

    assert body["status"] == "observe_failed"
    assert f"{SNAPSHOT_SCALES[-1]:.0%} size, so none are shown" in body["reason"]
    assert [b.mime_type for b in content if b.type == "image"] == ["image/png"] * 3


@pytest.mark.parametrize("sigma", [0.05, 0.15, 0.3])
def test_the_old_budget_dropped_every_snapshot_whatever_the_render_noise(sigma):
    frames = now(sigma)
    assert png_bytes(frames) + png_bytes(snapshot(15, sigma)) > OLD_BUDGET
