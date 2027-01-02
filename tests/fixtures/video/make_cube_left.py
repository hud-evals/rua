"""Regenerate ``cube-left/``: the cube sim's front camera while a cube is pushed left for 2 s.

Run ``uv run python -m tests.fixtures.video.make_cube_left``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rua.direct import look_at_pose
from rua.telemetry.video import SegmentEncoder
from tests.cube_sim import CUBE_HALF, FRONT_EYE, FRONT_TARGET, HAND_HOME, render

FPS = 15
FRAMES = 2 * FPS + 1
OUT = Path(__file__).parent / "cube-left"


def main() -> None:
    OUT.mkdir(exist_ok=True)

    def write(number: int, data: bytes, *_: int) -> None:
        (OUT / ("init.mp4" if number == 0 else f"fragment-{number}.m4s")).write_bytes(data)

    encoder = SegmentEncoder("front", write, fps=FPS, keep_every_frame=True)
    pose = look_at_pose(FRONT_EYE, FRONT_TARGET)
    for frame in range(FRAMES):
        cube = np.array([0.35, -0.16 * frame / (FRAMES - 1), CUBE_HALF])
        encoder.submit(render("front", pose, cube, HAND_HOME, (48, 64))[0])
        if frame == FPS - 1:
            encoder.cut()
    encoder.finalize()


if __name__ == "__main__":
    main()
