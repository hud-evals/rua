"""Calibration of ``YamReach``'s two cameras, for ``CodeControl(cameras=YamCameras(sim))``.

The adapter reads the sim in this process and writes nothing to it. It keeps its own ``MjData``
and renderer on the sim's model. Each call poses that data from the observation's joint state, so
the pose matches the frame the cell holds, and takes the cube's pose from the sim. It renders depth
only when asked, only for ``depth=True``, and never touches the sim's own renderer or data.

It needs ``mujoco``, the ``yam`` extra, and so is not imported by ``rua.environment.code``.
"""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np

from rua.embodiments.yam import ARM_JOINTS, STATE_KEY

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from rua.embodiments.yam_sim import YamReach

FRAME = "base"
CAMERAS = ("front", "wrist")


class YamCameras:
    """``K``, ``pose`` and, with ``depth``, sensor depth of each ``YamReach`` camera.

    ``sim`` is the ``YamReach``, or a function that returns it, for a sim built after the control.
    ``K`` is a pinhole's from the camera's field of view, with pixel centres at integers. ``pose``
    is optical camera to ``base``, which is the sim's world frame. ``depth`` is z-depth in metres,
    NaN where no surface is hit.
    """

    def __init__(self, sim: YamReach | Callable[[], YamReach], *, depth: bool = False) -> None:
        self._sim = sim
        self._depth = depth
        self._lock = threading.Lock()
        self._data: mujoco.MjData | None = None
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    def __call__(self, data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        with self._lock:
            sim = self._sim() if callable(self._sim) else self._sim
            model = sim._model  # noqa: SLF001
            posed = self._pose_scene(sim, data)
            found: dict[str, dict[str, Any]] = {}
            for name in CAMERAS:
                camera = model.camera(name).id
                image = np.asarray(data[f"observation/{name}"])
                height, width = image.shape[:2]
                fields: dict[str, Any] = {
                    "K": _pinhole(float(model.cam_fovy[camera]), height, width),
                    "pose": _optical_pose(posed.cam_xpos[camera], posed.cam_xmat[camera]),
                    "frame": FRAME,
                }
                if self._depth:
                    fields["depth"] = self._render_depth(model, posed, name, height, width)
                    fields["depth_source"] = "sensor"
                found[name] = fields
            return found

    def _pose_scene(self, sim: YamReach, data: Mapping[str, Any]) -> mujoco.MjData:
        model = sim._model  # noqa: SLF001
        if self._data is None or self._data.model is not model:
            self._data = mujoco.MjData(model)
        posed = self._data
        state = np.asarray(data[STATE_KEY], dtype=np.float64).reshape(-1)
        posed.qpos[:] = sim._data.qpos  # noqa: SLF001
        posed.qpos[:ARM_JOINTS] = state[:ARM_JOINTS]
        posed.qpos[ARM_JOINTS] = state[ARM_JOINTS]
        posed.qpos[ARM_JOINTS + 1] = -state[ARM_JOINTS]
        mujoco.mj_forward(model, posed)
        return posed

    def _render_depth(
        self, model: mujoco.MjModel, posed: mujoco.MjData, name: str, height: int, width: int
    ) -> NDArray[np.float32]:
        renderer = self._renderers.get((height, width))
        if renderer is None:
            renderer = self._renderers[height, width] = mujoco.Renderer(model, height, width)
        renderer.update_scene(posed, camera=name)
        renderer.enable_depth_rendering()
        try:
            metres = renderer.render()
        finally:
            renderer.disable_depth_rendering()
        far = model.vis.map.zfar * model.stat.extent
        return np.where(metres >= far * 0.999, np.nan, metres).astype(np.float32)

    def close(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()


def _pinhole(fovy_deg: float, height: int, width: int) -> NDArray[np.float64]:
    focal = (height / 2) / math.tan(math.radians(fovy_deg) / 2)
    return np.array(
        [[focal, 0.0, (width - 1) / 2], [0.0, focal, (height - 1) / 2], [0.0, 0.0, 1.0]]
    )


def _optical_pose(
    position: NDArray[np.float64], matrix: NDArray[np.float64]
) -> NDArray[np.float64]:
    """MuJoCo's camera frame looks down -z with y up; the optical frame looks down +z, y down."""
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(matrix).reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    pose[:3, 3] = position
    return pose
