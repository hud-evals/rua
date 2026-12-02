"""Camera calibration for ``robot.observe()``, supplied to ``CodeControl`` from its own side.

``CodeControl(embodiment, cameras=source)`` takes a ``source``: a callable that gets one
observation's arrays by feature name and returns, for each camera it can calibrate, the fields of
the kernel's ``Camera`` that it knows. A camera named by its name in the contract (``front`` for
``observation/front``). Nothing in the robot's contract or in direct control carries calibration,
so an env that serves direct control alone is unchanged.

The fields, all optional:

- ``K``: the 3 by 3 pinhole intrinsics in pixels, row 0 at the top of the image.
- ``pose``: the 4 by 4 matrix from the camera's frame to ``frame``, for the observation it is
  given. The camera's frame is the optical one: x right, y down, z forward.
- ``frame``: the name of that frame. Required with ``pose``.
- ``depth``: the height by width z-depth in metres, NaN where nothing was hit, and
  ``depth_source``, ``"sensor"`` or ``"learned"``. Required together.

A source computes its fields only when ``robot.observe()`` calls it, so a depth image is rendered
only when a cell asks for an observation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

# One observation's arrays by feature name, to each camera's calibrated fields by camera name.
CameraSource = Callable[[Mapping[str, Any]], Mapping[str, Mapping[str, Any]]]

FIELDS = ("K", "pose", "frame", "depth", "depth_source")
SOURCES = ("sensor", "learned")
_ORTHONORMAL = 1e-3


def observed_cameras(
    source: CameraSource | None,
    cameras: Mapping[str, Any],
    data: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """The ``Camera`` fields of each camera in ``cameras`` (its image by name) for ``data``.

    A field the source does not give is ``None``. A source that names a camera the robot does
    not have, a field that is not one of ``FIELDS``, or a value that is not what the field says
    raises ``ValueError``.
    """
    given = {} if source is None else source(data)
    if unknown := sorted(set(given) - set(cameras)):
        raise ValueError(f"the camera source names cameras the robot does not have: {unknown}")
    return {
        name: _fields(name, np.asarray(rgb), given.get(name, {})) for name, rgb in cameras.items()
    }


def _fields(name: str, rgb: np.ndarray, given: Mapping[str, Any]) -> dict[str, Any]:
    try:
        if bad := sorted(set(given) - set(FIELDS)):
            raise ValueError(f"unknown fields {bad}, a camera has {list(FIELDS)}")
        fields: dict[str, Any] = {"rgb": rgb, **dict.fromkeys(FIELDS)}
        if given.get("K") is not None:
            fields["K"] = _intrinsics(given["K"])
        if given.get("pose") is not None:
            if not isinstance(given.get("frame"), str) or not given["frame"]:
                raise ValueError("a pose needs a frame, the name of the frame it maps into")
            fields["pose"], fields["frame"] = _pose(given["pose"]), given["frame"]
        if given.get("depth") is not None:
            if given.get("depth_source") not in SOURCES:
                raise ValueError(f"a depth needs a depth_source, one of {SOURCES}")
            fields["depth"] = _depth(given["depth"], rgb)
            fields["depth_source"] = given["depth_source"]
    except (TypeError, ValueError) as error:
        raise ValueError(f"camera {name!r}: {error}") from error
    return fields


def _intrinsics(value: Any) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"K must be 3 by 3, not {matrix.shape}")
    if not (matrix[0, 0] > 0 and matrix[1, 1] > 0) or list(matrix[2]) != [0.0, 0.0, 1.0]:
        raise ValueError("K must have positive focal lengths and a last row of 0 0 1")
    return matrix


def _pose(value: Any) -> np.ndarray:
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (4, 4):
        raise ValueError(f"pose must be 4 by 4, not {matrix.shape}")
    rotation = matrix[:3, :3]
    if (
        not np.all(np.isfinite(matrix))
        or list(matrix[3]) != [0.0, 0.0, 0.0, 1.0]
        or np.abs(rotation @ rotation.T - np.eye(3)).max() > _ORTHONORMAL
        or np.linalg.det(rotation) < 0
    ):
        raise ValueError("pose is not a rigid transform")
    return matrix


def _depth(value: Any, rgb: np.ndarray) -> np.ndarray:
    depth = np.asarray(value, dtype=np.float32)
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[:, :, 0]
    if depth.shape != rgb.shape[:2]:
        raise ValueError(f"depth is {depth.shape}, the image {rgb.shape[:2]}")
    return depth
