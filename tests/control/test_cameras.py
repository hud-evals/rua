from __future__ import annotations

import numpy as np
import pytest

from rua.environment.control import describe_cameras, look_at_pose


def rgb(camera: object) -> dict[str, object]:
    return {"role": "observation", "type": "rgb", "camera": camera}


def test_a_fixed_camera_is_placed_and_aimed_in_words_and_a_mounted_one_moves():
    text = describe_cameras(
        {
            "observation/front": rgb(
                {"mount": "world", "pose": look_at_pose([0.9, 0.0, 0.5], [0.3, 0.0, 0.0]).tolist()}
            ),
            "observation/state": {"role": "observation", "names": ["q"]},
            "observation/left_wrist": rgb({"mount": "left wrist"}),
        }
    )

    assert text == (
        "Cameras: `front` is fixed in the world, about 0.90 m in front of the base and 0.50 m "
        "above it, looking back toward the base, 40 degrees down. `left_wrist` moves with the "
        "left wrist."
    )


def test_a_camera_overhead_looks_straight_down():
    pose = look_at_pose([0.4, 0.3, 1.2], [0.4, 0.3, 0.0])

    text = describe_cameras({"top": rgb({"mount": "world", "pose": pose.tolist()})})

    assert text == (
        "Cameras: `top` is fixed in the world, about 0.40 m in front of the base, 0.30 m to its "
        "left and 1.20 m above it, looking straight down."
    )


def test_a_description_replaces_the_derived_words_and_a_bare_world_mount_is_only_fixed():
    text = describe_cameras(
        {
            "observation/head": rgb({"description": "is fixed above and behind the arms."}),
            "observation/side": rgb({"mount": "world"}),
            "observation/plain": {"role": "observation", "type": "rgb"},
        }
    )

    assert text == (
        "Cameras: `head` is fixed above and behind the arms. `side` is fixed in the world."
    )


def test_a_contract_without_camera_fields_adds_no_text():
    assert describe_cameras({"observation/front": {"role": "observation", "type": "rgb"}}) == ""


@pytest.mark.parametrize(
    ("camera", "message"),
    [
        ({"mount": "world", "fov": 60}, "unknown fields"),
        ({}, "needs a mount"),
        ({"mount": "wrist", "pose": np.eye(4).tolist()}, "pose is for a 'world' camera"),
        ({"mount": "world", "pose": [[1, 0], [0, 1]]}, "4 by 4"),
        ({"mount": "world", "pose": (2 * np.eye(4)).tolist()}, "rigid"),
        ("front", "must be an object"),
    ],
)
def test_a_bad_camera_field_names_the_feature(camera: object, message: str):
    with pytest.raises(ValueError, match=rf"'observation/front': camera .*{message}"):
        describe_cameras({"observation/front": rgb(camera)})
