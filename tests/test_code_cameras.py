"""Camera calibration for Code Control: what ``robot.observe()`` fills, checked on the YAM sim."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from rua.embodiments.yam_sim import CUBE_HALF
from rua.environment.code.cameras import observed_cameras

from .code_rig import CodeWorld, cell, code_env, replies

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from numpy.typing import NDArray

pytestmark = pytest.mark.yam

HOVER = [
    {"t": 2.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, "roll": 180, "pitch": 0, "yaw": 0}},
]
SAVE = (
    "import json\n"
    "o = robot.observe()\n"
    "out = {}\n"
    "for name, cam in o.cameras.items():\n"
    "    np.save(name + '.npy', cam.rgb)\n"
    "    out[name] = {'K': None if cam.K is None else cam.K.tolist(),"
    " 'pose': None if cam.pose is None else cam.pose.tolist(), 'frame': cam.frame,"
    " 'depth': None if cam.depth is None else list(cam.depth.shape),"
    " 'depth_source': cam.depth_source}\n"
    "print(json.dumps(out))\n"
)
CUBE_PIXELS = (
    "r, g = IMG.rgb[:, :, 0].astype(int), IMG.rgb[:, :, 1].astype(int)\n"
    "ys, xs = np.nonzero((r > 90) & (r > 2 * g))\n"
)


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


def cube_of(world: CodeWorld) -> NDArray[np.float64]:
    assert world.env is not None
    return np.array(world.env._info()["privileged"]["cube_pos"], dtype=np.float64)  # noqa: SLF001


def corners(centre: NDArray[np.float64]) -> NDArray[np.float64]:
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return centre + CUBE_HALF * signs


def project(
    K: NDArray[np.float64], pose: NDArray[np.float64], points: NDArray[np.float64]
) -> NDArray[np.float64]:
    homogeneous = np.column_stack([points, np.ones(len(points))])
    seen = (np.linalg.inv(pose) @ homogeneous.T)[:3]
    assert (seen[2] > 0).all(), "the cube is behind the camera"
    pixels = K @ seen
    return (pixels[:2] / pixels[2]).T


def red_box(image: NDArray[np.uint8]) -> tuple[float, float, float, float]:
    """Left, top, right and bottom of the cube's pixels, whose edges lie at pixel boundaries."""
    r, g, b = (image[:, :, i].astype(int) for i in range(3))
    rows, cols = np.nonzero((r > 90) & (r > 2 * g) & (r > 2 * b))
    assert len(rows) > 20, "the cube is not in the image"
    return cols.min() - 0.5, rows.min() - 0.5, cols.max() + 0.5, rows.max() + 0.5


def check_lands_on_cube(
    saw: dict[str, Any], image: NDArray[np.uint8], cube: NDArray[np.float64], pixels: float
) -> None:
    box = red_box(image)
    K, pose = np.array(saw["K"]), np.array(saw["pose"])
    seen = project(K, pose, corners(cube))
    centre = project(K, pose, cube[None])[0]
    assert centre == pytest.approx([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2], abs=pixels)
    assert (*seen.min(axis=0), *seen.max(axis=0)) == pytest.approx(box, abs=pixels)


async def test_the_cube_projects_onto_its_pixels_in_both_cameras_after_the_arm_moves(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, calibrated=True) as run:
        agent, _ = await run(cell(SAVE), cell(f"robot.move({HOVER!r})"), cell(SAVE))
        cube = cube_of(world)

    first, last = (json.loads(replies(agent)[i].text) for i in (0, 2))
    folder = tmp_path / "workspaces" / "episode-001"
    assert last["wrist"]["pose"] != first["wrist"]["pose"]
    assert last["front"]["pose"] == first["front"]["pose"]
    assert {c["frame"] for c in (*first.values(), *last.values())} == {"base"}
    check_lands_on_cube(last["front"], np.load(folder / "front.npy"), cube, 2.0)
    check_lands_on_cube(last["wrist"], np.load(folder / "wrist.npy"), cube, 2.0)


async def test_the_front_camera_projects_the_cube_before_any_move(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, calibrated=True) as run:
        agent, _ = await run(cell(SAVE))
        cube = cube_of(world)

    saw = json.loads(replies(agent)[0].text)
    folder = tmp_path / "workspaces" / "episode-001"
    check_lands_on_cube(saw["front"], np.load(folder / "front.npy"), cube, 2.0)


async def test_an_env_with_no_calibration_gives_none_for_each_field(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell(SAVE))

    none = {"K": None, "pose": None, "frame": None, "depth": None, "depth_source": None}
    assert json.loads(replies(agent)[0].text) == {"front": none, "wrist": none}


async def test_calibration_without_depth_leaves_depth_none(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, calibrated=True) as run:
        agent, _ = await run(cell(SAVE))

    for camera in json.loads(replies(agent)[0].text).values():
        assert (camera["depth"], camera["depth_source"]) == (None, None)
        assert camera["K"] is not None


async def test_sensor_depth_is_the_distance_along_the_cameras_axis(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = (
        "import json\n"
        "f = robot.observe().cameras['front']\n"
        + CUBE_PIXELS.replace("IMG", "f")
        + "u, v = int(xs.mean().round()), int(ys.mean().round())\n"
        "z = float(f.depth[v, u])\n"
        "world = f.pose @ np.append(np.linalg.inv(f.K) @ [u, v, 1.0] * z, 1.0)\n"
        "print(json.dumps({'world': world[:3].tolist(), 'dtype': str(f.depth.dtype),"
        " 'source': f.depth_source, 'nan': int(np.isnan(f.depth).sum()),"
        " 'shape': list(f.depth.shape)}))\n"
    )
    async with code_env(world, tmp_path, depth=True) as run:
        agent, _ = await run(cell(code))
        cube = cube_of(world)

    seen = json.loads(replies(agent)[0].text)
    assert (seen["dtype"], seen["source"], seen["shape"]) == ("float32", "sensor", [256, 256])
    assert seen["nan"] > 0
    # The surface under the cube's mean pixel is a face, a half-edge from the centre at most.
    assert np.linalg.norm(np.array(seen["world"]) - cube) < 2 * CUBE_HALF


async def test_the_manual_pixel_recipe_finds_the_cube_on_the_wrist_camera(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = (
        "import json\n"
        "c = robot.observe().cameras['wrist']\n"
        + CUBE_PIXELS.replace("IMG", "c")
        + "u, v = int(xs.mean().round()), int(ys.mean().round())\n"
        "ray = np.linalg.inv(c.K) @ [u, v, 1.0]\n"
        "world = c.pose @ np.append(ray * c.depth[v, u], 1.0)\n"
        "print(json.dumps(world[:3].tolist()))\n"
    )
    async with code_env(world, tmp_path, depth=True) as run:
        agent, _ = await run(cell(f"robot.move({HOVER!r})"), cell(code))
        cube = cube_of(world)

    assert np.linalg.norm(np.array(json.loads(replies(agent)[1].text)) - cube) < 2 * CUBE_HALF


@pytest.mark.parametrize("cube_xy", [[0.30, -0.08], [0.38, 0.06], [0.33, 0.10]])
async def test_a_cell_locates_the_cube_from_the_front_camera_at_other_positions(
    world: CodeWorld, tmp_path: Path, cube_xy: list[float]
) -> None:
    code = (
        "import json\n"
        "f = robot.observe().cameras['front']\n"
        + CUBE_PIXELS.replace("IMG", "f")
        + "u, v = xs.mean(), ys.mean()\n"
        "z = np.nanmedian(f.depth[ys, xs])\n"
        "world = f.pose @ np.append(np.linalg.inv(f.K) @ [u, v, 1.0] * z, 1.0)\n"
        "print(json.dumps(world[:3].tolist()))\n"
    )
    async with code_env(world, tmp_path, depth=True) as run:
        agent, _ = await run(cell(code), cube_xy=cube_xy)
        cube = cube_of(world)

    found = np.array(json.loads(replies(agent)[0].text))
    assert found[:2] == pytest.approx(cube[:2], abs=0.02)


def world_state(world: CodeWorld) -> tuple[NDArray[np.float64], NDArray[np.uint8]]:
    assert world.env is not None
    return np.array(world.env._data.qpos), np.array(world.env.frames[-1])  # noqa: SLF001


async def test_asking_for_calibration_and_depth_leaves_the_sim_exactly_as_it_was(
    tmp_path: Path,
) -> None:
    cells = (
        cell(SAVE),
        cell(f"robot.move({HOVER!r})"),
        cell(SAVE),
        cell("robot.move([{'t': 1.0, 'arm': {'z': 0.1}}])"),
    )
    plain, asked = CodeWorld(), CodeWorld()
    (tmp_path / "plain").mkdir()
    (tmp_path / "asked").mkdir()
    async with code_env(plain, tmp_path / "plain") as run:
        await run(*cells)
        before = world_state(plain)
    async with code_env(asked, tmp_path / "asked", depth=True) as run:
        await run(*cells)
        after = world_state(asked)

    assert len(plain.actions) == len(asked.actions)
    assert len(plain.actions) > 30
    np.testing.assert_array_equal(np.array(plain.actions), np.array(asked.actions))
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])


def test_a_source_with_no_cameras_calibrates_none() -> None:
    images = {"front": np.zeros((4, 6, 3), dtype=np.uint8)}

    assert observed_cameras(None, images, {}) == {
        "front": {
            "rgb": images["front"],
            "depth": None,
            "depth_source": None,
            "K": None,
            "pose": None,
            "frame": None,
        }
    }


EYE = np.eye(4).tolist()
K = [[2.0, 0, 3], [0, 2.0, 2], [0, 0, 1]]
SCALED = [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"K": [[1, 0], [0, 1]]}, "K must be 3 by 3"),
        ({"K": [[0, 0, 1], [0, 1, 1], [0, 0, 1]]}, "positive focal lengths"),
        ({"pose": EYE}, "needs a frame"),
        ({"pose": [[1, 0, 0, 0]] * 4, "frame": "base"}, "rigid"),
        ({"pose": SCALED, "frame": "base"}, "rigid"),
        ({"depth": np.ones((4, 6))}, "needs a depth_source"),
        ({"depth": np.ones((5, 6)), "depth_source": "sensor"}, "depth is"),
        ({"depth": np.ones((4, 6)), "depth_source": "guess"}, "needs a depth_source"),
        ({"focal": 3}, "unknown fields"),
    ],
)
def test_a_malformed_calibration_is_refused_and_names_the_camera(
    given: dict[str, Any], message: str
) -> None:
    def source(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        return {"front": given}

    with pytest.raises(ValueError, match=message) as error:
        observed_cameras(source, {"front": np.zeros((4, 6, 3), dtype=np.uint8)}, {})
    assert "camera 'front'" in str(error.value)


def test_a_source_that_names_a_camera_the_robot_lacks_is_refused() -> None:
    with pytest.raises(ValueError, match=r"does not have: \['side'\]"):
        observed_cameras(lambda _: {"side": {}}, {"front": np.zeros((4, 6, 3), np.uint8)}, {})


def test_a_good_calibration_passes_through_as_arrays() -> None:
    depth = np.full((4, 6, 1), 2.0)
    fields = observed_cameras(
        lambda _: {
            "front": {
                "K": K,
                "pose": EYE,
                "frame": "base",
                "depth": depth,
                "depth_source": "sensor",
            }
        },
        {"front": np.zeros((4, 6, 3), np.uint8)},
        {},
    )["front"]

    assert fields["K"].shape == (3, 3)
    assert fields["pose"].shape == (4, 4)
    assert fields["depth"].shape == (4, 6)
    assert fields["depth"].dtype == np.float32
    assert (fields["frame"], fields["depth_source"]) == ("base", "sensor")


async def test_a_source_that_fails_makes_observe_raise_with_the_reason(
    world: CodeWorld, tmp_path: Path
) -> None:
    def broken(data: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        return {"front": {"K": [[1, 2]]}}

    code = "try:\n    robot.observe()\nexcept robot.MoveError as e:\n    print(e.reason)\n"
    async with code_env(world, tmp_path, cameras=broken) as run:
        agent, _ = await run(cell(code))

    assert "camera 'front': K must be 3 by 3" in replies(agent)[0].text


async def test_the_workspace_manual_teaches_the_pixel_to_world_recipe(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("open('MANUAL.md').read()"))

    manual = replies(agent)[0].text
    assert "## Cameras: pixels to world points" in manual
    assert "np.linalg.inv(cam.K)" in manual
