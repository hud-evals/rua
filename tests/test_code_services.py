"""Model service helpers of Code Control against a stub service: ``segment``, ``track`` and
learned depth. A helper is present exactly when its service is configured."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
from hud.capabilities.ssh import SSHClient

from rua.code import REQUESTS, CodeControl, manual_text, read_code_settings
from rua.code.services import add_learned_depth
from rua.code.settings import served_services

from .code_rig import CodeWorld, cell, code_env, replies, workspace_file
from .cube_sim import cube_embodiment
from .fake_services import Behaviour, FakeServices, expected_depth
from .test_code_cells import REACH

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from rua.direct import Settings

CAMERA = "name = next(iter(robot.observe().cameras))\ncam = robot.observe().cameras[name]\n"


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


@pytest.fixture
def fake() -> Iterator[FakeServices]:
    with FakeServices() as services:
        yield services


def configured(fake: FakeServices, **fields: object) -> Settings:
    urls = {f"{name}_url": fake.url(name) for name in ("segment", "track", "depth")}
    return read_code_settings({**urls, "service_timeout_s": 5.0, **fields}, {})


def served(settings: Settings) -> set[str]:
    return {name for name, request in REQUESTS.items() if request.enabled(settings)}


def test_with_no_url_no_service_is_served_and_the_manual_does_not_mention_one() -> None:
    settings = read_code_settings({}, {})

    assert served_services(settings) == {}
    assert served(settings) == {"spec", "observe", "move", "preview"}
    manual = manual_text(settings)
    assert "segment" not in manual and "track" not in manual and "Learned depth" not in manual


def test_a_url_turns_a_service_on_and_track_and_depth_also_need_their_setting(
    fake: FakeServices,
) -> None:
    only_urls = configured(fake)
    assert served_services(only_urls) == {"segment": fake.url("segment")}
    assert served(only_urls) == {"spec", "observe", "move", "preview", "segment"}
    assert "`segment(image" in manual_text(only_urls)
    assert "`track(frames" not in manual_text(only_urls)

    everything = configured(fake, track=True, learned_depth=True)
    assert set(served_services(everything)) == {"segment", "track", "depth"}
    manual = manual_text(everything)
    assert "`track(frames" in manual and "## Learned depth" in manual
    assert served(everything) == {"spec", "observe", "move", "preview", "segment", "track"}


def test_services_come_from_rua_cc_variables_and_a_setting_without_its_url_is_refused() -> None:
    settings = read_code_settings(
        {},
        {
            "RUA_CC_SEGMENT_URL": "http://127.0.0.1:9001/segment",
            "RUA_CC_TRACK_URL": "http://127.0.0.1:9002/track",
            "RUA_CC_TRACK": "1",
            "RUA_CC_LEARNED_DEPTH": "0",
            "RUA_CC_SERVICE_TIMEOUT_S": "7.5",
            "RUA_CC_SERVICE_RETRIES": "0",
            "RUA_CP_SEGMENT_URL": "ignored",
        },
    )
    assert served_services(settings) == {
        "segment": "http://127.0.0.1:9001/segment",
        "track": "http://127.0.0.1:9002/track",
    }
    assert (settings["service_timeout_s"], settings["service_retries"]) == (7.5, 0)

    with pytest.raises(ValueError, match="setting 'track' needs 'track_url'"):
        read_code_settings({}, {"RUA_CC_TRACK": "1"})
    with pytest.raises(ValueError, match="setting 'learned_depth' needs 'depth_url'"):
        read_code_settings({}, {"RUA_CC_LEARNED_DEPTH": "1"})
    with pytest.raises(
        ValueError, match=r"setting 'depth_url' must be an http or https URL.*ftp://x"
    ):
        read_code_settings({}, {"RUA_CC_DEPTH_URL": "ftp://x"})
    with pytest.raises(ValueError, match="'service_retries' at least 0"):
        read_code_settings({}, {"RUA_CC_SERVICE_RETRIES": "-1"})


async def test_with_no_url_the_helpers_are_not_in_the_namespace_and_depth_stays_none(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(
                CAMERA + "print('segment' in globals(), 'track' in globals())\n"
                "print(cam.depth, cam.depth_source)\n"
                "print('MANUAL' , 'segment' in open('MANUAL.md').read())"
            )
        )

    assert replies(agent)[0].text == "False False\nNone None\nMANUAL False"


async def test_segment_returns_the_stubs_masks_at_the_cameras_size(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    async with code_env(world, tmp_path, settings=configured(fake)) as run:
        agent, _ = await run(
            cell(
                CAMERA + "found = segment(cam, 'cube')\n"
                "h, w = cam.rgb.shape[:2]\n"
                "print(len(found), found.masks.shape == (1, h, w), found.masks.dtype)\n"
                "ys, xs = np.nonzero(found.masks[0])\n"
                "print(found.boxes[0].tolist() == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],"
                " int(found.masks[0].sum()))\n"
                "print(round(float(found.scores[0]), 2), found.labels,"
                " found.masks[0, h // 2, w // 2])\n"
                "print(len(segment(cam, 'none')), segment(cam, 'none').masks.shape == (0, h, w))\n"
                "print(len(segment(cam, 'pair')))"
            )
        )

    lines = replies(agent)[0].text.splitlines()
    assert lines[0] == "1 True bool"
    assert lines[1] == "True 121"
    assert lines[2] == "0.9 ['cube'] True"
    assert lines[3] == "0 True"
    assert lines[4] == "2"
    sent = fake.requests("segment")[0]
    assert sent["text"] == "cube" and sent["points"] is None and sent["box"] is None
    assert sent["image"]["format"] == "png"


async def test_segment_takes_points_or_a_box_and_names_a_bad_call(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    async with code_env(world, tmp_path, settings=configured(fake)) as run:
        agent, _ = await run(
            cell(
                CAMERA
                + "by_point = segment(cam, points=[[20, 30], [90, 90]], point_labels=[1, 0])\n"
                "by_box = segment(cam, box=[10, 20, 50, 60])\n"
                "print(by_point.boxes.tolist(), by_box.boxes.tolist())\n"
                "for bad in (dict(), dict(text='a', box=[0, 0, 1, 1]), dict(box=[1, 2, 3]),\n"
                "            dict(points=[[1, 2]], point_labels=[2]), dict(text=' ')):\n"
                "    try:\n"
                "        segment(cam, **bad)\n"
                "    except ValueError as exc:\n"
                "        print(exc)"
            )
        )

    assert replies(agent)[0].text.splitlines() == [
        "[[15.0, 25.0, 26.0, 36.0]] [[10.0, 20.0, 50.0, 60.0]]",
        "give exactly one of text, points and box, not none",
        "give exactly one of text, points and box, not ['text', 'box']",
        "box is [x0, y0, x1, y1] in pixels",
        "point_labels has one 1 or 0 per point",
        "text must be a non-empty string",
    ]
    assert fake.count("segment") == 2


async def test_track_follows_points_through_frames(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    settings = configured(fake, track=True)
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            cell(
                CAMERA + "frames = [cam, cam.rgb, cam.rgb]\n"
                "tracked = track(frames, [[10, 20], [30, 40]], query_frame=1)\n"
                "print(tracked.tracks.shape, tracked.visible.shape)\n"
                "print(tracked.tracks[:, 0].tolist(), tracked.visible[:, 0].tolist())"
            ),
            cell("track([cam], [[1, 1]])"),
        )

    first, second = replies(agent)
    assert first.text.splitlines() == [
        "(3, 2, 2) (3, 2)",
        "[[9.0, 20.0], [10.0, 20.0], [11.0, 20.0]] [True, True, False]",
    ]
    assert "ValueError: track needs at least two frames" in second.text
    assert fake.requests("track")[0]["query_frame"] == 1


async def test_learned_depth_fills_a_camera_with_none_and_marks_it_learned(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    async with code_env(world, tmp_path, settings=configured(fake, learned_depth=True)) as run:
        agent, _ = await run(
            cell(
                "obs = robot.observe()\n"
                "for name, cam in obs.cameras.items():\n"
                "    print(name, cam.depth.dtype, cam.depth.shape == cam.rgb.shape[:2], "
                "cam.depth_source, float(cam.depth[0, 0]), round(float(cam.depth[-1, -1]), 3))\n"
                "np.save('depth.npy', next(iter(obs.cameras.values())).depth)\n"
                "len(obs.cameras)"
            ),
            cell("robot.observe()\nlen(robot.observe().cameras)"),
        )
        got = np.load(workspace_file(world, "depth.npy"))

    first, second = replies(agent)
    cameras = int(first.text.splitlines()[-1].removeprefix("Out: "))
    lines = first.text.splitlines()[:-1]
    assert len(lines) == cameras >= 1
    for line in lines:
        assert " float32 True learned 0.5 " in line
    assert np.array_equal(got, expected_depth(*got.shape))
    assert fake.count("depth") == cameras
    assert second.text == f"Out: {cameras}"


async def test_learned_depth_keeps_the_sims_sensor_depth_and_sends_calibration(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    async with code_env(
        world, tmp_path, settings=configured(fake, learned_depth=True), depth=True
    ) as run:
        agent, _ = await run(
            cell(
                "for cam in robot.observe().cameras.values():\n"
                "    print(cam.depth_source, cam.depth.dtype, cam.K is not None)"
            )
        )

    assert fake.count("depth") == 0
    assert set(replies(agent)[0].text.splitlines()) == {"sensor float32 True"}

    (tmp_path / "plain").mkdir()
    async with code_env(
        CodeWorld(),
        tmp_path / "plain",
        settings=configured(fake, learned_depth=True),
        calibrated=True,
    ) as run:
        agent, _ = await run(cell("robot.observe().cameras['front'].depth_source"))

    assert replies(agent)[0].text == "Out: 'learned'"
    sent = fake.requests("depth")
    assert sent and all(np.asarray(item["K"]).shape == (3, 3) for item in sent)


async def test_a_url_with_learned_depth_off_leaves_depth_none_and_asks_nothing(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    async with code_env(world, tmp_path, settings=configured(fake)) as run:
        agent, _ = await run(cell(CAMERA + "print(cam.depth, cam.depth_source)"))

    assert replies(agent)[0].text == "None None"
    assert fake.count("depth") == 0


async def test_a_new_frame_asks_again_and_a_new_episode_forgets(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    settings = configured(fake, learned_depth=True)
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(cell("n = len(robot.observe().cameras)\nrobot.observe()\nn"))
        once = fake.count("depth")
        assert replies(agent)[0].text == f"Out: {once}"
        await run(cell("robot.observe()"))
        assert fake.count("depth") == 2 * once
        agent, _ = await run(cell(f"robot.observe()\nrobot.move({REACH!r})\nrobot.observe()"))
    assert replies(agent)[0].body["steps"] > 0
    assert fake.count("depth") > 3 * once


async def test_sensor_depth_is_never_overwritten(fake: FakeServices) -> None:
    control = CodeControl(cube_embodiment(), settings=configured(fake, learned_depth=True))
    rgb = np.zeros((8, 6, 3), dtype=np.uint8)
    sensor = np.full((8, 6), 2.0, dtype=np.float32)
    cameras = {
        "wrist": {"rgb": rgb, "depth": sensor, "depth_source": "sensor"},
        "front": {"rgb": rgb, "depth": None},
        "side": {"rgb": rgb},
    }

    await add_learned_depth(control, cameras)

    assert cameras["wrist"]["depth"] is sensor and cameras["wrist"]["depth_source"] == "sensor"
    for name in ("front", "side"):
        assert cameras[name]["depth_source"] == "learned"
        assert np.array_equal(cameras[name]["depth"], expected_depth(8, 6))
    assert fake.count("depth") == 2  # front and side, and wrist had sensor depth


async def test_a_service_that_is_down_raises_after_its_tries_and_the_kernel_survives(
    world: CodeWorld, tmp_path: Path
) -> None:
    with FakeServices() as gone:
        down = gone.url("segment")
    settings = read_code_settings(
        {"segment_url": down, "service_timeout_s": 5.0, "service_retries": 2}, {}
    )
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            cell("kept = 42"),
            cell(
                CAMERA + "import time\nt0 = time.monotonic()\n"
                "try:\n    segment(cam, 'cube')\nexcept robot.ServiceError as exc:\n"
                "    print(type(exc).__module__, type(exc).__name__, exc.service)\n"
                "    print(exc.reason)\n"
                "    print(isinstance(exc, robot.MoveError))\n"
                "print(time.monotonic() - t0 < 5)"
            ),
            cell("kept"),
            cell(f"robot.move({REACH!r}).status"),
        )

    _, error, kept, moved = replies(agent)
    lines = error.text.splitlines()
    assert lines[0] == "robot ServiceError segment"
    assert lines[1].startswith("the segment service: no answer within 5 s after 3 tries: ")
    assert "127.0.0.1" not in error.text and str(down.rsplit(":", 1)[1]) not in error.text
    assert lines[2:] == ["False", "True"]
    assert kept.text == "Out: 42"
    assert moved.body["steps"] > 0


async def test_a_service_that_hangs_raises_at_the_deadline(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    fake.behaviour["segment"] = Behaviour(slow=4.0)
    settings = read_code_settings(
        {"segment_url": fake.url("segment"), "service_timeout_s": 1.0, "service_retries": 0}, {}
    )
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            cell(CAMERA + "kept = 1"),
            cell("t0 = __import__('time').monotonic()\nsegment(cam, 'cube')"),
            cell("kept"),
        )

    _, hung, kept = replies(agent)
    assert "robot.ServiceError: the segment service: no answer within 1 s after 1 try" in hung.text
    assert kept.text == "Out: 1"
    assert fake.count("segment") == 1


async def test_a_busy_service_is_retried_and_a_refusal_is_not(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    fake.behaviour["segment"] = Behaviour(busy=2)
    fake.behaviour["track"] = Behaviour(status=400)
    settings = configured(fake, track=True, service_retries=2)
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            cell(CAMERA + "len(segment(cam, 'cube'))"),
            cell("track([cam, cam], [[1, 1]])"),
        )

    ok, refused = replies(agent)
    assert ok.text == "Out: 1"
    assert fake.count("segment") == 3
    assert "the track service: the service refused the request: HTTP 400" in refused.text
    assert fake.count("track") == 1


async def test_an_answer_that_does_not_match_raises_and_names_what_was_expected(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    fake.behaviour["segment"] = Behaviour(garbage=True)
    fake.behaviour["depth"] = Behaviour(garbage=True)
    async with code_env(world, tmp_path, settings=configured(fake, learned_depth=True)) as run:
        agent, _ = await run(cell("robot.observe()"))

    assert "robot.ServiceError: the depth service sent an answer that does not match" in (
        replies(agent)[0].text
    )

    (tmp_path / "again").mkdir()
    async with code_env(CodeWorld(), tmp_path / "again", settings=configured(fake)) as run:
        agent, _ = await run(cell(CAMERA + "segment(cam, 'cube')"))
    assert "the segment service sent an answer that does not match" in replies(agent)[0].text


async def test_the_kernel_opens_no_network_connection_and_the_control_does(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    settings = configured(fake, track=True, learned_depth=True)
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            cell(
                "import socket\n"
                "families = set()\n"
                "real = socket.socket.connect\n"
                "def spy(self, address):\n"
                "    families.add(self.family.name)\n"
                "    return real(self, address)\n"
                "socket.socket.connect = spy\n"
                "try:\n"
                "    cam = next(iter(robot.observe().cameras.values()))\n"
                "    segment(cam, 'cube')\n"
                "    track([cam, cam], [[3, 3]])\n"
                "finally:\n"
                "    socket.socket.connect = real\n"
                "sorted(families)"
            )
        )

    assert replies(agent)[0].text == "Out: ['AF_UNIX']"
    assert {item.service for item in fake.seen} >= {"segment", "track", "depth"}
    assert {item.client for item in fake.seen} == {"127.0.0.1"}
    json.dumps(fake.requests("segment"))


async def test_a_script_run_from_the_shell_calls_show_and_segment_and_counts_as_one_run(
    world: CodeWorld, tmp_path: Path, fake: FakeServices
) -> None:
    script = (
        "import rua\n"
        "robot = rua.connect()\n"
        "cam = next(iter(robot.observe().cameras.values()))\n"
        "print(len(rua.segment(cam, 'cube')))\n"
        "rua.show(cam, 'from a script')\n"
    )
    printed: list[str] = []

    async def shell() -> None:
        assert world.control is not None and world.control._workspace is not None  # noqa: SLF001
        client = await SSHClient.connect(world.control._workspace.capability("shell"))  # noqa: SLF001
        await client.run(f"cat > look.py <<'PY'\n{script}PY", check=True)
        printed.append((await client.run("python look.py", check=False)).stdout)

    async with code_env(world, tmp_path, settings=configured(fake)) as run:
        agent, _ = await run(cell(CAMERA + "show(cam)"), shell)

    assert printed == ["1\nimage images/002.png: from a script\n"]
    assert workspace_file(world, "images/002.png").stat().st_size > 0
    assert [caption for caption, _ in replies(agent)[0].images] == ["image images/001.png"]
    calls = world.results[0]["robot_calls"]
    assert (calls["total"], calls["most_in_one_run"]) == (4, 2)
