"""Code Control cells on the YAM reference sim: each case is a whole rollout of scripted cells."""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest
from fastmcp import FastMCP
from PIL import Image

from rua.code import CodeSettings, sandbox
from rua.direct import control as direct
from rua.embodiments.yam import YamEmbodiment
from rua.embodiments.yam_sim import LIFT_TASK

from .code_rig import CodeWorld, cell, code_env, replies
from .sims import move
from .yam_rig import World, drive

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.yam


def folder(path: Path, name: str) -> Path:
    (path / name).mkdir()
    return path / name


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


async def test_the_tools_are_python_view_image_and_done(world: CodeWorld, tmp_path: Path) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("1 + 1"))

    assert agent.tools == {"python", "view_image", "done"}
    out = replies(agent)[0]
    assert out.text == "Out: 2"
    assert out.body["steps"] == 0


async def test_a_name_set_in_one_cell_is_read_in_the_next(world: CodeWorld, tmp_path: Path) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell("import math\nheight = 0.2\nopen('notes.txt', 'w').write('kept')"),
            cell("print(math.floor(height * 10))\nopen('notes.txt').read()"),
        )

    assert replies(agent)[1].text == "2\nOut: 'kept'"


async def test_a_new_episode_has_an_empty_namespace_and_workspace(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        await run(cell("height = 0.2\nopen('notes.txt', 'w').write('kept')"))
        agent, _ = await run(
            cell("print('height' in globals())\nimport os\nsorted(os.listdir('.'))")
        )

    out = replies(agent)[0].text
    assert out.startswith("False\n")
    assert "notes.txt" not in out
    assert (tmp_path / "workspaces" / "episode-001" / "notes.txt").read_text() == "kept"
    assert not (tmp_path / "workspaces" / "episode-002" / "notes.txt").exists()


async def test_observe_has_no_privileged_key_and_no_env_secret_reaches_the_kernel(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HUD_API_KEY", "secret-key")
    monkeypatch.setenv("RUA_CC_SANDBOX", "none")
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(
                "import json, os\n"
                "o = robot.observe()\n"
                "print(json.dumps({'parts': sorted(o.state), 'cameras': sorted(o.cameras),"
                " 'step': o.step, 't': o.t, 'shape': list(o.cameras['front'].rgb.shape),"
                " 'depth': o.cameras['front'].depth is None,"
                " 'fields': sorted(vars(o)), 'env': sorted(os.environ)}))"
            )
        )

    seen = json.loads(replies(agent)[0].text)
    assert seen["parts"] == ["arm", "gripper"]
    assert seen["cameras"] == ["front", "wrist"]
    assert (seen["step"], seen["t"], seen["shape"], seen["depth"]) == (0, 0.0, [256, 256, 3], True)
    assert seen["fields"] == ["cameras", "ended", "state", "step", "t"]
    assert not {"HUD_API_KEY", "RUA_CC_SANDBOX"} & set(seen["env"])
    assert "privileged" not in replies(agent)[0].text and "cube" not in replies(agent)[0].text


DOWN = {"roll": 180, "pitch": 0, "yaw": 0}
REACH = [
    {"t": 2.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}, "gripper": 0.0},
    {"t": 3.0, "arm": {"z": 0.05}},
]


async def test_robot_move_plays_the_rows_the_move_tool_plays(
    world: CodeWorld, tmp_path: Path
) -> None:
    direct = World(embodiment=YamEmbodiment())
    await drive(direct, folder(tmp_path, "direct"), move(*REACH))
    async with code_env(world, folder(tmp_path, "code")) as run:
        agent, _ = await run(cell(f"result = robot.move({REACH!r})\nresult.status"))

    assert len(direct.actions) == 45
    np.testing.assert_array_equal(np.array(world.actions), np.array(direct.actions))
    out = replies(agent)[0]
    assert out.text == "Out: 'completed'"
    assert out.body["steps"] == 45
    assert out.body["elapsed_s"] == 3.0
    assert out.body["parts"]["arm"]["pose"]["z"] == pytest.approx(0.05, abs=0.005)
    ticks = len(world.control.recording.ticks) if world.control else 0
    assert ticks == 45


@pytest.mark.parametrize(
    ("keyframes", "kind"),
    [
        ([{"t": 1.0, "arm": {"z": 5.0}}], "Refused"),
        ([{"t": 1.0, "gripper": 2.0}], "Refused"),
        ([{"t": 0.05, "arm": {"z": 0.3}}], "Vetoed"),
    ],
)
async def test_a_refused_and_a_vetoed_move_raise_with_the_tools_reason_and_play_nothing(
    world: CodeWorld, tmp_path: Path, keyframes: list[dict[str, Any]], kind: str
) -> None:
    direct = World(embodiment=YamEmbodiment())
    told, _ = await drive(direct, folder(tmp_path, "direct"), move(*keyframes))
    status = told.bodies()[0]
    assert status["status"] == kind.lower()
    code = (
        "import json\n"
        "try:\n"
        f"    robot.move({keyframes!r})\n"
        "except robot.MoveError as error:\n"
        "    print(json.dumps([type(error).__name__, error.reason,"
        " getattr(error, 'min_duration_s', 'none')]))\n"
    )
    async with code_env(world, folder(tmp_path, "code")) as run:
        agent, _ = await run(cell(code))

    raised, reason, least = json.loads(replies(agent)[0].text)
    assert (raised, reason) == (kind, status["reason"])
    assert replies(agent)[0].body["steps"] == 0
    assert world.actions == []
    assert (least != "none") is (kind == "Vetoed")
    if kind == "Vetoed":
        assert f"whole call lasts at least {least:g} s" in reason


LATE = """
import threading, time
late = {}

def call_later(wait_for_file):
    while not os.path.exists(wait_for_file):
        time.sleep(0.05)
    time.sleep(0.3)
    try:
        robot.move([{"t": 1.0, "arm": {"z": 0.2}}])
        late["answer"] = "moved"
    except robot.MoveError as error:
        late["answer"] = f"{type(error).__name__}: {error.reason}"

import os
threading.Thread(target=call_later, args=("go",)).start()
"""


async def test_a_robot_call_from_a_thread_after_its_cell_ended_is_rejected(
    world: CodeWorld, tmp_path: Path
) -> None:
    async def pause() -> None:
        await asyncio.sleep(1.5)

    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(LATE),
            cell("open('go', 'w').close()"),
            pause,
            cell("late"),
        )

    answer = replies(agent)[2].text
    assert answer.startswith("Out: {'answer': 'CellEnded: no cell is running")
    assert world.actions == []


async def test_a_thread_of_an_earlier_cell_cannot_move_the_robot_during_a_later_one(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(LATE),
            cell("open('go', 'w').close()\ntime.sleep(1.5)\nlate"),
        )

    assert "CellEnded" in replies(agent)[1].text
    assert world.actions == []


async def test_a_cell_over_the_timeout_is_interrupted_and_the_reply_says_so(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=CodeSettings(cell_timeout_s=3.0)) as run:
        agent, _ = await run(
            cell("import time\nheight = 3"),
            cell("time.sleep(60)"),
            cell("height"),
        )

    _, first, second = replies(agent)
    assert "KeyboardInterrupt" in first.text
    assert "ran longer than 3 s and was interrupted. The namespace survived." in first.text
    assert second.text == "Out: 3"


async def test_a_cell_that_ignores_the_interrupt_is_stopped_and_says_the_names_are_gone(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rua.code.control.INTERRUPT_GRACE_S", 0.5)
    stubborn = (
        "import time\nheight = 3\nopen('kept.txt', 'w').write('x')\n"
        "while True:\n    try:\n        time.sleep(0.1)\n    except BaseException:\n        pass"
    )
    async with code_env(world, tmp_path, settings=CodeSettings(cell_timeout_s=3.0)) as run:
        agent, _ = await run(
            cell("pass"),
            cell(stubborn),
            cell("print('height' in globals())\nopen('kept.txt').read()"),
        )

    _, first, second = replies(agent)
    assert "The namespace is gone" in first.text
    assert second.text == "False\nOut: 'x'"
    assert world.control is not None
    assert world.results[0]["kernels_started"] == 2


SLOW = [{"t": 10.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}}]


async def test_a_cell_in_the_middle_of_a_move_that_times_out_stops_the_move(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=CodeSettings(cell_timeout_s=3.0)) as run:
        agent, _ = await run(
            cell("import time"), cell(f"robot.move({SLOW!r})"), cell("time.sleep(0.5)")
        )

    played = replies(agent)[1].body["steps"]
    assert 0 < played < 150
    assert played <= len(world.actions) <= played + 1  # a tick sent as the move was cancelled
    assert replies(agent)[2].body["steps"] == 0


async def test_long_output_is_cut_and_the_file_holds_the_full_text(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=CodeSettings(output_chars=200)) as run:
        agent, _ = await run(cell("print('a' * 500 + 'END')"))

    text = replies(agent)[0].text
    assert len(text) < 300
    assert text.startswith("a" * 100) and text.endswith("END")
    assert "characters cut. The full text is in outputs/001.txt" in text
    assert (tmp_path / "workspaces/episode-001/outputs/001.txt").read_text() == "a" * 500 + "END"


async def test_an_error_shows_only_the_cells_own_frames(world: CodeWorld, tmp_path: Path) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell("def f():\n    return 1 / 0\nf()"),
            cell("robot.move([{'t': 1.0, 'gripper': 2.0}])"),
            cell("def broken(:"),
        )

    divide, refused, syntax = (reply.text for reply in replies(agent))
    divide = "\n".join(line for line in divide.splitlines() if not set(line.strip()) <= {"~", "^"})
    assert divide == (
        "Traceback (most recent call last):\n"
        '  File "<cell 1>", line 3, in <module>\n    f()\n'
        '  File "<cell 1>", line 2, in f\n    return 1 / 0\n'
        "ZeroDivisionError: division by zero"
    )
    assert refused.splitlines()[-1].startswith("robot.Refused: keyframes/0/gripper: 2.0 is greater")
    assert "robot.py" not in refused
    assert "SyntaxError" in syntax


async def test_show_saves_an_image_and_the_reply_carries_it_after_a_caption(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=CodeSettings(max_images_per_cell=2)) as run:
        agent, _ = await run(
            cell(
                "front = robot.observe().cameras['front']\n"
                "paths = [show(front, 'the front camera'), show(front.rgb[:, :, 0]), show(front)]\n"
                "paths"
            ),
            ("view_image", {"path": "images/002.png"}),
            ("view_image", {"path": "../escape.png"}),
        )

    out = replies(agent)[0]
    assert "Out: ['images/001.png', 'images/002.png', 'images/003.png']" in out.text
    assert "1 more images were saved and not shown" in out.text
    assert [caption for caption, _ in out.images] == [
        "image images/001.png: the front camera",
        "image images/002.png",
    ]
    assert out.images[0][1].shape == (256, 256, 3)
    assert (tmp_path / "workspaces/episode-001/images/003.png").exists()
    again = replies(agent)[1]
    assert again.images[0][1].shape == (256, 256, 3)
    assert agent.results[2].isError


@pytest.mark.slow
@pytest.mark.timeout(420)
async def test_a_silent_310_s_cell_does_not_drop_the_mcp_session(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=CodeSettings(cell_timeout_s=400.0)) as run:
        agent, _ = await run(
            cell("import time\ntime.sleep(310)\n'woke'"),
            cell("'still here'"),
        )

    assert [reply.text for reply in replies(agent)] == ["Out: 'woke'", "Out: 'still here'"]


async def test_three_cells_lift_the_cube_and_the_sim_grades_success(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, task=LIFT_TASK) as run:
        agent, trace = await run(
            cell("view = robot.observe()\nshow(view.cameras['front'], 'before')\nview.state"),
            cell(
                "robot.move([{'t': 3.0, 'arm': {'x': 0.35, 'y': 0.0, 'z': 0.15, "
                "'roll': 180, 'pitch': 0, 'yaw': 0}, 'gripper': 0.0}])"
            ),
            cell(
                "robot.move([{'t': 2.0, 'arm': {'z': 0.02}}])\n"
                "robot.move([{'t': 1.0, 'gripper': 1.0}])\n"
                "robot.move([{'t': 2.0, 'arm': {'z': 0.12}}])"
            ),
        )

    first, second, third = replies(agent)
    assert [caption for caption, _ in first.images] == ["image images/001.png: before"]
    assert (second.body["steps"], third.body["steps"]) == (45, 75)
    assert trace.reward == 1.0
    failure = sandbox.unavailable()
    ran_under = (
        {"sandbox": "bwrap"}
        if failure is None
        else {"sandbox": "none", "sandbox_fallback": failure}
    )
    [result] = world.results
    assert result["measure"]["value"] >= result["measure"]["bar"]
    assert world.results == [
        {
            "score": 1.0,
            "success": True,
            "measure": result["measure"],
            "done_reason": None,
            "hindsight": None,
            **ran_under,
            "cells": 3,
            "kernels_started": 1,
            "robot_calls": {"total": 5, "most_in_one_cell": 3, "rejected": 0, "uncorrected": 0},
        }
    ]


async def test_the_episode_result_counts_rejected_moves_and_those_nothing_corrected(
    world: CodeWorld, tmp_path: Path
) -> None:
    bad = "[{'t': 1.0, 'gripper': 2.0}]"
    async with code_env(world, tmp_path) as run:
        await run(
            cell(f"try:\n    robot.move({bad})\nexcept robot.Refused:\n    robot.move({REACH!r})"),
        )
        await run(cell(f"try:\n    robot.move({bad})\nexcept robot.Refused:\n    pass"))

    corrected, left = (result["robot_calls"] for result in world.results)
    assert corrected == {"total": 2, "most_in_one_cell": 2, "rejected": 1, "uncorrected": 0}
    assert left == {"total": 1, "most_in_one_cell": 1, "rejected": 1, "uncorrected": 1}


async def test_images_too_big_for_one_reply_are_shown_smaller_and_saved_whole(
    world: CodeWorld, tmp_path: Path
) -> None:
    big = "np.random.default_rng(0).integers(0, 255, (1200, 1200, 3), dtype=np.uint8)"
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell(f"show({big}, 'noise')"))

    out = replies(agent)[0]
    sent = out.images[0][1].shape
    assert sent[0] < 1200
    assert f"shown at {sent[1]}x{sent[0]}; the saved file is larger" in "\n".join(out.texts)
    saved = Image.open(tmp_path / "workspaces/episode-001/images/001.png")
    assert saved.size == (1200, 1200)


class SpyRecorder:
    """Stands in for the trace telemetry recorder and keeps what the control sends it."""

    opened: ClassVar[list[SpyRecorder]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.trace_id = kwargs["trace_id"]
        self.ticks: list[int] = []
        self.frames: list[np.ndarray] = []
        self.opened.append(self)

    def record_observation(self, data: dict[str, Any], *, tick: int, measured: Any) -> None:
        self.ticks.append(tick)
        self.frames.append(np.array(data["observation/front"]))

    def record_inference(self, chunk: Any, **request: Any) -> None:
        pass

    def close(self) -> None:
        pass


@pytest.fixture
def traced(monkeypatch: pytest.MonkeyPatch) -> list[SpyRecorder]:
    SpyRecorder.opened = []
    monkeypatch.setattr("rua.direct.control.TraceRecorder", SpyRecorder)
    return SpyRecorder.opened


async def test_moves_from_cells_are_recorded_in_the_trace_like_the_move_tool_s(
    world: CodeWorld, tmp_path: Path, traced: list[SpyRecorder]
) -> None:
    direct = World(embodiment=YamEmbodiment())
    _, direct_trace = await drive(direct, folder(tmp_path, "direct"), move(*REACH))
    [by_tool] = traced
    traced.clear()
    async with code_env(world, folder(tmp_path, "code")) as run:
        _, trace = await run(cell(f"robot.move({REACH!r})"))

    [by_cell] = traced
    assert by_tool.trace_id == direct_trace.trace_id
    assert by_cell.trace_id == trace.trace_id
    assert by_cell.ticks == by_tool.ticks == list(range(46))
    assert not np.array_equal(by_cell.frames[0], by_cell.frames[-1])
    for ours, theirs in zip(by_cell.frames, by_tool.frames, strict=True):
        np.testing.assert_array_equal(ours, theirs)


async def test_each_episode_records_moves_under_its_own_trace(
    world: CodeWorld, tmp_path: Path, traced: list[SpyRecorder]
) -> None:
    async with code_env(world, tmp_path) as run:
        _, first = await run(cell(f"robot.move({REACH!r})"))
        _, second = await run(cell("robot.observe()"), cell(f"robot.move({REACH!r})"))

    assert [(r.trace_id, len(r.ticks)) for r in traced] == [
        (first.trace_id, 46),
        (second.trace_id, 46),
    ]


async def test_cells_drive_the_sim_and_observe_reports_what_the_sim_shows(
    world: CodeWorld, tmp_path: Path
) -> None:
    """The sim's own joints, cube and rendered frames, read after a real MCP client's calls."""
    read = (
        "import hashlib\n"
        "view = robot.observe()\n"
        "print(view.state['arm']['joints']['j2'], "
        "hashlib.md5(view.cameras['front'].rgb.tobytes()).hexdigest())"
    )
    start: dict[str, np.ndarray] = {}

    def remember() -> None:
        start["joints"], start["cube"] = world.joints, world.cube

    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            remember,
            cell(
                "robot.move([{'t': 3.0, 'arm': {'x': 0.35, 'y': 0.0, 'z': 0.15, "
                "'roll': 180, 'pitch': 0, 'yaw': 0}, 'gripper': 0.0}])"
            ),
            cell(
                "robot.move([{'t': 2.0, 'arm': {'z': 0.02}}])\n"
                "robot.move([{'t': 1.0, 'gripper': 1.0}])\n"
                "robot.move([{'t': 2.0, 'arm': {'z': 0.12}}])"
            ),
            cell(read),
        )
        joints, cube, frame = world.joints, world.cube, world.frame("front")

    assert np.abs(joints - start["joints"]).max() > 0.2
    assert cube[2] - start["cube"][2] > 0.08
    assert np.linalg.norm(cube[:2] - start["cube"][:2]) < 0.02
    j2, digest = replies(agent)[2].text.split()
    assert float(j2) == pytest.approx(np.degrees(joints[1]), abs=0.1)
    assert digest == hashlib.md5(frame.tobytes()).hexdigest()


async def test_the_streaming_server_is_swapped_in_only_while_a_code_control_builds_its_own(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    wait = direct._wait_until_listening  # noqa: SLF001

    async def spy(*args: Any) -> None:
        seen.append(direct.FastMCP)
        await wait(*args)

    monkeypatch.setattr(direct, "_wait_until_listening", spy)
    async with code_env(world, tmp_path) as run:
        await run(cell("1"))
    assert seen == [FastMCP]
    assert direct.FastMCP is FastMCP
