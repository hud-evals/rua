"""Code Control cells on the cube sim: each case is a whole rollout of scripted cells."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest
from fastmcp import FastMCP
from PIL import Image

from rua.direct import control as direct

from .code_rig import CodeWorld, cell, code_env, replies, workspace_file
from .cube_sim import LIFT_TASK, cube_embodiment
from .rig import World, drive
from .sims import move

if TYPE_CHECKING:
    from pathlib import Path


def folder(path: Path, name: str) -> Path:
    (path / name).mkdir()
    return path / name


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


async def test_the_tools_are_python_and_done(world: CodeWorld, tmp_path: Path) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("1 + 1"))

    assert agent.tools == {"python", "done"}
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
        assert world.control.workspace is not None
        assert (world.control.workspace / "notes.txt").read_text() == "kept"
        agent, _ = await run(
            cell("print('height' in globals())\nimport os\nsorted(os.listdir('.'))")
        )

    out = replies(agent)[0].text
    assert out.startswith("False\n")
    assert "notes.txt" not in out


async def test_observe_has_no_privileged_key_and_no_env_secret_reaches_the_kernel(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HUD_API_KEY", "secret-key")
    monkeypatch.setenv("RUA_CC_CELL_TIMEOUT_S", "300")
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
    assert not {"HUD_API_KEY", "RUA_CC_CELL_TIMEOUT_S"} & set(seen["env"])
    assert "privileged" not in replies(agent)[0].text and "cube" not in replies(agent)[0].text


DOWN = {"roll": 180, "pitch": 0, "yaw": 0}
REACH = [
    {"t": 2.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}, "gripper": 0.0},
    {"t": 3.0, "arm": {"z": 0.05}},
]


async def test_robot_move_plays_the_rows_the_move_tool_plays(
    world: CodeWorld, tmp_path: Path
) -> None:
    direct = World(embodiment=cube_embodiment())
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
    direct = World(embodiment=cube_embodiment())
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


SLOW = [{"t": 10.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}}]


SCRIPT = (
    "import subprocess, sys\n"
    "run = lambda code: subprocess.run([sys.executable, '-c', code], capture_output=True, "
    "text=True).stdout.strip()\n"
)


async def test_a_script_in_the_workspace_drives_the_robot_with_rua_connect(
    world: CodeWorld, tmp_path: Path
) -> None:
    script = (
        "import rua\n"
        "robot = rua.connect()\n"
        "print(robot.observe().step, robot.move([{'t': 1.0, 'arm': {'z': 0.2}}]).steps)"
    )
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(SCRIPT + f"run({script!r})"),
            cell("import rua\nrua.connect().observe().step"),
        )

    assert [reply.text for reply in replies(agent)] == ["Out: '0 15'", "Out: 15"]
    assert len(world.actions) == 15


async def test_requests_play_one_at_a_time_and_a_thread_may_call_after_its_cell(
    world: CodeWorld, tmp_path: Path
) -> None:
    moving = (
        "import threading, time\n"
        "done = []\n"
        "mover = threading.Thread(target=lambda: done.append("
        "robot.move([{'t': 1.0, 'arm': {'z': 0.2}}]).steps))\n"
        "mover.start()\n"
        "time.sleep(0.2)\n"
        "robot.observe().step"
    )
    late = (
        "threading.Thread(target=lambda: (time.sleep(0.3), "
        "done.append(robot.move([{'t': 0.5, 'arm': {'z': 0.15}}]).steps))).start()"
    )
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(moving),
            cell(late),
            cell("time.sleep(1.5)\ndone"),
        )

    first, _, third = replies(agent)
    assert first.text == "Out: 15"  # the observe waited for the thread's move
    assert third.text == "Out: [15, 8]"
    assert len(world.actions) == 23


async def test_a_script_killed_during_a_move_stops_the_move(
    world: CodeWorld, tmp_path: Path
) -> None:
    mover = f"import rua\nrua.connect().move({SLOW!r})"
    killed = (
        "import subprocess, sys, time\n"
        f"mover = subprocess.Popen([sys.executable, '-c', {mover!r}])\n"
        "time.sleep(1.5)\n"
        "mover.kill()\n"
        "mover.wait()\n"
        "first = robot.observe().step\n"
        "time.sleep(0.5)\n"
        "print(first, robot.observe().step)"
    )
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell(killed))

    first, second = map(int, replies(agent)[0].text.split())
    assert 0 < first < 150
    assert second == first
    assert first <= len(world.actions) <= first + 1  # a tick sent as the move was cancelled


async def test_a_cell_over_the_timeout_is_interrupted_and_the_reply_says_so(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings={"cell_timeout_s": 3.0}) as run:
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
    stubborn = (
        "import time\nheight = 3\nopen('kept.txt', 'w').write('x')\n"
        "while True:\n    try:\n        time.sleep(0.1)\n    except BaseException:\n        pass"
    )
    async with code_env(world, tmp_path, settings={"cell_timeout_s": 3.0}) as run:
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


async def test_a_cell_in_the_middle_of_a_move_that_times_out_stops_the_move(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings={"cell_timeout_s": 3.0}) as run:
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
    async with code_env(world, tmp_path, settings={"output_chars": 200}) as run:
        agent, _ = await run(cell("print('a' * 500 + 'END')"))
        full = workspace_file(world, "outputs/001.txt").read_text()

    text = replies(agent)[0].text
    assert len(text) < 300
    assert text.startswith("a" * 100) and text.endswith("END")
    assert "characters cut. The full text is in outputs/001.txt" in text
    assert full == "a" * 500 + "END"


async def test_a_refused_move_says_the_line_the_state_and_the_reason_and_names_survive(
    world: CodeWorld, tmp_path: Path
) -> None:
    first = (
        "kept = 7\n"
        "open('kept.txt', 'w').write('x')\n"
        "robot.move([{'t': 1.0, 'gripper': 2.0}])\n"
        "print('after')"
    )
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell(first), cell("(kept, open('kept.txt').read())"))
        later, _ = await run(cell("import os\n('kept' in globals(), os.path.exists('kept.txt'))"))

    refused, survived = replies(agent)
    assert refused.text == (
        "Code ran until line 3. robot.Refused: keyframes/0/gripper: 2.0 is greater than the "
        "maximum of 1"
    )
    assert refused.body["steps"] == 0
    assert set(refused.body["parts"]) == {"arm", "gripper"}
    assert survived.text == "Out: (7, 'x')"
    assert replies(later)[0].text == "Out: (False, False)"
    assert world.actions == []


async def test_rua_cell_in_the_shell_reaches_the_kernel_the_python_tool_uses(
    world: CodeWorld, tmp_path: Path
) -> None:
    shell: list[str] = []

    async def from_the_shell() -> None:
        assert world.control is not None and world.control._workspace is not None  # noqa: SLF001
        ran = await world.control._workspace.run(  # noqa: SLF001
            ["rua", "cell", "-c", "height += 1\nshow(np.zeros((4, 4)))\nheight"]
        )
        shell.append(ran.stdout.decode())

    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("height = 1"), from_the_shell, cell("height"))

    printed = shell[0].splitlines()
    assert printed[0] == "Out: 2"
    assert json.loads(printed[1])["steps"] == 0
    assert printed[2] == "image images/001.png"
    assert replies(agent)[1].text == "Out: 2"
    assert world.results[0]["cells"] == 3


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
    assert refused.startswith(
        "Code ran until line 1. robot.Refused: keyframes/0/gripper: 2.0 is greater"
    )
    assert "robot.py" not in refused
    assert "SyntaxError" in syntax


async def test_show_saves_an_image_and_the_reply_carries_it_after_a_caption(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings={"max_images_per_cell": 2}) as run:
        agent, _ = await run(
            cell(
                "front = robot.observe().cameras['front']\n"
                "paths = [show(front, 'the front camera'), show(front.rgb[:, :, 0]), show(front)]\n"
                "paths"
            ),
            cell("from PIL import Image\nshow(Image.open('images/002.png'), 'again')"),
        )
        saved_third = workspace_file(world, "images/003.png").exists()

    out = replies(agent)[0]
    assert "Out: ['images/001.png', 'images/002.png', 'images/003.png']" in out.text
    assert "1 more images were saved and not shown" in out.text
    assert [caption for caption, _ in out.images] == [
        "image images/001.png: the front camera",
        "image images/002.png",
    ]
    assert out.images[0][1].shape == (256, 256, 3)
    assert saved_third
    again = replies(agent)[1]
    assert [caption for caption, _ in again.images] == ["image images/004.png: again"]
    assert again.images[0][1].shape == (256, 256, 3)


@pytest.mark.slow
@pytest.mark.timeout(420)
async def test_a_silent_310_s_cell_does_not_drop_the_mcp_session(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings={"cell_timeout_s": 400.0}) as run:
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
    [result] = world.results
    assert result["measure"]["value"] >= result["measure"]["bar"]
    assert world.results == [
        {
            "score": 1.0,
            "success": True,
            "measure": result["measure"],
            "done_reason": None,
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
        saved = Image.open(workspace_file(world, "images/001.png"))

    out = replies(agent)[0]
    sent = out.images[0][1].shape
    assert sent[0] < 1200
    assert f"shown at {sent[1]}x{sent[0]}; the saved file is larger" in "\n".join(out.texts)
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

    def flush_observation(self) -> None:
        pass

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
    direct = World(embodiment=cube_embodiment())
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
    """The sim's own state, cube and rendered frames, read after a real MCP client's calls."""
    read = (
        "import hashlib\n"
        "view = robot.observe()\n"
        "print(view.state['arm']['pose']['z'], "
        "hashlib.md5(view.cameras['front'].rgb.tobytes()).hexdigest())"
    )
    start: dict[str, np.ndarray] = {}

    def remember() -> None:
        start["state"], start["cube"] = world.state, world.cube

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
        state, cube, frame = world.state, world.cube, world.frame("front")

    assert np.abs(state - start["state"]).max() > 0.2
    assert cube[2] - start["cube"][2] > 0.08
    assert np.linalg.norm(cube[:2] - start["cube"][:2]) < 0.02
    z, digest = replies(agent)[2].text.split()
    assert float(z) == pytest.approx(state[2], abs=1e-3)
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
