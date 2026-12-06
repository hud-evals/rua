"""``robot.preview`` on the cube sim: the checks of ``robot.move`` with nothing played."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from rua.code import REQUESTS, manual_text, read_code_settings

from .code_rig import CodeWorld, cell, code_env, replies
from .cube_sim import LIFT_TASK, cube_embodiment
from .rig import World, drive
from .sims import move

if TYPE_CHECKING:
    from pathlib import Path

DOWN = {"roll": 180, "pitch": 0, "yaw": 0}
REACH = [
    {"t": 2.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}, "gripper": 0.0},
    {"t": 3.0, "arm": {"z": 0.05}},
]
TOO_FAST = [{"t": 0.05, "arm": {"z": 0.3}}]
OUT_OF_RANGE = [{"t": 1.0, "gripper": 2.0}]
NO_TIME = [{"arm": {"z": 0.1}}]


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


async def test_a_preview_plays_no_tick_and_records_nothing_and_leaves_the_move_unchanged(
    world: CodeWorld, tmp_path: Path
) -> None:
    (tmp_path / "direct").mkdir()
    (tmp_path / "code").mkdir()
    direct = World(embodiment=cube_embodiment())
    await drive(direct, tmp_path / "direct", move(*REACH))
    async with code_env(world, tmp_path / "code") as run:
        agent, _ = await run(
            cell(
                f"before = robot.observe()\n"
                f"plans = [robot.preview(frames) for frames in ({REACH!r}, {TOO_FAST!r})]\n"
                "after = robot.observe()\n"
                "print(before.step, after.step, before.state == after.state)"
            ),
            cell(f"robot.move({REACH!r}).status"),
        )
        recorded = len(world.control.recording.ticks) if world.control else -1

    first, second = replies(agent)
    assert first.text == "0 0 True"
    assert (first.body["steps"], first.body["elapsed_s"]) == (0, 0.0)
    assert second.text == "Out: 'completed'"
    assert second.body["steps"] == 45
    assert recorded == 45
    np.testing.assert_array_equal(np.array(world.actions), np.array(direct.actions))


CASES = [REACH, TOO_FAST, OUT_OF_RANGE, NO_TIME, [], REACH[:1], TOO_FAST, OUT_OF_RANGE]

BOTH = """
import json

def both(frames):
    plan = robot.preview(frames)
    try:
        robot.move(frames)
    except robot.MoveError as error:
        raised = [type(error).__name__, error.reason, getattr(error, 'min_duration_s', None)]
    else:
        raised = None
    return [plan.ok, plan.reason, plan.min_duration_s, raised]

print(json.dumps([both(frames) for frames in %r]))
"""


async def test_preview_is_ok_exactly_when_move_does_not_raise_with_the_same_reason(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell(BOTH % (CASES,)))

    seen = json.loads(replies(agent)[0].text)
    assert len(seen) == len(CASES)
    for (ok, reason, least, raised), frames in zip(seen, CASES, strict=True):
        assert ok is (raised is None), frames
        if raised is None:
            assert (reason, least) == (None, None)
        else:
            kind, told, told_least = raised
            assert reason == told, frames
            assert least == told_least, frames
            assert (least is not None) is (kind == "Vetoed")
    kinds = [None if raised is None else raised[0] for *_, raised in seen]
    assert kinds == [None, "Vetoed", "Refused", "Refused", "Refused", None, "Vetoed", "Refused"]
    assert seen[1][2] is not None and f"at least {seen[1][2]:g} s" in seen[1][1]


async def test_an_ok_preview_describes_the_plan_the_move_then_plays(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(
                f"plan = robot.preview({REACH!r})\n"
                f"result = robot.move({REACH!r})\n"
                "import json\n"
                "print(json.dumps({'steps': [plan.steps, result.steps],"
                " 'duration': plan.duration_s, 'shape': list(plan.path.shape),"
                " 'columns': plan.columns, 'end': plan.end,"
                " 'last': plan.path[-1].tolist(), 'z': result.arm['pose']['z']}))"
            )
        )

    seen = json.loads(replies(agent)[0].text)
    assert seen["steps"] == [45, 45]
    assert seen["duration"] == 3.0
    assert seen["shape"] == [45, len(seen["columns"])]
    assert seen["columns"][:3] == ["arm.x", "arm.y", "arm.z"]
    assert seen["end"]["arm"]["z"] == 0.05
    assert seen["end"]["arm"]["roll"] == 180.0
    assert seen["end"]["gripper"] == {"grip": 0.0}
    last = dict(zip(seen["columns"], seen["last"], strict=True))
    assert last["arm.z"] == pytest.approx(0.05)
    assert abs(last["arm.roll"]) == pytest.approx(180.0)
    assert seen["z"] == pytest.approx(0.05, abs=0.005)


async def test_under_the_axes_format_a_preview_and_a_move_use_arrows(
    world: CodeWorld, tmp_path: Path
) -> None:
    arrows = {"fingers": {"x": 0, "y": 0, "z": -1}, "jaw": {"x": 0, "y": 1, "z": 0}}
    frames = [{"t": 2.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **arrows}}]
    code = (
        f"plan = robot.preview({frames!r})\n"
        f"result = robot.move({frames!r})\n"
        "import json\n"
        "print(json.dumps({'columns': plan.columns, 'end': plan.end['arm'],"
        " 'last': plan.path[-1].tolist(), 'pose': result.arm['pose']}))"
    )
    async with code_env(world, tmp_path, settings={"rotation": "axes"}) as run:
        agent, _ = await run(cell(code))

    seen = json.loads(replies(agent)[0].text)
    assert seen["columns"] == [
        "arm.x", "arm.y", "arm.z",
        "arm.fingers.x", "arm.fingers.y", "arm.fingers.z",
        "arm.jaw.x", "arm.jaw.y", "arm.jaw.z",
        "gripper.grip",
    ]  # fmt: skip
    for shown in (seen["end"], seen["pose"]):
        assert shown["fingers"] == pytest.approx(arrows["fingers"], abs=0.01)
        assert shown["jaw"] == pytest.approx(arrows["jaw"], abs=0.01)
    last = dict(zip(seen["columns"], seen["last"], strict=True))
    assert last["arm.fingers.z"] == pytest.approx(-1.0, abs=0.01)


async def test_a_preview_as_the_first_call_under_offsets_plans_from_the_start_orientation(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = (
        f"plan = robot.preview({REACH!r})\n"
        f"result = robot.move({REACH!r})\n"
        "import json\n"
        "print(json.dumps({'ok': plan.ok, 'reason': plan.reason, 'end': plan.end['arm'],"
        " 'pose': result.arm['pose']}))"
    )
    async with code_env(world, tmp_path, settings={"rotation": "offsets"}) as run:
        agent, _ = await run(cell(code))

    seen = json.loads(replies(agent)[0].text)
    assert seen["ok"], seen["reason"]
    assert seen["end"]["roll"] == pytest.approx(seen["pose"]["roll"], abs=0.1)


async def test_a_preview_after_done_says_no_more_moves_are_accepted(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            ("done", {"reason": "finished", "note": None}),
            cell(f"plan = robot.preview({REACH!r})\n(plan.ok, plan.reason)"),
        )

    assert (
        replies(agent)[1].text
        == "Out: (False, 'you already called done. No more moves are accepted.')"
    )


async def test_a_too_fast_lift_is_stretched_to_the_veto_minimum_and_then_moves(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = f"""
robot.move({REACH!r})
frames = [{{"t": 0.1, "arm": {{"z": 0.15}}}}]
plan = robot.preview(frames)
print("preview", plan.ok, plan.min_duration_s)
frames[0]["t"] = plan.min_duration_s
again = robot.preview(frames)
print("stretched", again.ok)
result = robot.move(frames)
print("moved", result.status)
"""
    async with code_env(world, tmp_path, task=LIFT_TASK) as run:
        agent, _ = await run(cell(code))

    out = replies(agent)[0]
    lines = out.text.splitlines()
    assert lines[0].startswith("preview False ")
    assert lines[1:] == ["stretched True", "moved completed"], out.text
    assert out.body["parts"]["arm"]["pose"]["z"] == pytest.approx(0.15, abs=0.01)
    assert world.results[0]["robot_calls"]["rejected"] == 0


async def test_with_the_setting_off_robot_preview_does_not_exist(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = """
print(hasattr(robot, 'preview'), 'preview' in dir(robot), 'preview' in robot.__dir__())
try:
    robot.preview([])
except AttributeError as error:
    print(error)
try:
    robot._call('preview', keyframes=[])
except robot.MoveError as error:
    print(error.reason)
"""
    async with code_env(world, tmp_path, settings={"preview": False}) as run:
        agent, _ = await run(cell(code), cell("open('MANUAL.md').read()"))

    assert replies(agent)[0].text.splitlines() == [
        "False False False",
        "'robot' has no attribute 'preview'",
        "the robot has no request 'preview'",
    ]
    assert "preview" not in replies(agent)[1].text
    assert "preview" not in manual_text(read_code_settings({"preview": False}, {}))
    assert "robot.preview(keyframes)" in manual_text(read_code_settings({}, {}))


async def test_the_setting_defaults_on_and_comes_from_rua_cc_preview() -> None:
    assert read_code_settings({}, {})["preview"] is True
    assert read_code_settings({}, {"RUA_CC_PREVIEW": "0"})["preview"] is False
    assert read_code_settings({}, {"RUA_CC_PREVIEW": "yes"})["preview"] is True
    assert read_code_settings({}, {"RUA_CP_PREVIEW": "0"})["preview"] is True
    with pytest.raises(ValueError, match=r"RUA_CC_PREVIEW='maybe'"):
        read_code_settings({}, {"RUA_CC_PREVIEW": "maybe"})
    assert "preview" in REQUESTS
    assert not REQUESTS["preview"].enabled(read_code_settings({"preview": False}, {}))


async def test_the_python_tool_names_preview_only_when_it_is_served(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("1"))
    assert "`robot.preview(keyframes)`" in agent.descriptions["python"]

    (tmp_path / "b").mkdir()
    async with code_env(CodeWorld(), tmp_path / "b", settings={"preview": False}) as run:
        agent, _ = await run(cell("1"))
    assert "preview" not in agent.descriptions["python"]
