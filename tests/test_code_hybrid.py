"""Hybrid Code Control: the `move` tool and code cells share one robot, recording and turn."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from rua.code import control, manual_text, read_code_settings
from rua.code.agent import overview

from .code_rig import CodeAgent, CodeWorld, Reply, cell, code_env, replies
from .cube_sim import LIFT_TASK, cube_embodiment
from .rig import World, drive
from .sims import filled, move

if TYPE_CHECKING:
    from pathlib import Path

    from hud import Run
    from hud.capabilities import MCPClient

HYBRID = read_code_settings({"hybrid": True, "rotation": "euler"}, {})
DOWN = {"roll": 180, "pitch": 0, "yaw": 0}
ABOVE = {"t": 2.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}, "gripper": 0.0}
LOWER = {"t": 1.0, "arm": {"z": 0.05}}
CLOSE = {"t": 1.0, "gripper": 1.0}
RAISE = {"t": 1.0, "arm": {"z": 0.12}}
GRIP_COLUMN = 6


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


def folder(path: Path, name: str) -> Path:
    (path / name).mkdir()
    return path / name


def body_of(result: Any) -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(result.content[0].text))


async def test_hybrid_adds_the_move_tool_to_the_tool_list_and_off_leaves_it_out(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, folder(tmp_path, "on"), settings=HYBRID) as run:
        on, _ = await run(cell("1"))
    async with code_env(CodeWorld(), folder(tmp_path, "off")) as run:
        off, _ = await run(cell("1"))

    assert on.tools == {"python", "move", "done"}
    assert off.tools == {"python", "done"}
    assert "keyframes" in on.schemas["move"]["properties"]
    assert on.descriptions["move"].startswith("Move the robot")


async def test_move_calls_and_robot_move_in_a_cell_share_one_recording_in_call_order(
    world: CodeWorld, tmp_path: Path
) -> None:
    direct = World(embodiment=cube_embodiment())
    await drive(direct, folder(tmp_path, "direct"), move(ABOVE), move(LOWER), move(CLOSE))
    async with code_env(world, folder(tmp_path, "code"), settings=HYBRID) as run:
        agent, _ = await run(
            move(ABOVE),
            cell(f"robot.move([{LOWER!r}]).status"),
            move(CLOSE),
        )

    assert len(direct.actions) == 30 + 15 + 15
    np.testing.assert_array_equal(np.array(world.actions), np.array(direct.actions))
    assert world.control is not None
    assert len(world.control.recording.ticks) == len(direct.actions)
    tool, _, last = agent.results
    assert [body_of(tool)["steps"], replies(agent)[1].body["steps"], body_of(last)["steps"]] == [
        30,
        15,
        15,
    ]
    assert replies(agent)[1].text == "Out: 'completed'"


async def test_a_part_a_move_leaves_out_holds_what_the_other_interface_set(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=HYBRID) as run:
        await run(
            move(ABOVE),
            cell(f"robot.move([{CLOSE!r}])"),
            move(LOWER),
            cell(f"robot.move([{RAISE!r}])"),
        )

    grip = np.array(world.actions)[:, GRIP_COLUMN]
    assert grip[30 - 1] == pytest.approx(0.0, abs=1e-6)
    assert grip[30 + 15 - 1] == pytest.approx(1.0)
    np.testing.assert_allclose(grip[30 + 15 :], grip[30 + 15 - 1])
    assert len(grip) == 30 + 15 + 15 + 15


async def test_tool_and_code_moves_alternate_omitted_parts_hold_and_a_bad_step_plays_no_tick(
    world: CodeWorld, tmp_path: Path
) -> None:
    steps = (
        "before = robot.observe().step\n"
        "try:\n"
        "    robot.step({'gripper': 2.0})\n"
        "except robot.Refused as error:\n"
        "    print(error.reason)\n"
        "robot.step({})\n"
        "(before, robot.observe().step)"
    )
    settings = {**HYBRID, "step": True}
    async with code_env(world, tmp_path, settings=settings) as run:
        agent, _ = await run(
            move(ABOVE), cell(f"robot.move([{CLOSE!r}])"), move(LOWER), cell(steps)
        )

    actions = np.array(world.actions)
    assert len(actions) == 30 + 15 + 15 + 1
    arm, grip = actions[:, :GRIP_COLUMN], actions[:, GRIP_COLUMN]
    np.testing.assert_allclose(arm[30:45], np.repeat(arm[29:30], 15, axis=0), atol=1e-3)
    np.testing.assert_allclose(grip[45:], 1.0)
    np.testing.assert_allclose(arm[60], arm[59], atol=1e-3)
    out = replies(agent)[-1]
    assert out.text.splitlines()[0] == "gripper: 2.0 is greater than the maximum of 1"
    assert out.text.splitlines()[-1] == "Out: (60, 61)"


class Racing(CodeAgent):
    """An agent that sends ``move`` while a long cell is running, as parallel tool calls do."""

    def __init__(self, cell_code: str, *, then: dict[str, Any], after_s: float) -> None:
        super().__init__()
        self.cell_code, self.then, self.after_s = cell_code, then, after_s
        self.finished: list[str] = []

    async def __call__(self, run: Run) -> None:
        client = cast("MCPClient", await run.client.open("control"))
        schemas = {tool.name: tool.inputSchema for tool in await client.list_tools()}

        async def call(name: str, arguments: dict[str, Any]) -> None:
            self.results.append(await client.call_tool(name, filled(schemas[name], arguments)))
            self.finished.append(name)

        python = asyncio.create_task(call("python", {"code": self.cell_code}))
        await asyncio.sleep(self.after_s)
        await call("move", self.then)
        await python
        run.trace.content = "done"


async def test_a_move_call_during_a_running_cell_waits_for_the_cell(
    world: CodeWorld, tmp_path: Path
) -> None:
    direct = World(embodiment=cube_embodiment())
    await drive(direct, folder(tmp_path, "direct"), move(ABOVE), move(CLOSE), move(LOWER))
    cell_code = f"import time\nrobot.move([{ABOVE!r}])\ntime.sleep(2.5)\nrobot.move([{CLOSE!r}])\n"
    agent = Racing(cell_code, then=move(LOWER)[1], after_s=1.0)
    async with code_env(world, folder(tmp_path, "code"), settings=HYBRID) as run:
        await run.play(agent)

    assert agent.finished == ["python", "move"]
    np.testing.assert_array_equal(np.array(world.actions), np.array(direct.actions))
    assert world.control is not None
    assert world.control.move_tool_calls == 1


async def test_a_cell_sent_while_a_move_call_plays_starts_after_it(
    world: CodeWorld, tmp_path: Path
) -> None:
    direct = World(embodiment=cube_embodiment())
    await drive(direct, folder(tmp_path, "direct"), move(ABOVE), move(LOWER))

    class Other(Racing):
        async def __call__(self, run: Run) -> None:
            client = cast("MCPClient", await run.client.open("control"))
            schemas = {tool.name: tool.inputSchema for tool in await client.list_tools()}
            slow = asyncio.create_task(
                client.call_tool("move", filled(schemas["move"], move(ABOVE)[1]))
            )
            await asyncio.sleep(0.05)
            self.results.append(
                await client.call_tool(
                    "python", filled(schemas["python"], {"code": f"robot.move([{LOWER!r}])"})
                )
            )
            await slow
            run.trace.content = "done"

    async with code_env(world, folder(tmp_path, "code"), settings=HYBRID) as run:
        await run.play(Other("", then={}, after_s=0))

    np.testing.assert_array_equal(np.array(world.actions), np.array(direct.actions))


async def test_a_refused_and_a_vetoed_move_call_reply_with_the_reason_and_play_nothing(
    world: CodeWorld, tmp_path: Path
) -> None:
    direct = World(embodiment=cube_embodiment())
    told, _ = await drive(
        direct, folder(tmp_path, "direct"), move({"t": 1.0, "gripper": 2.0}), move(CLOSE)
    )
    async with code_env(world, folder(tmp_path, "code"), settings=HYBRID) as run:
        agent, _ = await run(
            move({"t": 1.0, "gripper": 2.0}),
            move({"t": 0.05, "arm": {"z": 0.3}}),
            ("move", {"keyframes": "not a list", "note": None}),
            cell("1"),
        )

    refused, fast, invalid = (body_of(result) for result in agent.results[:3])
    assert refused == told.bodies()[0]
    assert refused["status"] == "refused" and fast["status"] == "vetoed"
    assert invalid["status"] == "refused"
    assert not world.actions
    assert replies(agent)[3].body["steps"] == 0
    assert world.results[0]["move_tool_calls"] == 3


async def test_the_move_tool_replies_with_the_cameras_after_a_cell_moved(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=HYBRID) as run:
        agent, _ = await run(cell(f"robot.move([{ABOVE!r}])"), move(LOWER))

    kinds = [block.type for block in agent.results[1].content]
    assert kinds.count("image") == 2
    assert world.results[0]["move_tool_calls"] == 1


async def test_a_cell_is_stamped_with_all_the_video_its_moves_played_and_a_move_call_with_its_own(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings={**HYBRID, "video_native": True}) as run:
        agent, _ = await run(
            move(ABOVE),
            cell(f"robot.move([{LOWER!r}]); robot.move([{CLOSE!r}]).status"),
            cell("robot.observe()['step']"),
        )

    cameras = ["observation/front", "observation/wrist"]
    assert [(result.meta or {}).get("hud/video") for result in agent.results] == [
        {"t0": 0, "t1": 2_066_666, "fps": 15, "cameras": cameras},
        {"t0": 2_066_666, "t1": 4_066_666, "fps": 15, "cameras": cameras},
        None,
    ]
    assert agent.descriptions["python"].endswith(control.VIDEO_HINT)


async def test_the_episode_result_counts_each_tool_and_only_in_hybrid(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, folder(tmp_path, "on"), settings=HYBRID) as run:
        await run(move(ABOVE), cell(f"robot.move([{LOWER!r}])"), move(CLOSE))
        await run(cell("1"))
        await run(move(ABOVE))
    off_world = CodeWorld()
    async with code_env(off_world, folder(tmp_path, "off")) as run:
        await run(cell("1"))
    [off_result] = off_world.results

    first, second, third = world.results
    assert (first["cells"], first["move_tool_calls"], first["robot_calls"]["total"]) == (1, 2, 1)
    assert (second["cells"], second["move_tool_calls"]) == (1, 0)
    assert (third["cells"], third["move_tool_calls"]) == (0, 1)
    assert "move_tool_calls" not in off_result


async def test_mixed_tool_and_code_episode_lifts_the_cube_and_the_sim_grades_success(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=HYBRID, task=LIFT_TASK) as run:
        agent, trace = await run(
            cell("show(robot.observe().cameras['front'], 'before')"),
            move(ABOVE),
            cell(
                "robot.move([{'t': 2.0, 'arm': {'z': 0.02}}])\n"
                "robot.move([{'t': 1.0, 'gripper': 1.0}])"
            ),
            move({"t": 2.0, "arm": {"z": 0.12}}),
        )

    assert trace.reward == 1.0
    assert world.results[0]["success"] is True
    assert (world.results[0]["cells"], world.results[0]["move_tool_calls"]) == (2, 2)
    first: Reply = replies(agent)[0]
    assert len(first.images) == 1


def test_hybrid_is_read_from_rua_cc_hybrid_and_a_bad_value_names_itself() -> None:
    assert read_code_settings({}, {})["hybrid"] is False
    assert read_code_settings({}, {"RUA_CC_HYBRID": "1"})["hybrid"] is True
    assert read_code_settings({}, {"RUA_CC_HYBRID": "off"})["hybrid"] is False
    with pytest.raises(ValueError, match="RUA_DC_HYBRID"):
        read_code_settings({}, {"RUA_DC_HYBRID": "1"})
    with pytest.raises(ValueError, match="RUA_CC_HYBRID='maybe'"):
        read_code_settings({}, {"RUA_CC_HYBRID": "maybe"})


def test_the_prompt_and_manual_name_the_move_tool_only_in_hybrid() -> None:
    spec = cube_embodiment().spec()

    assert "`move`" not in overview(read_code_settings({}, {}), spec)
    assert "tool `move`" in overview(HYBRID, spec)
    assert "starts where the other stopped" in overview(HYBRID, spec)
    assert "The `move` tool beside code" not in manual_text(read_code_settings({}, {}))
    assert "The `move` tool beside code" in manual_text(HYBRID)


async def test_a_move_call_that_waits_for_a_long_cell_sends_heartbeats(
    world: CodeWorld, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beats: list[str] = []

    async def beat(message: str) -> None:
        beats.append(message)

    monkeypatch.setattr(control, "HEARTBEAT_S", 0.4)
    monkeypatch.setattr(control, "_heartbeat", beat)
    agent = Racing("import time\ntime.sleep(1.6)", then=move(LOWER)[1], after_s=0.1)
    async with code_env(world, tmp_path, settings=HYBRID) as run:
        await run.play(agent)

    waiting = [beat for beat in beats if beat.startswith("a cell is still running")]
    assert len(waiting) >= 2
    assert agent.finished == ["python", "move"]
