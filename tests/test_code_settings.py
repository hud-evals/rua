"""Code Control's settings, the manual, the prompt and the tool surface that follow from them."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from rua.code import REQUESTS, CodeControl, manual_text, read_code_settings, sandbox
from rua.code.agent import overview as code_overview
from rua.direct import SETTINGS, overview
from rua.direct.rotation import GIMBAL_LOCK

from .code_rig import CodeWorld, cell, code_env, replies
from .cube_sim import cube_embodiment

if TYPE_CHECKING:
    from pathlib import Path


def test_the_defaults_are_the_plans() -> None:
    assert read_code_settings({}, {}) == {
        **SETTINGS,
        "sandbox": "auto",
        "sandbox_memory_mb": 4096,
        "sandbox_file_mb": 1024,
        "cell_timeout_s": 300.0,
        "output_chars": 20000,
        "max_images_per_cell": 8,
        "step": False,
        "hybrid": False,
        "segment_url": None,
        "track": False,
        "track_url": None,
        "learned_depth": False,
        "depth_url": None,
        "service_timeout_s": 60.0,
        "service_retries": 2,
        "preview": True,
    }


def test_settings_come_from_rua_cc_variables_and_direct_controls_rua_dc_ones() -> None:
    settings = read_code_settings(
        {},
        {
            "RUA_CC_CELL_TIMEOUT_S": "90",
            "RUA_CC_OUTPUT_CHARS": "5000",
            "RUA_CC_SANDBOX": "none",
            "RUA_DC_HINDSIGHT": "1",
            "RUA_CP_CELL_TIMEOUT_S": "1",
        },
    )

    assert settings["cell_timeout_s"] == 90.0
    assert settings["output_chars"] == 5000
    assert settings["sandbox"] == "none"
    assert settings["hindsight"] is True


def test_an_override_wins_over_its_variable_and_an_unknown_name_is_refused() -> None:
    assert read_code_settings({"sandbox": "none"}, {"RUA_CC_SANDBOX": "bwrap"})["sandbox"] == "none"
    with pytest.raises(ValueError, match="unknown setting 'sandboxx'"):
        read_code_settings({"sandboxx": "none"}, {})
    with pytest.raises(ValueError, match="RUA_CC_SANDBOXX is not a setting"):
        read_code_settings({}, {"RUA_CC_SANDBOXX": "none"})


@pytest.mark.parametrize(
    ("variable", "value", "message"),
    [
        ("RUA_CC_SANDBOX", "docker", r"RUA_CC_SANDBOX='docker'"),
        ("RUA_CC_CELL_TIMEOUT_S", "0", r"setting 'cell_timeout_s' must be positive, got 0.0"),
        ("RUA_CC_OUTPUT_CHARS", "many", r"RUA_CC_OUTPUT_CHARS='many'"),
    ],
)
def test_a_bad_variable_names_itself(variable: str, value: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        read_code_settings({}, {variable: value})


def test_code_control_refuses_observed_moments_it_cannot_show() -> None:
    with pytest.raises(ValueError, match="unset RUA_DC_OBSERVE for"):
        read_code_settings({}, {"RUA_DC_OBSERVE": "1"})
    with pytest.raises(ValueError, match="unset RUA_DC_OBSERVE for"):
        CodeControl(cube_embodiment(), settings={"observe": True})


def test_none_always_runs_as_none_and_auto_runs_as_what_resolves() -> None:
    assert CodeControl(cube_embodiment(), settings={"sandbox": "none"}).sandbox_mode == "none"
    assert CodeControl(cube_embodiment()).sandbox_mode == sandbox.resolve("auto")


def test_core_serves_three_requests_and_the_manual_has_its_basics() -> None:
    assert {"spec", "observe", "move"} <= set(REQUESTS)
    manual = manual_text(read_code_settings({}, {}))
    assert manual.startswith("# Controlling the robot with code")
    assert "robot.move(keyframes)" in manual


def test_the_prompt_names_the_tools_and_the_spec_and_no_budget() -> None:
    spec = cube_embodiment().spec()
    text = code_overview(read_code_settings({}, {}), spec)

    assert "- arm (ee_abs, base frame): x [-0.6, 0.6] m" in text
    assert "`python`" in text and "`done`" in text and "`MANUAL.md`" in text
    assert "`hindsight`" not in text
    assert "`hindsight`" in code_overview(read_code_settings({"hindsight": True}, {}), spec)
    assert "`done`" not in code_overview(read_code_settings({"notes": False}, {}), spec)
    assert not re.search(
        r"budget|\bturns?\b|remaining|time limit|simulated|wait",
        text.replace(GIMBAL_LOCK, ""),
        re.I,
    )
    assert overview(SETTINGS, spec, max_turns=5) != text


async def test_notes_follow_the_direct_control_setting(world: CodeWorld, tmp_path: Path) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("1"))
    assert "note" in agent.schemas["python"]["properties"]

    (tmp_path / "b").mkdir()
    quiet = {"notes": False}
    async with code_env(CodeWorld(), tmp_path / "b", settings=quiet) as run:
        agent, _ = await run(("python", {"code": "1"}))
    assert "note" not in agent.schemas["python"]["properties"]
    assert agent.tools == {"python", "view_image"}
    assert replies(agent)[0].text == "Out: 1"


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


async def test_robot_spec_prints_each_part_with_its_ranges_and_units_and_the_frames(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(cell("print(robot.spec)"))

    text = replies(agent)[0].text
    assert "- arm (ee_abs, base frame): x [-0.6, 0.6] m" in text
    assert "- gripper (grip): 0 (open) to 1 (closed)" in text
    assert "x forward, y left and z up" in text
    assert "Example, " in text


async def test_robot_spec_parts_name_the_arrows_under_the_axes_format(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = "import json\nprint(json.dumps(list(robot.spec.parts['arm']['dims'])))"
    async with code_env(world, tmp_path, settings={"rotation": "axes"}) as run:
        agent, _ = await run(cell(code))

    assert json.loads(replies(agent)[0].text) == ["x", "y", "z", "fingers", "jaw"]
