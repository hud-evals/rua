"""``robot.step``: one checked control tick per call, on the YAM sim and on small fake robots."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from rua.embodiments.yam import STATE_KEY, YamEmbodiment
from rua.environment.code import CodeControl, CodeSettings
from rua.environment.control import Dim, Part, RobotSpec
from tests.conftest import ROBOT_STEP_SCHEMA, steps

from .code_rig import CodeWorld, Runner, cell, code_env, replies
from .sims import Arm, contract, delayed, lag, sim_env
from .test_base_velocity import Wheels

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping
    from pathlib import Path

    from numpy.typing import NDArray

    from rua.environment.control.curve import Curve

STEP = CodeSettings(step=True)
DOWN = {"roll": 180, "pitch": 0, "yaw": 0}
OVER_CUBE = [{"t": 2.0, "arm": {"x": 0.35, "y": 0.0, "z": 0.15, **DOWN}, "gripper": 0.0}]


@pytest.fixture
def world() -> CodeWorld:
    return CodeWorld()


class Slider:
    """One position part, ``q`` in metres, with a speed limit and an acceleration limit."""

    def __init__(self, speed: float = 0.6, accel: float = float("inf")) -> None:
        dim = Dim("q", "m", -1.0, 1.0, speed, accel)
        self._spec = RobotSpec("single_arm", "joint_abs", (Part("slide", "joint_abs", (dim,)),))

    def spec(self) -> RobotSpec:
        return self._spec

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[str, NDArray[np.float64]]:
        return {"slide": np.asarray(state["observation/state"], dtype=np.float64).reshape(-1)}

    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        return {}

    def realize(
        self, curve: Curve, measured: Mapping[str, NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        return curve.poses


@asynccontextmanager
async def fake_env(
    sim: Arm, embodiment: Any, tmp_path: Path, settings: CodeSettings
) -> AsyncGenerator[tuple[Runner, CodeControl]]:
    """A fake robot with Code Control, one episode per ``run`` call."""
    control = CodeControl(embodiment, settings=settings, workspace_root=tmp_path / "workspaces")
    async with sim_env(sim, "arm", control=control) as (env, endpoint):

        @env.template()
        async def reach() -> Any:
            ep = await endpoint.reset()
            yield {"prompt": ep["prompt"]}
            yield await endpoint.result()

        yield Runner(env), control


def slider_sim(follow: Any = None) -> Arm:
    return Arm(contract("joint_pos", [-1.0], [1.0], ["q"]), [0.0], follow)


class SlowWheels(Arm):
    """A base whose tick takes 20 ms, so a long move is still playing when a cell times out."""

    def step(self, action: Any) -> None:
        time.sleep(0.02)
        super().step(action)


def wheels_sim() -> Arm:
    return Arm(contract("joint_pos", [-0.5, -2.0], [0.5, 2.0], ["vx", "wz"]))


async def test_one_step_plays_exactly_one_tick_and_records_it(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path, settings=STEP) as run:
        agent, _ = await run(
            cell(
                "z = robot.observe().state['arm']['pose']['z']\n"
                "result = robot.step({'arm': {'z': z + 0.002}})\n"
                "[type(result).__name__, result.step, result.ended]"
            )
        )

    out = replies(agent)[0]
    assert out.text == "Out: ['StepResult', 1, False]"
    assert (out.body["steps"], out.body["elapsed_s"]) == (1, round(1 / 15, 2))
    assert len(world.actions) == 1
    assert world.control is not None
    assert len(world.control.recording.ticks) == 1


async def test_each_step_and_move_of_a_cell_is_recorded_as_a_request_on_the_trace(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = (
        "z = robot.observe().state['arm']['pose']['z']\n"
        "robot.step({'arm': {'z': z + 0.002}})\n"
        "try:\n"
        "    robot.step({'arm': {'z': z + 0.1}})\n"
        "except robot.Vetoed:\n"
        "    pass\n"
        "robot.move([{'t': 1.0, 'arm': {'z': z + 0.02}}]).steps"
    )
    async with code_env(world, tmp_path, settings=STEP) as run:
        agent, trace = await run(cell(code))

    assert replies(agent)[0].text.endswith("Out: 15")
    requests = [
        (p["tick"], p["status"], p["played"])
        for p in steps(trace.trace_id, schema=ROBOT_STEP_SCHEMA)
        if p.get("source") == "inference"
    ]
    assert requests == [(0, "completed", 1), (1, "vetoed", 0), (1, "completed", 15)]


async def test_a_step_over_the_speed_limit_raises_plays_nothing_and_names_the_largest_change(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = (
        "z = robot.observe().state['arm']['pose']['z']\n"
        "try:\n"
        "    robot.step({'arm': {'z': z + 0.1}})\n"
        "except robot.Vetoed as error:\n"
        "    print(error.reason)\n"
        "robot.step({'arm': {'z': z + 0.03}}).step"
    )
    async with code_env(world, tmp_path, settings=STEP) as run:
        agent, _ = await run(cell(code))

    out = replies(agent)[0]
    reason = out.text.splitlines()[0]
    assert reason == (
        "arm: position changes by 0.1 m in one step, past the limit of 0.5 m/s. "
        "The largest change one step allows is 0.03333 m."
    )
    assert "segment" not in reason and "keyframe" not in reason and "t=" not in reason
    assert out.text.endswith("Out: 1")
    assert len(world.actions) == 1


@pytest.mark.parametrize(
    ("targets", "kind", "text"),
    [
        ({"arm": {"z": 5.0}}, "Refused", "arm/z: 5.0 is greater than the maximum"),
        ({"gripper": 2.0}, "Refused", "gripper: 2.0 is greater than the maximum"),
        ({"t": 1.0, "arm": {"z": 0.2}}, "Refused", "a step takes no t"),
        ({"leg": {"z": 0.2}}, "Refused", "leg"),
        ({"arm": {"x": 0.35, "y": 0.0, "z": 0.8, **DOWN}}, "Vetoed", "arm"),
    ],
)
async def test_a_bad_step_raises_with_a_reason_and_plays_nothing(
    world: CodeWorld, tmp_path: Path, targets: dict[str, Any], kind: str, text: str
) -> None:
    code = (
        "try:\n"
        f"    robot.step({targets!r})\n"
        "except robot.MoveError as error:\n"
        "    print(type(error).__name__, error.reason)\n"
    )
    async with code_env(world, tmp_path, settings=STEP) as run:
        agent, _ = await run(cell(code))

    out = replies(agent)[0]
    assert out.text.startswith(kind)
    assert text in out.text
    assert out.body["steps"] == 0
    assert world.actions == []


async def test_a_step_that_reverses_a_fast_motion_in_one_tick_raises_on_acceleration(
    tmp_path: Path,
) -> None:
    sim = slider_sim()
    code = (
        "robot.step({'slide': {'q': 0.02}})\n"
        "robot.step({'slide': {'q': 0.06}})\n"
        "try:\n"
        "    robot.step({'slide': {'q': 0.02}})\n"
        "except robot.Vetoed as error:\n"
        "    print(error.reason)\n"
        "robot.step({'slide': {'q': 0.10}}).step"
    )
    async with fake_env(sim, Slider(speed=1.0, accel=4.0), tmp_path, STEP) as (run, _):
        agent, _ = await run(cell(code))

    out = replies(agent)[0]
    assert out.text.splitlines()[0] == (
        "slide: q accelerates too hard. Its speed would change by 0.8 m/s in one step, past "
        "the limit of 4 m/s\u00b2. The largest change of speed one step allows is 0.4 m/s, "
        "from the previous step's speed."
    )
    assert out.text.endswith("Out: 3")
    assert [row[0] for row in sim.actions] == pytest.approx([0.02, 0.06, 0.10])


async def test_the_speed_check_uses_the_previous_command_when_the_robot_lags(
    tmp_path: Path,
) -> None:
    sim = slider_sim(lag(0.3))
    code = (
        "for target in (0.05, 0.10, 0.15, 0.20):\n"
        "    robot.step({'slide': {'q': target}})\n"
        "try:\n"
        "    robot.step({'slide': {'q': 0.27}})\n"
        "except robot.Vetoed as error:\n"
        "    print('vetoed:', error.reason)\n"
    )
    async with fake_env(sim, Slider(speed=0.6), tmp_path, STEP) as (run, _):
        agent, _ = await run(cell(code))

    # The robot trails far behind its command, 0.20 against about 0.1, so a speed measured from
    # its position would have vetoed the second step already.
    assert sim.state[0] < 0.12
    assert replies(agent)[0].text.startswith("vetoed: slide: q changes by 0.07 m in one step")
    assert [row[0] for row in sim.actions] == pytest.approx([0.05, 0.10, 0.15, 0.20])


async def test_a_part_a_step_leaves_out_keeps_its_last_command(
    world: CodeWorld, tmp_path: Path
) -> None:
    code = (
        "robot.step({'gripper': 0.1})\n"
        "z = robot.observe().state['arm']['pose']['z']\n"
        "robot.step({'arm': {'z': z + 0.002}})\n"
        "robot.step({})"
    )
    async with code_env(world, tmp_path, settings=STEP) as run:
        await run(cell(code))

    grips = [row[6] for row in world.actions]
    assert grips[0] == grips[1] == grips[2] == pytest.approx(0.041 * 0.9)
    assert world.actions[2][:6] == pytest.approx(world.actions[1][:6], abs=1e-3)


@pytest.mark.parametrize(
    "ending",
    [
        "pass",
        "raise ValueError('boom')",
        "import time\ntime.sleep(60)",
    ],
    ids=["returns", "raises", "times out"],
)
async def test_a_velocity_part_keeps_its_velocity_and_is_at_zero_after_the_cell_ends(
    tmp_path: Path, ending: str
) -> None:
    sim = wheels_sim()
    code = (
        "for _ in range(5):\n"
        "    robot.step({'base': {'vx': 0.04 * (_ + 1)}})\n"
        "for _ in range(3):\n"
        "    robot.step({})\n"
        f"{ending}\n"
    )
    settings = CodeSettings(step=True, cell_timeout_s=2.0)
    async with fake_env(sim, Wheels(), tmp_path, settings) as (run, control):
        agent, _ = await run(cell(code), cell("robot.observe().state"))

    vx = [row[0] for row in sim.actions]
    assert vx[:8] == pytest.approx([0.04, 0.08, 0.12, 0.16, 0.20, 0.20, 0.20, 0.20])
    assert vx[8:] == pytest.approx([0.15, 0.10, 0.05, 0.0])
    assert vx[-1] == 0.0
    first, second = replies(agent)
    assert first.body["steps"] == 12
    assert second.body["steps"] == 0
    assert len(control.recording.ticks) == 12


async def test_a_cell_that_ends_on_a_zero_step_still_waits_for_a_late_base_to_stop(
    tmp_path: Path,
) -> None:
    sim = Arm(contract("joint_pos", [-0.5, -2.0], [0.5, 2.0], ["vx", "wz"]), follow=delayed(3))
    code = "for v in (0.04, 0.08, 0.04, 0.0):\n    robot.step({'base': {'vx': v}})"
    async with fake_env(sim, Wheels(), tmp_path, STEP) as (run, _):
        agent, _ = await run(cell(code))

    assert [row[0] for row in sim.actions][:4] == pytest.approx([0.04, 0.08, 0.04, 0.0])
    assert len(sim.actions) > 4
    assert abs(float(sim.state[0])) < 0.05 * 0.5
    assert replies(agent)[0].body["steps"] == len(sim.actions)


async def test_a_cell_that_only_moves_and_times_out_still_brakes_a_velocity_part(
    tmp_path: Path,
) -> None:
    sim = SlowWheels(contract("joint_pos", [-0.5, -2.0], [0.5, 2.0], ["vx", "wz"]))
    settings = CodeSettings(step=True, cell_timeout_s=1.0)
    async with fake_env(sim, Wheels(), tmp_path, settings) as (run, _):
        await run(cell("robot.move([{'t': 5.0, 'base': {'vx': 0.5}}])"))

    vx = [row[0] for row in sim.actions]
    assert max(vx) > 0.05
    assert vx[-1] == 0.0
    assert abs(float(sim.state[0])) < 0.05 * 0.5


async def test_with_the_flag_off_there_is_no_step_and_the_manual_does_not_mention_it(
    world: CodeWorld, tmp_path: Path
) -> None:
    async with code_env(world, tmp_path) as run:
        agent, _ = await run(
            cell(
                "[hasattr(robot, 'step'), 'step' in dir(robot)]\n"
                "try:\n    robot.step({})\nexcept AttributeError as error:\n    print(error)"
            ),
            cell("print(open('MANUAL.md').read())"),
        )

    first, manual = replies(agent)
    assert first.text == "'robot' has no attribute 'step'"
    assert "robot.step" not in manual.text


async def test_with_the_flag_on_the_manual_documents_step(world: CodeWorld, tmp_path: Path) -> None:
    async with code_env(world, tmp_path, settings=STEP) as run:
        agent, _ = await run(cell("print(open('MANUAL.md').read())\n'step' in dir(robot)"))

    assert "## `robot.step`" in replies(agent)[0].text
    assert replies(agent)[0].text.endswith("Out: True")


def test_the_flag_reads_rua_cc_step() -> None:
    assert CodeSettings.from_env({"RUA_CC_STEP": "1"}).step is True
    assert CodeSettings.from_env({}).step is False


class Drive(Arm):
    """A diff drive that follows its velocity command with a lag and integrates its odometry."""

    def __init__(self) -> None:
        spec = contract("joint_pos", [-0.5, -2.0], [0.5, 2.0], ["vx", "wz"])
        spec["features"]["observation/odom"] = {"role": "observation", "names": ["x"]}
        super().__init__(spec, follow=lag(0.6))
        self.x = 0.0

    def reset(self, **task_args: Any) -> str:
        self.x = 0.0
        return super().reset(**task_args)

    def step(self, action: Any) -> None:
        super().step(action)
        self.x += float(self.state[0]) / 10

    def get_observation(self) -> Any:
        data, done = super().get_observation()  # type: ignore[misc]
        data["observation/odom"] = np.array([[self.x]], dtype=np.float32)
        return data, done


class Odometer(Wheels):
    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        return {"base": {"pose_odom": {"x": float(np.asarray(state["observation/odom"])[0])}}}


DRIVE = """
target, slew, v = 1.0, 0.04, 0.0
for _ in range(300):
    x = robot.observe().state['base']['pose_odom']['x']
    error = target - x
    if abs(error) < 0.01 and abs(v) < 0.02:
        break
    wanted = max(-0.3, min(0.3, 2.0 * error))
    v += max(-slew, min(slew, wanted - v))
    robot.step({'base': {'vx': v}})
"""


async def test_a_cell_drives_one_metre_with_a_proportional_controller_and_leaves_the_base_at_rest(
    tmp_path: Path,
) -> None:
    sim = Drive()
    async with fake_env(sim, Odometer(), tmp_path, STEP) as (run, _):
        agent, _ = await run(cell(DRIVE), cell("robot.observe().state['base']"))

    assert sim.x == pytest.approx(1.0, abs=0.05)
    assert sim.actions[-1][0] == 0.0
    assert abs(float(sim.state[0])) < 0.05 * 0.5  # at rest as direct control counts it
    final = replies(agent)[1]
    assert final.text.startswith("Out: {")
    assert final.body["steps"] == 0
    assert abs(replies(agent)[0].body["parts"]["base"]["vel_base"]["vx"]) < 0.025


LOWER = """
z0 = robot.observe().state['arm']['pose']['z']
started = robot.observe().step
command, last, fell = z0, z0, 0.0
while True:
    command -= 0.002
    z = robot.step({'arm': {'z': command}}).state['arm']['pose']['z']
    fell += last - z
    if fell > 0.01 and last - z < 0.0003:
        break
    last = z
print(started, robot.observe().step)
"""


async def test_a_cell_lowers_the_hand_two_mm_a_tick_and_stops_within_three_ticks_of_contact(
    world: CodeWorld, tmp_path: Path
) -> None:
    pose = {"x": 0.2, "y": 0.2, "z": 0.1, **DOWN}
    async with code_env(world, tmp_path, settings=STEP) as run:
        agent, _ = await run(
            cell(f"robot.move([{{'t': 2.0, 'arm': {pose!r}, 'gripper': 0.0}}])"), cell(LOWER)
        )

    started, stopped = map(int, replies(agent)[1].text.split())
    assert world.control is not None
    ticks = world.control.recording.ticks
    embodiment = YamEmbodiment()
    heights = [
        float(
            embodiment.measure({STATE_KEY: np.asarray(tick.state["observation/state"])})["arm"][2]
        )
        for tick in ticks
    ]
    table = min(heights[started:])
    contact = next(k for k in range(started, len(heights)) if heights[k] <= table + 0.0005) + 1
    assert stopped == len(ticks)
    assert 0 <= stopped - contact <= 3
    assert 0.003 < table < 0.01
