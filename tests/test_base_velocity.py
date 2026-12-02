"""A part commanded by velocity, driven through direct control on a fake wheeled base.

The core serves a ``base_vel`` part before any real base exists: the velocity ramps linearly
from the last command, holds the last keyframe's value until a later call changes it, and the
dimension's ``max_accel`` limits its acceleration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hud import Task
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.direct import Dim, DirectControl, Part, RobotSpec

from .sims import Arm, ScriptedLLM, arm_env, contract, move

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from rua.direct.curve import Curve

ACCELERATION = 0.5


class Wheels:
    """One ``base_vel`` part, ``vx`` (m/s) and ``wz`` (rad/s), played straight into the action."""

    def spec(self) -> RobotSpec:
        dims = (
            Dim("vx", "m/s", -0.5, 0.5, max_accel=ACCELERATION),
            Dim("wz", "rad/s", -2.0, 2.0, max_accel=2.0),
        )
        return RobotSpec("simple_mobile_base", "base_vel", (Part("base", "base_vel", dims),))

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[str, NDArray[np.float64]]:
        return {"base": np.asarray(state["observation/state"], dtype=np.float64).reshape(-1)}

    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        return {}

    def realize(
        self, curve: Curve, measured: Mapping[str, NDArray[np.float64]]
    ) -> NDArray[np.float64]:
        return curve.poses


class Holonomic(Wheels):
    """``Wheels`` with ``vx`` and ``vy``, one linear group with a shared acceleration limit."""

    def spec(self) -> RobotSpec:
        dims = (
            Dim("vx", "m/s", -0.5, 0.5, max_accel=1.0),
            Dim("vy", "m/s", -0.5, 0.5, max_accel=1.0),
        )
        return RobotSpec("simple_mobile_base", "base_vel", (Part("base", "base_vel", dims),))


class WheelsOnATrunk(Wheels):
    """``Wheels`` that also reports a trunk no part commands."""

    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        return {"base": {"pose_odom": {"x": 0.1}}, "trunk": {"orientation": {"roll": 2.0}}}


def lag(sim: Arm, action: NDArray[np.float64]) -> NDArray[np.float64]:
    return sim.state + 0.3 * (action - sim.state)


async def drive(
    *calls: Any,
    embodiment: Wheels | None = None,
    follow: Callable[[Arm, NDArray[np.float64]], NDArray[np.float64]] | None = None,
    home: list[float] | None = None,
) -> tuple[Arm, ScriptedLLM]:
    sim = Arm(contract("joint_pos", [-0.5, -2.0], [0.5, 2.0], ["vx", "wz"]), home, follow)
    agent = ScriptedLLM(*calls)
    async with arm_env(sim, DirectControl(embodiment or Wheels())) as env:
        await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
    return sim, agent


async def test_the_tool_offers_one_base_part_with_velocity_dimensions() -> None:
    _, agent = await drive(move({"t": 1.0, "base": {"vx": 0.4}}))

    keyframe = agent.schemas["move"]["properties"]["keyframes"]["items"]["properties"]
    assert sorted(keyframe) == ["base", "t"]
    assert sorted(keyframe["base"]["properties"]) == ["vx", "wz"]
    assert keyframe["base"]["properties"]["vx"]["maximum"] == 0.5


async def test_a_velocity_ramps_linearly_from_rest_and_holds_the_last_keyframes_value() -> None:
    sim, agent = await drive(move({"t": 2.0, "base": {"vx": 0.5}}))

    rows = np.array(sim.actions)
    assert len(rows) == 20
    np.testing.assert_allclose(rows[:, 0], np.linspace(0.025, 0.5, 20), atol=1e-9)
    np.testing.assert_allclose(rows[:, 1], 0.0)
    (body,) = agent.bodies()
    assert body["status"] == "completed"
    assert body["parts"]["base"]["vel_base"]["vx"] == pytest.approx(0.5, abs=1e-3)


async def test_a_ramp_too_steep_for_the_acceleration_limit_is_vetoed_with_a_time() -> None:
    sim, agent = await drive(move({"t": 0.5, "base": {"vx": 0.5}}))

    (body,) = agent.bodies()
    assert (body["status"], body["steps"]) == ("vetoed", 0)
    assert body["reason"].startswith("base, keyframe 1: vx")
    assert "accelerates too hard" in body["reason"]
    assert "at least 1.01 s" in body["reason"]
    assert sim.actions == []


async def test_a_readout_of_no_part_shows_under_state_and_a_part_readout_in_its_part() -> None:
    _, agent = await drive(move({"t": 1.0, "base": {"vx": 0.2}}), embodiment=WheelsOnATrunk())

    (body,) = agent.bodies()
    assert body["parts"]["base"]["pose_odom"] == {"x": 0.1}
    assert sorted(body["parts"]) == ["base"]
    assert body["state"] == {"trunk": {"orientation": {"roll": 2.0}}}


async def test_the_next_call_ramps_from_the_last_command() -> None:
    sim, _ = await drive(
        move({"t": 2.0, "base": {"vx": 0.5}}),
        move({"t": 1.0, "base": {"vx": 0.25}}),
    )

    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[20:, 0], np.linspace(0.475, 0.25, 10), atol=1e-9)


async def test_a_call_that_repeats_the_cruising_velocity_keeps_it_while_the_base_lags() -> None:
    sim, _ = await drive(
        move({"t": 2.0, "base": {"vx": 0.5}}),
        move({"t": 1.0, "base": {"vx": 0.5}}),
        move({"t": 1.0, "base": {"vx": 0.5}}),
        follow=lag,
    )

    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[19:, 0], 0.5, atol=1e-9)
    assert float(sim.state[0]) > 0.45


async def test_a_call_that_leaves_the_base_out_keeps_its_velocity() -> None:
    sim, agent = await drive(move({"t": 1.0, "base": {"vx": 0.4}}), move({"t": 1.0}))

    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[10:, 0], 0.4)
    assert agent.bodies()[1]["parts"]["base"]["vel_base"]["vx"] == pytest.approx(0.4, abs=1e-3)


async def test_a_call_that_names_one_dimension_keeps_the_others_velocity() -> None:
    sim, _ = await drive(
        move({"t": 2.0, "base": {"vx": 0.4, "wz": 30}}),
        move({"t": 1.0, "base": {"vx": 0.0}}),
    )

    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[20:, 1], np.radians(30))
    np.testing.assert_allclose(rows[20:, 0], np.linspace(0.36, 0.0, 10), atol=1e-9)


async def test_a_zero_velocity_stops_the_base_and_it_stays_stopped() -> None:
    sim, agent = await drive(
        move({"t": 2.0, "base": {"vx": 0.5}}),
        move({"t": 1.0, "base": {"vx": 0.0}}),
        move({"t": 1.0}),
    )

    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[20:30, 0], np.linspace(0.45, 0.0, 10), atol=1e-9)
    np.testing.assert_allclose(rows[30:, 0], 0.0)
    assert agent.bodies()[-1]["parts"]["base"]["vel_base"]["vx"] == pytest.approx(0.0, abs=1e-3)


async def test_a_keyframe_that_leaves_a_velocity_out_keeps_the_previous_keyframes() -> None:
    sim, _ = await drive(move({"t": 1.0, "base": {"vx": 0.4}}, {"t": 2.0}))

    rows = np.array(sim.actions)
    np.testing.assert_allclose(rows[10:, 0], 0.4)


async def test_a_base_never_commanded_stays_at_rest() -> None:
    sim, agent = await drive(move({"t": 1.0}))

    assert np.array(sim.actions)[:, :2].tolist() == [[0.0, 0.0]] * 10
    (body,) = agent.bodies()
    assert body["status"] == "completed"


async def test_a_ramp_at_the_limit_from_a_base_all_but_at_rest_plays() -> None:
    sim, agent = await drive(
        move({"t": 0.5, "base": {"vx": 0.0, "vy": 0.5}}), embodiment=Holonomic(), home=[0.02, 0.0]
    )

    assert agent.bodies()[0]["status"] == "completed"
    assert sim.actions[0].tolist() == pytest.approx([0.0, 0.1])


async def test_a_base_veto_names_the_linear_group_and_a_peak_that_reads_above_the_limit() -> None:
    call = move({"t": 0.5, "base": {"vx": 0.012, "vy": 0.5}})
    _, agent = await drive(call, embodiment=Holonomic())

    (body,) = agent.bodies()
    assert body["status"] == "vetoed"
    assert body["reason"].startswith("base, keyframe 1: linear accelerates too hard")
    assert "peak 1.0003 against a limit of 1 " in body["reason"]
