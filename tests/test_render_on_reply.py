"""Reply-only moves must keep actions, scoring ticks and the actual final view."""

from contextlib import contextmanager

import numpy as np
import pytest

from rua.capabilities import RobotClient
from rua.direct import read_settings

from .cube_sim import STATE_KEY
from .rig import Logged, World, drive, pictures
from .sims import cube_sim, move
from .test_slots import serving
from .test_trace_reporting import frames_in, recorded

SWEEP = move({"t": 1.0, "arm": {"j1": 20}})
SPARSE = read_settings(environ={"RUA_DC_RENDER_ON_REPLY": "1"})


@pytest.fixture
def deferred(monkeypatch):
    # This env can skip its cameras without skipping the rest of the observation.
    def images(env):
        obs = env._observation()  # noqa: SLF001
        del obs[STATE_KEY]
        return obs

    @contextmanager
    def defer_images(env):
        with monkeypatch.context() as patch:
            patch.setattr(env, "_observation", lambda: {STATE_KEY: env.state()})
            yield lambda: images(env)

    monkeypatch.setattr(Logged, "defer_images", defer_images, raising=False)


@pytest.mark.parametrize("max_steps", [15, 7, 100])
async def test_same_reply_and_grading_even_when_truncated(world, tmp_path, deferred, max_steps):
    full = World()
    options = dict(reference="joint_abs", max_steps=max_steps)
    baseline, _ = await drive(full, tmp_path, SWEEP, **options)
    agent, trace = await drive(world, tmp_path, SWEEP, settings=SPARSE, **options)
    n = min(max_steps, 15)
    assert len(full.env.frames) == n + 1
    assert len(world.env.frames) == 2  # reset and final pose, even for an unexpected truncation
    assert len(world.control.recording.ticks) == n
    np.testing.assert_array_equal(world.actions, full.actions)
    assert agent.bodies() == baseline.bodies()
    for (_, expected), (_, actual) in zip(
        pictures(baseline.results[0]), pictures(agent.results[0]), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    observations, segments = recorded(trace)
    assert [o["tick"] for o in observations] == list(range(n + 1))
    assert frames_in(segments) == {"observation/front": n + 1, "observation/wrist": n + 1}


async def test_history_and_explicit_keyframes(world, tmp_path, deferred):
    watched = move({"t": 1.0, "arm": {"j1": 20}, "observe": True}, {"t": 2.0, "arm": {"j1": 0}})
    agent, _ = await drive(
        world, tmp_path, watched, reference="joint_abs", settings={**SPARSE, "observe": True}
    )
    assert len(world.env.frames) == 3
    assert agent.images() == [4]
    agent, _ = await drive(
        world, tmp_path, SWEEP, reference="joint_abs", settings={**SPARSE, "frame_history": (-3, 0)}
    )
    assert len(world.env.frames) == 16
    assert agent.images() == [4]


async def test_the_lead_is_drawn_before_each_view_of_the_reply(world, tmp_path, deferred):
    watched = move({"t": 1.0, "arm": {"j1": 20}, "observe": True}, {"t": 2.0, "arm": {"j1": 0}})
    settings = {**SPARSE, "observe": True}
    baseline, _ = await drive(World(), tmp_path, watched, reference="joint_abs", settings=settings)
    agent, _ = await drive(
        world, tmp_path, watched, reference="joint_abs", settings={**settings, "render_lead": 4}
    )
    assert len(world.env.frames) == 1 + 2 * (4 + 1)
    assert agent.bodies() == baseline.bodies()
    for (_, expected), (_, actual) in zip(
        pictures(baseline.results[0]), pictures(agent.results[0]), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)


async def test_unsupported_environment_keeps_all_views(world, tmp_path):
    agent, _ = await drive(world, tmp_path, SWEEP, reference="joint_abs", settings=SPARSE)
    assert len(world.env.frames) == 16
    assert agent.images() == [2]


async def test_reconnect_and_tick_limit_render_the_current_pose(tmp_path, deferred):
    env = Logged(reference="joint_abs")
    sim = cube_sim(tmp_path, lambda: env, reference="joint_abs")
    async with serving(sim) as (_, endpoint, robot):
        await endpoint.reset(max_ticks=2)
        for tick in (1, 2):
            client = await RobotClient.connect(robot)
            try:
                current = await client.get_observation()
                assert "observation/front" in current["data"]
                assert len(env.frames) == tick
                action = np.zeros(env.action_space.shape)
                action[0] = tick * 0.1
                await client.send_action(action, render=False)
                obs = await client.get_observation()
                assert obs["terminated"] == (tick == 2)
                assert ("observation/front" in obs["data"]) == (tick == 2)
            finally:
                await client.close()
        assert len(env.frames) == 3
        assert (await endpoint.result())["ended_by"] == "max_ticks"


async def test_settling_keeps_the_final_hold_and_its_view(world, tmp_path, deferred):
    baseline, _ = await drive(
        World(), tmp_path, SWEEP, reference="joint_abs", settings=read_settings({"settle": True})
    )
    agent, _ = await drive(
        world, tmp_path, SWEEP, reference="joint_abs", settings={**SPARSE, "settle": True}
    )
    assert agent.bodies() == baseline.bodies()
    assert agent.bodies()[0]["settle"] == "arrived"
    assert len(world.env.frames) == 2 + len(world.actions) - 15
    for (_, expected), (_, actual) in zip(
        pictures(baseline.results[0]), pictures(agent.results[0]), strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
