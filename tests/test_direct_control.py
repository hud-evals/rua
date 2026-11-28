"""Direct control on the YAM reference sim: each case is a whole rollout.

An in-process bridge serves ``YamReach`` over the ``openpi/0`` wire, an env publishes it plus
``DirectControl``'s ``mcp`` capability, and a scripted agent calls the tools through the
tunneled manifest binding. Every case asserts what the sim was commanded, what the agent was
told, and what it saw.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hud import Task
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.embodiments.yam import STATE_KEY, YamEmbodiment
from rua.embodiments.yam_sim import RATE, YamReach
from rua.environment import DirectControl
from rua.environment.control import Settings

from .sims import ScriptedLLM, arm_env, move, yam_sim

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from hud import Trace

pytestmark = pytest.mark.yam

CAMERAS = 2
SPEC_EXAMPLE = {
    "t": 4.0,
    "x": 0.40,
    "y": 0.10,
    "z": 0.12,
    "roll": 180,
    "pitch": 0,
    "yaw": 90,
    "grip": 1.0,
}


class Logged(YamReach):
    """``YamReach`` that keeps every action row it was sent.

    After ``shove_at`` rows, joint 1 reads 0.2 rad off its command, as if the arm were pushed.
    """

    def __init__(self, *, shove_at: int | None = None, **build: Any) -> None:
        super().__init__(**build)
        self.actions: list[np.ndarray] = []
        self.shove_at = shove_at
        self.shove = 0.0

    def _observation(self) -> dict[str, Any]:
        obs = super()._observation()
        obs["observation/state"][0] += self.shove
        return obs

    def step(self, action: Any) -> Any:
        self.actions.append(np.array(action, dtype=np.float64))
        if self.shove_at is not None and len(self.actions) == self.shove_at:
            self.shove = 0.2
        return super().step(action)


@dataclass
class World:
    env: Logged | None = None
    embodiment: YamEmbodiment | None = None

    @property
    def actions(self) -> list[np.ndarray]:
        assert self.env is not None
        return self.env.actions


@pytest.fixture
def world() -> World:
    return World(embodiment=YamEmbodiment())


async def drive(
    world: World,
    tmp_path: Path,
    *calls: tuple[str, dict[str, Any]] | Callable[[], None],
    settings: Settings | None = None,
    **build: Any,
) -> tuple[ScriptedLLM, Trace]:
    def make() -> Logged:
        world.env = Logged(**build)
        return world.env

    agent = ScriptedLLM(*calls)
    control = DirectControl(YamEmbodiment(), settings=settings)
    async with arm_env(yam_sim(tmp_path, make), control) as env:
        trace = await rollout(Task(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
    return agent, trace


def strict(schema: dict[str, Any]) -> bool:
    """Whether ``schema`` meets OpenAI's strict mode: objects closed, all properties required."""
    if schema.get("type") == "object":
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is not False or set(
            schema.get("required", [])
        ) != set(properties):
            return False
        if not all(strict(sub) for sub in properties.values()):
            return False
    nested = [schema["items"]] if isinstance(schema.get("items"), dict) else []
    return all(strict(sub) for sub in [*nested, *schema.get("anyOf", [])])


def line(reply: str, label: str) -> dict[str, float]:
    """The ``name=value`` pairs of the reply line that starts with ``label``."""
    (text,) = [row for row in reply.splitlines() if row.startswith(label + ":")]
    return {name: float(value) for name, value in re.findall(r"(\w+)=(-?[\d.]+)", text)}


def hand_of(world: World, row: np.ndarray) -> np.ndarray:
    """The hand pose a joint row commands."""
    assert world.embodiment is not None
    opening = 0.0375 * np.clip(row[6] / 0.041, 0, 1)
    return world.embodiment.measure({STATE_KEY: np.append(row[:6], opening)})["hand"]


async def test_the_default_tools_are_the_three_moves_and_done_and_no_wait(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path)

    assert agent.tools == {"move_to", "move_by", "move_joints", "done"}


@pytest.mark.parametrize(
    ("settings", "tools", "note"),
    [
        (Settings(notes=False), {"move_to", "move_by", "move_joints"}, False),
        (
            Settings(hindsight=True),
            {"move_to", "move_by", "move_joints", "done", "hindsight"},
            True,
        ),
    ],
)
async def test_each_flag_adds_or_drops_its_tools_and_the_note(
    world: World, tmp_path: Path, settings: Settings, tools: set[str], note: bool
) -> None:
    agent, _ = await drive(world, tmp_path, settings=settings)

    assert agent.tools == tools
    assert all(
        ("note" in schema["properties"]) is note
        for name, schema in agent.schemas.items()
        if name.startswith("move")
    )
    assert all(strict(schema) for schema in agent.schemas.values())


async def test_each_description_names_its_units_and_ranges_and_states_no_budget(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path)

    hand, joints = agent.descriptions["move_to"], agent.descriptions["move_joints"]
    for text in (hand, joints):
        assert "degrees" in text
        assert "grip" in text
    assert "metres" in hand
    assert "x [-0.6, 0.6] m" in hand
    assert "ROS" in hand
    assert "fixed base axes X, then Y, then Z" in hand
    assert "joint2 [0, 180] deg" in joints or "joint2 [" in joints
    assert "from the pose at the call start" in agent.descriptions["move_by"]
    for text in agent.descriptions.values():
        assert not re.search(r"budget|\bturns?\b|remaining|time limit|simulated|wait", text, re.I)


async def test_the_spec_example_plays_sixty_steps_and_ends_on_its_last_keyframe(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, move("move_to", SPEC_EXAMPLE))

    (reply,) = agent.replies()
    assert reply.startswith("Played 60 steps (4.0 s).")
    assert len(world.actions) == 60
    assert agent.images() == [CAMERAS]
    reached = hand_of(world, world.actions[-1])
    np.testing.assert_allclose(reached[:3], [0.40, 0.10, 0.12], atol=5e-4)
    assert abs(np.degrees(reached[5]) - 90) < 0.5
    assert abs(abs(np.degrees(reached[3])) - 180) < 0.5
    assert reached[6] == pytest.approx(1.0)
    assert line(reply, "target (move_to)")["x"] == pytest.approx(0.40)
    gap = line(reply, "gap")
    assert max(abs(gap[axis]) for axis in "xyz") < 0.005
    assert "camera front, now:" in reply
    assert "camera wrist, now:" in reply


async def test_a_refusal_and_a_veto_send_no_rows_and_still_return_both_cameras(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move("move_to", {"t": 2.0, "x": 5.0}),
        move("move_to", {"t": 0.3, "x": 0.5}),
    )

    refused, vetoed = agent.replies()
    assert world.actions == []
    assert agent.images() == [CAMERAS, CAMERAS]
    assert refused.startswith("Played 0 steps (0.0 s).")
    assert "Refused:" in refused
    assert "x=5" in refused
    assert vetoed.startswith("Played 0 steps (0.0 s).")
    assert "Vetoed:" in vetoed
    assert "Allow at least" in vetoed
    assert "target" not in vetoed


async def test_a_vetoed_call_plays_when_replanned_at_the_minimum_time(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(world, tmp_path, move("move_to", {"t": 0.3, "y": 0.2}))
    (vetoed,) = agent.replies()
    (minimum,) = re.findall(r"Allow at least ([\d.]+) s", vetoed)

    agent, _ = await drive(world, tmp_path, move("move_to", {"t": float(minimum), "y": 0.2}))

    (reply,) = agent.replies()
    assert reply.startswith("Played ")
    assert not reply.startswith("Played 0 ")
    assert "Vetoed" not in reply


async def test_a_twelve_second_call_plays_one_hundred_fifty_ticks_and_says_it_was_cut_short(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move("move_joints", {"t": 6.0, "joint1": 30}, {"t": 12.0, "joint1": -30}),
    )

    (reply,) = agent.replies()
    assert len(world.actions) == 150
    assert reply.startswith("Played 150 steps (10.0 s).")
    assert "Cut short at 10.0 s." in reply
    assert abs(line(reply, "gap")["joint1"]) > 1.0


async def test_move_by_adds_to_the_measured_pose_not_the_last_command(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move("move_joints", {"t": 1.0, "joint1": 10}),
        move("move_by", {"t": 1.0, "y": 0.02}),
        shove_at=15,
    )

    first, second = agent.replies()
    found = line(first, "hand")
    target = line(second, "target (move_by)")
    # The arm reads 0.2 rad past its command, so the offset applies to where it was found.
    assert target["y"] == pytest.approx(found["y"] + 0.02, abs=1e-3)
    assert found["y"] > 0.09  # a 10 degree command alone reads 0.05


async def test_an_unnamed_grip_holds_its_last_command(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move("move_to", {"t": 1.0, "grip": 1.0}),
        move("move_to", {"t": 1.0, "z": 0.15}),
    )

    grasp, lift = len(world.actions[:15]), world.actions[15:]
    assert grasp == 15
    assert [row[6] for row in lift] == pytest.approx([0.0] * len(lift), abs=1e-9)
    assert line(agent.replies()[1], "target (move_to)")["grip"] == pytest.approx(1.0)


async def test_after_the_sim_ends_the_episode_a_call_plays_nothing_and_does_not_say_why(
    world: World, tmp_path: Path
) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        move("move_joints", {"t": 3.0, "joint1": 20}),
        move("move_joints", {"t": 1.0, "joint1": 0}),
        max_steps=10,
    )

    first, after = agent.replies()
    assert first.startswith("Played 10 steps")
    assert after.startswith("Played 0 steps (0.0 s).")
    assert not re.search(r"episode|ended|over|time", after, re.I)
    assert len(world.actions) == 10


async def test_a_null_note_still_plays(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(world, tmp_path, move("move_joints", {"t": 1.0, "joint1": 5}, note=None))

    assert agent.replies()[0].startswith("Played 15 steps")


async def test_done_ends_motion_for_the_episode(world: World, tmp_path: Path) -> None:
    agent, _ = await drive(
        world,
        tmp_path,
        ("done", {"reason": "the cube is lifted"}),
        move("move_to", {"t": 1.0, "z": 0.15}),
    )

    done, refused = agent.replies()
    assert done.startswith("Done.")
    assert refused.startswith("Played 0 steps")
    assert "Refused:" in refused
    assert world.actions == []
    assert agent.images() == [0, CAMERAS]


def test_the_frame_rate_is_the_one_the_spec_example_counts() -> None:
    assert RATE == 15
