"""The YAM rig the direct-control cases share: the sim, its logs, and a scripted rollout."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from hud import Task as HudTask
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from PIL import Image

from rua.embodiments.yam import STATE_KEY, Reference, YamEmbodiment
from rua.embodiments.yam_sim import YamReach
from rua.environment import DirectControl

from .sims import ScriptedLLM, arm_env, yam_sim

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from hud import Trace

    from rua.environment.control import Settings, Task


class Logged(YamReach):
    """``YamReach`` that keeps every action row it was sent.

    It keeps the front frame of every observation. With ``noise``, both frames are random pixels.
    After ``shove_at`` rows, joint 1 reads 0.2 rad off its command, as if the arm were pushed.
    With ``drift``, joint 1 reads that many radians further on every row, so the arm never comes
    to rest.
    """

    def __init__(
        self,
        *,
        shove_at: int | None = None,
        drift: float = 0.0,
        noise: bool = False,
        **build: Any,
    ) -> None:
        super().__init__(**build)
        self.noise = np.random.default_rng(0) if noise else None
        self.actions: list[np.ndarray] = []
        self.frames: list[np.ndarray] = []
        self.shove_at = shove_at
        self.shove = 0.0
        self.drift = drift

    def _observation(self) -> dict[str, Any]:
        obs = super()._observation()
        if self.noise is not None:  # incompressible frames, so a reply is far over 1 MiB
            for key in ("observation/front", "observation/wrist"):
                obs[key] = self.noise.integers(0, 256, obs[key].shape, dtype=np.uint8)
        obs["observation/state"][0] += self.shove + self.drift * len(self.actions)
        self.frames.append(np.array(obs["observation/front"]))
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
    control: DirectControl | None = None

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
    task: Task | None = None,
    cube_xy: list[float] | None = None,
    reference: Reference = "ee_abs",
    **build: Any,
) -> tuple[ScriptedLLM, Trace]:
    def make() -> Logged:
        world.env = Logged(**build)
        return world.env

    agent = ScriptedLLM(*calls)
    control = world.control = DirectControl(YamEmbodiment(reference), settings=settings)
    async with arm_env(yam_sim(tmp_path, make), control, task) as env:
        args = {"cube_xy": cube_xy} if cube_xy else {}
        trace = await rollout(
            HudTask(env="arm", id="reach", args=args), agent, runtime=LocalRuntime(env)
        )
    return agent, trace


def hand_of(world: World, row: np.ndarray) -> np.ndarray:
    """The hand pose and grip, as x y z roll pitch yaw grip, that a joint row commands."""
    assert world.embodiment is not None
    opening = 0.0375 * np.clip(row[6] / 0.041, 0, 1)
    measured = world.embodiment.measure({STATE_KEY: np.append(row[:6], opening)})
    return np.concatenate([measured["arm"], measured["gripper"]])


def pictures(result: Any) -> list[tuple[str, np.ndarray]]:
    """Each image of a tool result with the caption that precedes it."""
    pairs, caption = [], ""
    for block in result.content:
        if block.type == "text":
            caption = block.text.splitlines()[-1]
        elif block.type == "image":
            image = np.asarray(Image.open(io.BytesIO(base64.b64decode(block.data))))
            pairs.append((caption, image))
    return pairs
