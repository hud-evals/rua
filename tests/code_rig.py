"""The Code Control rig on the YAM sim: an env with ``CodeControl`` and scripted cells.

``code_env`` serves ``YamReach`` and ``CodeControl`` as one env and yields ``run``, which plays
one episode of cells and returns what the agent read. Calling ``run`` again is a new episode on
the same env.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from hud import Task as HudTask
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from PIL import Image

from rua.embodiments.yam import YamEmbodiment
from rua.environment.code import CodeControl
from rua.environment.code.yam_cameras import YamCameras
from rua.environment.control import grade

from .sims import ScriptedLLM, filled, sim_env, yam_sim
from .yam_rig import Logged

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable
    from pathlib import Path

    from hud import Environment, Run, Trace
    from hud.capabilities import MCPClient

    from rua.embodiments.yam import Reference
    from rua.environment.code import CodeSettings
    from rua.environment.code.cameras import CameraSource
    from rua.environment.control import Task

Call = tuple[str, dict[str, Any]]


def cell(code: str, note: str | None = None) -> Call:
    return "python", {"code": code, "note": note}


class CodeAgent(ScriptedLLM):
    """``ScriptedLLM`` whose between-call steps may be coroutine functions, which are awaited."""

    async def __call__(self, run: Run) -> None:
        client = cast("MCPClient", await run.client.open("control"))
        listed = await client.list_tools()
        self.tools = {tool.name for tool in listed}
        self.schemas = {tool.name: tool.inputSchema for tool in listed}
        self.descriptions = {tool.name: tool.description or "" for tool in listed}
        for call in self.calls:
            if callable(call):
                if inspect.isawaitable(outcome := call()):
                    await outcome
                continue
            name, arguments = call
            self.results.append(await client.call_tool(name, filled(self.schemas[name], arguments)))
        run.trace.content = "done"


@dataclass
class Reply:
    """One tool result: its text blocks, the JSON body that ends the text, and its images."""

    texts: list[str]
    images: list[tuple[str, np.ndarray]] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Everything before the JSON body and the image captions."""
        return "\n".join(self.texts[: self._body_at()])

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.texts[self._body_at()])

    def _body_at(self) -> int:
        for index, text in enumerate(self.texts):
            if text.startswith('{"elapsed_s"'):
                return index
        raise AssertionError(f"no JSON body in {self.texts}")


def replies(agent: ScriptedLLM) -> list[Reply]:
    found = []
    for result in agent.results:
        texts, images, caption = [], [], ""
        for block in result.content:
            if block.type == "text":
                texts.append(block.text)
                caption = block.text
            elif block.type == "image":
                images.append(
                    (caption, np.asarray(Image.open(io.BytesIO(base64.b64decode(block.data)))))
                )
        found.append(Reply(texts, images))
    return found


class Runner:
    """Plays episodes on the env. Calling it plays scripted cells, ``play`` any agent."""

    def __init__(self, env: Environment) -> None:
        self.env = env

    async def play(self, agent: Any, *, cube_xy: list[float] | None = None) -> Trace:
        args = {"cube_xy": cube_xy} if cube_xy else {}
        return await rollout(
            HudTask(env="arm", id="reach", args=args), agent, runtime=LocalRuntime(self.env)
        )

    async def __call__(
        self, *calls: Call | Callable[[], Any], cube_xy: list[float] | None = None
    ) -> tuple[ScriptedLLM, Trace]:
        agent = CodeAgent(*calls)
        return agent, await self.play(agent, cube_xy=cube_xy)


@dataclass
class CodeWorld:
    env: Logged | None = None
    control: CodeControl | None = None
    results: list[dict[str, Any]] = field(default_factory=list)

    @property
    def actions(self) -> list[np.ndarray]:
        assert self.env is not None
        return self.env.actions

    @property
    def joints(self) -> np.ndarray:
        """The sim's own arm joint angles, read from its physics state."""
        assert self.env is not None
        return self.env._data.qpos[:6].copy()  # noqa: SLF001 - ground truth, not the control's view

    @property
    def cube(self) -> np.ndarray:
        """The sim's own cube position."""
        assert self.env is not None
        at = self.env._cube  # noqa: SLF001
        return self.env._data.qpos[at : at + 3].copy()  # noqa: SLF001

    def frame(self, camera: str) -> np.ndarray:
        """A fresh render of ``camera`` from the sim's current state."""
        assert self.env is not None
        return self.env._render(camera)  # noqa: SLF001


@asynccontextmanager
async def code_env(
    world: CodeWorld,
    tmp_path: Path,
    *,
    settings: CodeSettings | None = None,
    task: Task | None = None,
    reference: Reference = "ee_abs",
    calibrated: bool = False,
    depth: bool = False,
    cameras: CameraSource | None = None,
    **build: Any,
) -> AsyncGenerator[Runner]:
    """``YamReach`` with Code Control. The recording grades an episode when ``task`` is given.

    With ``calibrated`` the control gets the cameras' calibration from ``YamCameras`` on the sim,
    and sensor depth with ``depth``. ``cameras`` is a camera source of the test's own instead.
    """

    def make() -> Logged:
        world.env = Logged(**build)
        return world.env

    if cameras is None and (calibrated or depth):
        cameras = YamCameras(lambda: cast("Logged", world.env), depth=depth)
    control = world.control = CodeControl(
        YamEmbodiment(reference),
        settings=settings,
        cameras=cameras,
        workspace_root=tmp_path / "workspaces",
    )
    async with sim_env(yam_sim(tmp_path, make), "arm", control=control) as (env, endpoint):  # type: ignore[arg-type]

        @env.template()
        async def reach(cube_xy: list[float] | None = None) -> Any:
            ep = await endpoint.reset(**({"cube_xy": cube_xy} if cube_xy else {}))
            yield {"prompt": task.instruction if task else ep["prompt"]}
            extra = control.result_extra()
            graded = grade(task, control.recording) if task else await endpoint.result()
            result = {**graded, **extra}
            world.results.append(result)
            yield result

        yield Runner(env)
