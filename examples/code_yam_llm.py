"""Run language-model episodes of Code Control on the YAM reference sim, and check the pass bar.

    HUD_API_KEY=... uv run python examples/code_yam_llm.py gpt-6.2-sol --episodes 5 --turns 30

The model comes from the HUD gateway and writes Python cells against ``robot``. Episodes run one
after another under one HUD job, and each is graded by the sim: the cube must end above where
it began. Set ``MUJOCO_GL=egl`` on a machine with no display. Settings come from ``RUA_CC_*``
and ``RUA_DC_*`` variables. The key is read from the environment by ``hud`` and never printed.

The run passes when all of these hold, and the script exits 1 when one does not:

* at least one episode is graded a success;
* at least one episode has a cell with two or more ``robot`` calls;
* in every episode, every refused or vetoed ``move`` was followed by a ``move`` that was not
  refused, and none was left standing (``robot_calls.uncorrected`` is 0).

Each episode's result also has ``sim``: what the sim itself did, read from its own state (the
most each arm joint moved, the cube's heights, how far it slid, the rows it was sent).

With ``--hybrid`` (or ``RUA_CC_HYBRID=1``) the agent also has the direct ``move`` tool. The run
then passes on one success alone, and it reports how many episodes used each tool: ``python``
(a cell ran) and ``move`` (the tool was called).

It reports the job link, the success count, and the tokens the agent used. Give ``--price-in``
and ``--price-out`` (dollars per million tokens) for a cost estimate, and ``--max-cost`` stops
starting episodes once that estimate is reached. The job page shows the billed cost.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, get_args

import numpy as np
from hud import Environment
from hud import Task as HudTask
from hud.agents.types import AgentStep
from hud.eval.job import Job, job_enter
from hud.eval.run import rollout
from hud.runtime import LocalRuntime
from hud.settings import settings as hud_settings

from rua.agents.code import create_code_agent
from rua.embodiments.yam import Reference, YamEmbodiment
from rua.embodiments.yam_sim import LIFT_TASK, YamReach, yam_contract
from rua.environment import GymBridge, RobotEndpoint
from rua.environment.code import CodeControl, CodeSettings
from rua.environment.control import grade


class Probed(YamReach):
    """``YamReach`` that keeps what the sim itself did in the episode, whatever the agent says.

    ``summary`` is the largest each arm joint moved from where it began (radians), the cube's
    first, lowest, highest and last height and how far it slid (metres), and the rows sent.
    """

    def reset(self, **kwargs: Any) -> Any:
        out = super().reset(**kwargs)
        self.rows = 0
        self.first_q = self._data.qpos[:6].copy()
        self.cube_z: list[float] = [float(self._data.qpos[self._cube + 2])]
        self.first_xy = self._data.qpos[self._cube : self._cube + 2].copy()
        self.travel = np.zeros(6)
        self.slid = 0.0
        return out

    def step(self, action: Any) -> Any:
        out = super().step(action)
        self.rows += 1
        self.travel = np.maximum(self.travel, np.abs(self._data.qpos[:6] - self.first_q))
        self.cube_z.append(float(self._data.qpos[self._cube + 2]))
        slid = np.linalg.norm(self._data.qpos[self._cube : self._cube + 2] - self.first_xy)
        self.slid = max(self.slid, float(slid))
        return out

    @property
    def summary(self) -> dict[str, Any]:
        return {
            "rows": self.rows,
            "joint_travel_rad": [round(float(x), 3) for x in self.travel],
            "cube_z": {
                "first": round(self.cube_z[0], 4),
                "min": round(min(self.cube_z), 4),
                "max": round(max(self.cube_z), 4),
                "last": round(self.cube_z[-1], 4),
            },
            "cube_slid_m": round(self.slid, 4),
        }


def tokens(trace: Any) -> tuple[int, int]:
    """The prompt and completion tokens the agent's steps recorded."""
    prompt = completion = 0
    for step in trace.steps:
        usage = step.usage if isinstance(step, AgentStep) else None
        if usage is not None:
            prompt += usage.prompt_tokens or 0
            completion += usage.completion_tokens or 0
    return prompt, completion


async def run(
    model: str,
    episodes: int,
    turns: int,
    reference: Reference,
    price_in: float | None,
    price_out: float | None,
    max_cost: float,
    hybrid: bool = False,
) -> list[dict[str, Any]]:
    """The episodes' results: ``success``, ``trace``, ``tokens``, and ``robot_calls``."""
    settings = CodeSettings.from_env(os.environ)
    if hybrid:
        settings = dataclasses.replace(settings, hybrid=True)
    contract = Path(tempfile.mkdtemp()) / "contract.json"
    contract.write_text(json.dumps(yam_contract()))
    probed: list[Probed] = []

    def build() -> Probed:
        probed.append(Probed())
        return probed[-1]

    sim = GymBridge(build, contract=contract)
    await sim.start()
    server = await sim.serve_control()
    env = Environment("arm")
    endpoint = RobotEndpoint.remote("127.0.0.1", server.sockets[0].getsockname()[1]).attach(env)
    embodiment = YamEmbodiment(reference)
    control = CodeControl(embodiment, settings=settings)
    control.attach(endpoint)

    @env.initialize
    async def up() -> None:
        await endpoint.start()
        for capability in await endpoint.capabilities():
            env.add_capability(capability)

    @env.shutdown
    async def down() -> None:
        await endpoint.stop()

    @env.template()
    async def lift() -> Any:
        await endpoint.reset()
        yield {"prompt": LIFT_TASK.instruction}
        yield {**grade(LIFT_TASK, control.recording), **control.result_extra()}

    job = Job(name=f"code-control-{'hybrid' if hybrid else 'core'} {model}", group=episodes)
    await job_enter(job.id, name=job.name, group=episodes)
    print(f"job: {hud_settings.hud_web_url}/jobs/{uuid.UUID(job.id)}", flush=True)
    results: list[dict[str, Any]] = []
    spent = 0.0
    try:
        await env.start()
        for index in range(episodes):
            if price_in is not None and price_out is not None and spent >= max_cost:
                print(f"stopping before episode {index + 1}: estimated cost {spent:.2f}")
                break
            agent = create_code_agent(
                model, spec=embodiment.spec(), settings=settings, max_turns=turns, images_kept=None
            )
            trace = await rollout(
                HudTask(env="arm", id="lift"),
                agent,
                runtime=LocalRuntime(env),
                job_id=job.id,
            )
            prompt, completion = tokens(trace)
            if price_in is not None and price_out is not None:
                spent += (prompt * price_in + completion * price_out) / 1e6
            result = {
                "episode": index + 1,
                "success": trace.reward == 1.0,
                "trace": trace.trace_id,
                "tokens": {"prompt": prompt, "completion": completion},
                "sim": probed[-1].summary,
                **control.result_extra(),
            }
            results.append(result)
            print(json.dumps(result), flush=True)
    finally:
        await env.stop()
        server.close()
        await sim.stop()
    return results


def verdict(results: list[dict[str, Any]], hybrid: bool = False) -> list[str]:
    """What the run missed of the pass bar; empty when it passed."""
    missed = []
    if not any(result["success"] for result in results):
        missed.append("no episode succeeded")
    if hybrid:
        return missed
    if not any(result["robot_calls"]["most_in_one_cell"] >= 2 for result in results):
        missed.append("no cell made two robot calls")
    left = [r["episode"] for r in results if r["robot_calls"]["uncorrected"]]
    if left:
        missed.append(f"a refused or vetoed move was not corrected in episodes {left}")
    return missed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="a HUD gateway model, e.g. gpt-6.2-sol")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--turns", type=int, default=30, help="the model's turn cap per episode")
    parser.add_argument("--reference", choices=get_args(Reference), default="ee_abs")
    parser.add_argument("--hybrid", action="store_true", help="also serve the direct move tool")
    parser.add_argument("--price-in", type=float, help="dollars per million prompt tokens")
    parser.add_argument("--price-out", type=float, help="dollars per million completion tokens")
    parser.add_argument("--max-cost", type=float, default=4.5, help="estimated dollars to stop at")
    args = parser.parse_args()
    args.hybrid = args.hybrid or CodeSettings.from_env(os.environ).hybrid
    results = asyncio.run(
        run(
            args.model,
            args.episodes,
            args.turns,
            args.reference,
            args.price_in,
            args.price_out,
            args.max_cost,
            args.hybrid,
        )
    )
    prompt = sum(r["tokens"]["prompt"] for r in results)
    completion = sum(r["tokens"]["completion"] for r in results)
    print(
        f"success={sum(r['success'] for r in results)}/{len(results)} "
        f"prompt_tokens={prompt} completion_tokens={completion}"
    )
    if args.price_in is not None and args.price_out is not None:
        print(f"estimated cost ${(prompt * args.price_in + completion * args.price_out) / 1e6:.2f}")
    if args.hybrid:
        used = {
            "python": sum(r["cells"] > 0 for r in results),
            "move": sum(r["move_tool_calls"] > 0 for r in results),
            "both": sum(r["cells"] > 0 and r["move_tool_calls"] > 0 for r in results),
        }
        print(f"episodes that used each tool: {json.dumps(used)} of {len(results)}")
    missed = verdict(results, args.hybrid)
    print("PASS" if not missed else "FAIL: " + "; ".join(missed))
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
