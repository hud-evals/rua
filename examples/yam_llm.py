"""Run one language-model episode on the YAM reference sim and grade it from its recording.

    HUD_API_KEY=... uv run python examples/yam_llm.py claude-sonnet-4-6 --turns 12 \\
        --reference ee_delta

The model comes from the HUD gateway. The agent gets ``overview`` as its prompt. A Claude agent
keeps the images of its 10 most recent turns by default; other agents keep every image. Set
``MUJOCO_GL=egl`` on a machine with no display. Settings come from ``RUA_DC_*`` variables.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path
from typing import Any, get_args

from hud import Environment
from hud import Task as HudTask
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.agents import create_direct_agent, supports_image_turns
from rua.embodiments.yam import Reference, YamEmbodiment
from rua.embodiments.yam_sim import LIFT_TASK, YamReach, yam_contract
from rua.environment import DirectControl, GymBridge, RobotEndpoint
from rua.environment.control import Settings, grade

CAMERAS = 2


async def run(
    model: str,
    turns: int,
    image_turns: int | None = 10,
    reference: Reference = "ee_abs",
    **agent: Any,
) -> dict[str, Any]:
    """One episode. Returns ``success``, ``turns`` (the model's responses) and ``trace``."""
    settings = Settings.from_env(os.environ)
    contract = Path(tempfile.mkdtemp()) / "contract.json"
    contract.write_text(json.dumps(yam_contract()))
    sim = GymBridge(YamReach, contract=contract)
    await sim.start()
    server = await sim.serve_control()
    env = Environment("arm")
    endpoint = RobotEndpoint.remote("127.0.0.1", server.sockets[0].getsockname()[1]).attach(env)
    embodiment = YamEmbodiment(reference)
    control = DirectControl(embodiment, settings=settings)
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
        yield grade(LIFT_TASK, control.recording)

    agent_ = create_direct_agent(
        model,
        spec=embodiment.spec(),
        settings=settings,
        cameras=CAMERAS,
        max_turns=turns,
        image_turns=image_turns,
        **agent,
    )
    try:
        await env.start()
        trace = await rollout(HudTask(env="arm", id="lift"), agent_, runtime=LocalRuntime(env))
    finally:
        await env.stop()
        server.close()
        await sim.stop()
    return {
        "success": trace.reward == 1.0,
        "turns": sum(step.source == "agent" for step in trace.steps),
        "trace": trace.trace_id,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="a HUD gateway model, e.g. claude-sonnet-4-6")
    parser.add_argument("--turns", type=int, default=12, help="the model's turn cap")
    parser.add_argument(
        "--image-turns",
        type=int,
        help="turns whose images are kept, Claude only (default 10); 0 keeps every image",
    )
    parser.add_argument(
        "--reference",
        choices=get_args(Reference),
        default="ee_abs",
        help="the arm's space: absolute hand pose, hand pose offsets, or joint angles",
    )
    args = parser.parse_args()
    image_turns = args.image_turns
    if image_turns is None:
        image_turns = 10 if supports_image_turns(args.model) else 0
        if not image_turns:
            print(f"{args.model} keeps every image: the image limit applies to Claude agents only")
    result = asyncio.run(run(args.model, args.turns, image_turns or None, args.reference))
    print(f"success={result['success']} turns={result['turns']} trace={result['trace']}")


if __name__ == "__main__":
    main()
