"""The eval interface for rua-bench: how an agent and a benchmark task talk to each other."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence

__all__ = [
    "Action",
    "Agent",
    "Observation",
    "Robot",
    "ScriptedAgent",
    "Step",
    "Tool",
    "Trajectory",
    "run",
]


@dataclass(frozen=True)
class Tool:
    """One call a robot accepts, described the way LLM tool APIs expect."""

    name: str
    description: str = ""
    parameters: Mapping[str, Any] = field(default_factory=dict)  # JSON Schema


@dataclass(frozen=True)
class Action:
    """A tool call chosen by the agent."""

    tool: str
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    """What the robot reports back: text, camera images, and task status."""

    text: str = ""
    images: Mapping[str, bytes] = field(default_factory=dict)  # camera name -> encoded image
    done: bool = False
    success: bool | None = None  # None while the task is undecided


@runtime_checkable
class Robot(Protocol):
    """The robot in a rua-bench task, as the agent under evaluation sees it."""

    def tools(self) -> Sequence[Tool]: ...

    def reset(self) -> Observation: ...

    def step(self, action: Action) -> Observation: ...


@runtime_checkable
class Agent(Protocol):
    """The agent under evaluation: picks the next action. Return None to stop."""

    def act(self, observation: Observation, tools: Sequence[Tool]) -> Action | None: ...


@dataclass(frozen=True)
class Step:
    action: Action
    observation: Observation


@dataclass(frozen=True)
class Trajectory:
    """A finished episode: the first observation and every step after it."""

    start: Observation
    steps: tuple[Step, ...]

    @property
    def last(self) -> Observation:
        return self.steps[-1].observation if self.steps else self.start

    @property
    def success(self) -> bool:
        return self.last.success is True


class ScriptedAgent:
    """Replays a fixed list of actions, then stops."""

    def __init__(self, actions: Iterable[Action]) -> None:
        self._actions = iter(tuple(actions))

    def act(self, observation: Observation, tools: Sequence[Tool]) -> Action | None:
        return next(self._actions, None)


def run(agent: Agent, robot: Robot, max_steps: int | None = None) -> Trajectory:
    """Run one episode.

    The episode ends when the robot reports done, the agent returns None, or
    max_steps is reached. By default there is no step cap. Raises ValueError if the agent
    calls a tool the robot does not offer.
    """
    tools = tuple(robot.tools())
    names = {t.name for t in tools}
    start = observation = robot.reset()
    steps: list[Step] = []
    while not observation.done and (max_steps is None or len(steps) < max_steps):
        action = agent.act(observation, tools)
        if action is None:
            break
        if action.tool not in names:
            raise ValueError(f"unknown tool {action.tool!r}; robot offers {sorted(names)}")
        observation = robot.step(action)
        steps.append(Step(action, observation))
    return Trajectory(start, tuple(steps))
