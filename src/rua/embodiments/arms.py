"""Several arms served as one robot, in one shared base frame.

Each arm is its own ``Embodiment`` and owns some columns of the robot's action. The robot's
spaces are the ones every arm serves, with each dimension named ``<arm>.<dim>`` (``left.x``,
``right.grip``). One call moves every arm on the same keyframe times; an arm whose dimensions
are left null holds. The arms are checked one by one, so nothing here vetoes one arm hitting
another.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from rua.embodiments.contract import ContractEmbodiment
from rua.environment.control import Space, Veto
from rua.environment.control.curve import Curve

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from rua.environment.control import Embodiment, SpaceName


class Arms:
    """Serve several arm embodiments as one.

    - ``arms`` - each arm's embodiment by name, in the order the replies list them. An arm's
      ``measure`` reads its own part of the observation's state.
    - ``columns`` - the robot's action columns each arm's rows fill, by arm name. Together they
      cover every column exactly once.
    """

    def __init__(
        self, arms: Mapping[str, Embodiment], *, columns: Mapping[str, Sequence[int]]
    ) -> None:
        if len(arms) < 2:
            raise ValueError(f"Arms needs at least two arms, got {list(arms)}")
        bad = [name for name in arms if not name or "." in name]
        if bad:
            raise ValueError(f"arm names must be non-empty and have no '.', got {bad}")
        if set(columns) != set(arms):
            raise ValueError(f"columns names {sorted(columns)}, the arms are {sorted(arms)}")
        self._arms = dict(arms)
        self._columns = {name: list(columns[name]) for name in arms}
        taken = sorted(c for cols in self._columns.values() for c in cols)
        if taken != list(range(len(taken))):
            raise ValueError(f"the arms' columns {taken} must cover 0 to {len(taken) - 1} once")
        self._width = len(taken)
        self._spaces = self._join()
        self._measured: dict[str, dict[SpaceName, NDArray[np.float64]]] = {}

    def spaces(self) -> Mapping[SpaceName, Space]:
        return self._spaces

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[SpaceName, NDArray[np.float64]]:
        self._measured = {name: dict(arm.measure(state)) for name, arm in self._arms.items()}
        each = list(self._measured.values())
        return {
            name: np.concatenate([np.asarray(m[name], dtype=np.float64) for m in each])
            for name in self._spaces
        }

    def realize(
        self,
        space: SpaceName,
        curve: Curve,
        measured: Mapping[SpaceName, NDArray[np.float64]],
    ) -> NDArray[np.float64] | Veto:
        rows = np.zeros((len(curve.times), self._width))
        for name, arm in self._arms.items():
            part = self._slice(name, space)
            own = Curve(curve.times, curve.poses[:, part], curve.peak_speeds[part], curve.duration)
            # An arm may serve spaces the others do not and read them here, as YAM reads joints.
            seen = dict(self._measured.get(name, {}))
            seen.update(
                {s: measured[s][self._slice(name, s)] for s in measured if s in self._spaces}
            )
            result = arm.realize(space, own, seen)
            if isinstance(result, Veto):
                return Veto(f"{name} arm: {result.reason}", result.min_duration_s)
            result = np.asarray(result, dtype=np.float64)
            if result.shape != (len(curve.times), len(self._columns[name])):
                raise ValueError(
                    f"the {name} arm returned rows of shape {result.shape}, "
                    f"its columns need {(len(curve.times), len(self._columns[name]))}"
                )
            rows[:, self._columns[name]] = result
        return rows

    def _slice(self, arm: str, space: SpaceName) -> slice:
        """Where ``arm``'s dimensions sit in the joined ``space``."""
        at = 0
        for name, embodiment in self._arms.items():
            width = len(embodiment.spaces()[space].dims)
            if name == arm:
                return slice(at, at + width)
            at += width
        raise KeyError(arm)

    def _join(self) -> dict[SpaceName, Space]:
        served = [set(arm.spaces()) for arm in self._arms.values()]
        common = set.intersection(*served)
        if not common:
            raise ValueError("the arms share no space, so no tool could move them together")
        first = next(iter(self._arms.values())).spaces()
        joined: dict[SpaceName, Space] = {}
        for space in (name for name in first if name in common):
            dims = tuple(
                replace(dim, name=f"{arm}.{dim.name}")
                for arm, embodiment in self._arms.items()
                for dim in embodiment.spaces()[space].dims
            )
            joined[space] = Space(space, dims)
        return joined


def contract_arms(
    contract: Mapping[str, Any],
    *,
    arms: Sequence[str] | None = None,
    state: Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]] | None = None,
    base_from_native: NDArray[Any] | None = None,
    gripper: tuple[float, float] | Mapping[str, tuple[float, float]] | None = None,
    max_speed: Mapping[str, float] | Mapping[str, Mapping[str, float]],
    dims: list[str] | None = None,
) -> Arms:
    """A robot whose action joins several arms, served one ``ContractEmbodiment`` per arm.

    Each action column is named ``<arm>.<column>``, for example ``left.ee.x``. Every arm's part
    of the action is read as its own contract.

    - ``arms`` - the arm prefixes, in order. By default, the first name segment of the columns.
    - ``state`` - maps the observation's state to the whole robot's pose in the action's layout,
      as for ``ContractEmbodiment``. Each arm reads its own columns of it.
    - ``base_from_native`` - one transform to the base frame that every arm shares.
    - ``gripper`` and ``max_speed`` - as for ``ContractEmbodiment``, either one value for every
      arm or a mapping from arm name to value.
    - ``dims`` - the prefixed dimensions a call may name (``left.x``, ``right.grip``, or the
      prefixed contract column). An arm with none named serves all of its dimensions.
    """
    action = next(f for f in contract["features"].values() if f["role"] == "action")
    names: list[str] = list(action["names"])
    order = list(arms) if arms is not None else _prefixes(names)
    columns: dict[str, list[int]] = {arm: [] for arm in order}
    for column, name in enumerate(names):
        prefix = name.split(".", 1)[0]
        if "." not in name or prefix not in columns:
            raise ValueError(
                f"action column {name!r} names no arm of {order}: name every column "
                "'<arm>.<column>' or pass arms=..."
            )
        columns[prefix].append(column)
    empty = [arm for arm, cols in columns.items() if not cols]
    if empty:
        raise ValueError(f"arms {empty} have no action column")
    read = state or _whole(len(names))
    embodiments = {
        arm: ContractEmbodiment(
            _part(contract, action, columns[arm], arm),
            state=_columns_of(read, columns[arm]),
            base_from_native=base_from_native,
            gripper=_of(gripper, arm, order),
            max_speed=_of(max_speed, arm, order),
            dims=_dims_of(dims, arm),
        )
        for arm in order
    }
    return Arms(embodiments, columns=columns)


def _prefixes(names: list[str]) -> list[str]:
    found: list[str] = []
    for name in names:
        prefix = name.split(".", 1)[0]
        if "." in name and prefix not in found:
            found.append(prefix)
    return found


def _part(
    contract: Mapping[str, Any], action: Mapping[str, Any], columns: list[int], arm: str
) -> dict[str, Any]:
    """The contract of one arm: the robot's contract with only that arm's action columns."""
    own = copy.deepcopy(dict(action))
    own["names"] = [action["names"][c].removeprefix(f"{arm}.") for c in columns]
    for key in ("limits", "stats"):
        if key in own:
            own[key] = {
                bound: [values[c] for c in columns]
                for bound, values in own[key].items()
                if bound in ("min", "max")
            }
    features = {
        name: feature for name, feature in contract["features"].items() if feature is not action
    }
    return {**contract, "features": {**features, "action": own}}


def _whole(width: int) -> Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]]:
    def read(state: Mapping[str, NDArray[Any]]) -> NDArray[Any]:
        wide = [key for key, value in state.items() if np.size(value) == width]
        if len(wide) != 1:
            raise ValueError(
                f"no single observation is as wide as the action ({width}): pass state=..."
            )
        return state[wide[0]]

    return read


def _columns_of(
    read: Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]], columns: list[int]
) -> Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]]:
    return lambda state: np.asarray(read(state), dtype=np.float64).reshape(-1)[columns]


def _of(value: Any, arm: str, arms: list[str]) -> Any:
    """``value`` for ``arm``: the arm's entry when ``value`` maps every arm, else ``value``."""
    if isinstance(value, Mapping) and value and set(value) == set(arms):
        return value[arm]
    return value


def _dims_of(dims: list[str] | None, arm: str) -> list[str] | None:
    if dims is None:
        return None
    own = [name.removeprefix(f"{arm}.") for name in dims if name.startswith(f"{arm}.")]
    return own or None
