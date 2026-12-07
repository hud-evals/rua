"""Several embodiments served as one robot, in one shared base frame.

Each member (``left``, ``right``) is its own ``Embodiment`` and fills some columns of the
robot's action. Its parts are named ``<member>_<part>``, and a single arm's ``gripper`` becomes
its ``hand``, so two contract arms give ``left_arm``, ``left_hand``, ``right_arm`` and
``right_hand``. One call moves every part on the same keyframe times.

Each member checks itself. An opt-in ``clash`` check sees every member's planned path at once and
vetoes one arm hitting the other. By default nothing does, and arms that touch play as the sim
decides. The check fails open: if it raises, a warning is logged and the call plays.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from rua.direct import RobotSpec, Veto
from rua.embodiments.collision import HandClearance, Planned
from rua.embodiments.contract import ContractEmbodiment

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from rua.direct import Embodiment, SpaceKind
    from rua.direct.curve import Curve
    from rua.embodiments.collision import ClashCheck

logger = logging.getLogger(__name__)

# A member's part name -> its name on a robot with several limbs.
NAMES = {"gripper": "hand"}


class Composite:
    """Serve several embodiments as one robot.

    - ``members`` - each member's embodiment by part prefix, in the order replies list them. A
      member's ``measure`` reads its own share of the observation's state.
    - ``columns`` - the robot's action columns each member's controller rows fill, by prefix.
      Together they cover every column exactly once.
    - ``robot_class`` - the class the robot's spec shows.
    - ``clash`` - checks the members against each other on the planned path, such as
      ``HandClearance``. A clash vetoes the whole call. ``None``, the default,
      checks nothing between members. A check that raises is logged and the call plays.
    """

    def __init__(
        self,
        members: Mapping[str, Embodiment],
        *,
        columns: Mapping[str, Sequence[int]],
        robot_class: str = "bimanual",
        clash: ClashCheck | None = None,
    ) -> None:
        if len(members) < 2:
            raise ValueError(f"a composite needs at least two members, got {list(members)}")
        if "" in members:
            raise ValueError("member prefixes must not be empty")
        if set(columns) != set(members):
            raise ValueError(f"columns names {sorted(columns)}, the members are {sorted(members)}")
        self._members = dict(members)
        self._clash = clash
        self._columns = {name: list(columns[name]) for name in members}
        taken = sorted(c for cols in self._columns.values() for c in cols)
        if taken != list(range(len(taken))):
            raise ValueError(f"the members' columns {taken} must cover 0 to {len(taken) - 1} once")
        self._width = len(taken)
        specs = {name: member.spec() for name, member in members.items()}
        self._specs = specs
        self._names = {
            name: {part.name: f"{name}_{NAMES.get(part.name, part.name)}" for part in spec.parts}
            for name, spec in specs.items()
        }
        parts = tuple(
            replace(part, name=self._names[name][part.name])
            for name, spec in specs.items()
            for part in spec.parts
        )
        reference = " + ".join(dict.fromkeys(spec.reference for spec in specs.values()))
        self._spec = RobotSpec(robot_class, reference, parts)

    def spec(self) -> RobotSpec:
        return self._spec

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[str, NDArray[np.float64]]:
        return {
            self._names[name][part]: values
            for name, member in self._members.items()
            for part, values in member.measure(state).items()
        }

    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        return {
            self._names[name][part]: readouts
            for name, member in self._members.items()
            for part, readouts in member.report(state).items()
        }

    def realize(
        self, curve: Curve, measured: Mapping[str, NDArray[np.float64]]
    ) -> NDArray[np.float64] | Veto:
        rows = np.zeros((len(curve.times), self._width))
        planned: dict[str, Planned] = {}
        for name, member in self._members.items():
            names = self._names[name]
            flat = np.r_[tuple(self._spec.slices[part] for part in names.values())]
            own = replace(
                curve,
                poses=curve.poses[:, flat],
                peak_speeds=curve.peak_speeds[flat],
                segment_peaks=None if curve.segment_peaks is None else curve.segment_peaks[:, flat],
                segment_accels=(
                    None if curve.segment_accels is None else curve.segment_accels[:, flat]
                ),
            )
            result = member.realize(own, {part: measured[shown] for part, shown in names.items()})
            if isinstance(result, Veto):
                blocked = result.blocked
                if blocked is not None:
                    if blocked.part in names:
                        blocked = replace(blocked, part=names[blocked.part])
                    return Veto(result.reason, result.min_duration_s, blocked)
                # A veto leads with the member's part name, as "arm, keyframe 1: ..." or "arm: ...".
                head = result.reason.split(":", 1)[0].split(",", 1)[0]
                reason = (
                    names[head] + result.reason[len(head) :]
                    if head in names
                    else f"{name}: {result.reason}"
                )
                return Veto(reason, result.min_duration_s)
            result = np.asarray(result, dtype=np.float64)
            if result.shape != (len(curve.times), len(self._columns[name])):
                raise ValueError(
                    f"member {name} returned rows of shape {result.shape}, "
                    f"its columns need {(len(curve.times), len(self._columns[name]))}"
                )
            rows[:, self._columns[name]] = result
            planned[name] = Planned(self._specs[name], self._specs[name].split(own.poses), result)
        if self._clash is not None:
            try:
                clash = self._clash(planned)
            except Exception:
                logger.warning("arm-arm check failed, playing the call unchecked", exc_info=True)
                clash = None
            if clash is not None:
                time = float(curve.times[clash.tick])
                where = " and ".join(self._names[m].get("arm", m) for m in clash.members)
                if curve.knots is not None:
                    where += f", keyframe {int(curve.keyframes_at(np.array(time)))}"
                return Veto(f"{where}: collision, {clash.what} at t={time:.2f} s.")
        return rows


def contract_arms(
    contract: Mapping[str, Any],
    *,
    arms: Mapping[str, str] | None = None,
    state: Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]] | None = None,
    base_from_native: NDArray[Any] | None = None,
    gripper: tuple[float, float] | Mapping[str, tuple[float, float]] | None,
    max_speed: Mapping[str, float] | Mapping[str, Mapping[str, float]],
    space: SpaceKind | Mapping[str, SpaceKind] | None = None,
    robot_class: str = "bimanual",
    hand_clearance: float | None = None,
) -> Composite:
    """A robot whose action joins several arms, served one ``ContractEmbodiment`` per arm.

    Each action column is named ``<prefix>.<column>``, for example ``A.ee.x`` or ``B.gripper``,
    and each arm's columns are read as its own contract.

    - ``arms`` - each arm's contract prefix by part prefix, in the order the parts are listed,
      for example ``{"left": "B", "right": "A"}``. By default the contract's prefixes, in
      column order.
    - ``state`` - maps the observation's state to the whole robot's pose in the action's layout,
      as for ``ContractEmbodiment``. Each arm reads its own columns of it.
    - ``base_from_native`` - one transform to the base frame that every arm shares.
    - ``gripper``, ``max_speed`` and ``space`` - as for ``ContractEmbodiment``, either one value
      for every arm or a mapping from part prefix to value.
    - ``hand_clearance`` - the least distance in metres every two hands keep on the planned
      path (``HandClearance``). ``None`` checks nothing between the arms.
    """
    action = next(f for f in contract["features"].values() if f["role"] == "action")
    names: list[str] = list(action["names"])
    prefixes = dict.fromkeys(name.split(".", 1)[0] for name in names)
    order = dict(arms) if arms is not None else {prefix: prefix for prefix in prefixes}
    owner = {prefix: arm for arm, prefix in order.items()}
    columns: dict[str, list[int]] = {arm: [] for arm in order}
    for column, name in enumerate(names):
        prefix = name.split(".", 1)[0]
        if "." not in name or prefix not in owner:
            raise ValueError(
                f"action column {name!r} names no arm of {list(owner)}: name every column "
                "'<prefix>.<column>' or pass arms=..."
            )
        columns[owner[prefix]].append(column)
    empty = [arm for arm, cols in columns.items() if not cols]
    if empty:
        raise ValueError(f"arms {empty} have no action column")
    members = {
        arm: ContractEmbodiment(
            _part(contract, action, columns[arm], order[arm]),
            state=_columns_of(state, len(names), columns[arm]),
            base_from_native=base_from_native,
            gripper=_of(gripper, arm, order),
            max_speed=_of(max_speed, arm, order),
            space=_of(space, arm, order),
        )
        for arm in order
    }
    clash = HandClearance(hand_clearance) if hand_clearance is not None else None
    return Composite(members, columns=columns, robot_class=robot_class, clash=clash)


def _part(
    contract: Mapping[str, Any], action: Mapping[str, Any], columns: list[int], prefix: str
) -> dict[str, Any]:
    """The contract of one arm: the robot's contract with only that arm's action columns."""
    own = copy.deepcopy(dict(action))
    own["names"] = [action["names"][c].removeprefix(f"{prefix}.") for c in columns]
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


def _columns_of(
    read: Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]] | None,
    width: int,
    columns: list[int],
) -> Callable[[Mapping[str, NDArray[Any]]], NDArray[Any]]:
    """Read ``columns`` of the whole robot's state: ``read``'s, or the one state vector as wide
    as the action."""

    def own(state: Mapping[str, NDArray[Any]]) -> NDArray[Any]:
        if read is not None:
            whole = read(state)
        else:
            wide = [value for value in state.values() if np.size(value) == width]
            if len(wide) != 1:
                raise ValueError(
                    f"no single observation is as wide as the action ({width}): pass state=..."
                )
            whole = wide[0]
        return np.asarray(whole, dtype=np.float64).reshape(-1)[columns]

    return own


def _of(value: Any, arm: str, arms: Mapping[str, str]) -> Any:
    """``value`` for ``arm``: the arm's entry when ``value`` maps every arm, else ``value``."""
    if isinstance(value, Mapping) and value and set(value) == set(arms):
        return value[arm]
    return value
