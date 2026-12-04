"""Arm-against-arm contacts on the planned path, from one MuJoCo model of the whole robot."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

from rua.embodiments.collision import Clash

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from numpy.typing import NDArray

    from rua.embodiments.collision import Planned


class ModelClash:
    """Contacts between members, from one MuJoCo model of the whole robot.

    Each member's joints and bodies are the model's ones whose names start with
    ``<member>_``. ``qpos`` maps a member's controller rows ``(N, k)`` to the values of its
    joints ``(N, J)``, in the model's joint order. Only a contact between bodies of two
    different members counts: a member checks its own self-collision, and the world (a floor
    or a table) is left to the sim.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        qpos: Mapping[str, Callable[[NDArray[np.float64]], NDArray[np.float64]]],
    ) -> None:
        self._model = model
        self._data = mujoco.MjData(model)
        self._qpos = dict(qpos)
        self._adr: dict[str, NDArray[np.int_]] = {}
        owner = np.full(model.nbody, -1)
        self._order = list(qpos)
        for index, name in enumerate(self._order):
            joints = [j for j in range(model.njnt) if model.joint(j).name.startswith(f"{name}_")]
            bodies = [b for b in range(model.nbody) if model.body(b).name.startswith(f"{name}_")]
            if not joints or not bodies:
                raise ValueError(f"the model has no joints or bodies named {name}_...")
            self._adr[name] = np.array([model.jnt_qposadr[j] for j in joints])
            owner[bodies] = index
        self._owner = owner

    def __call__(self, members: Mapping[str, Planned]) -> Clash | None:
        model, data = self._model, self._data
        values = {name: np.asarray(self._qpos[name](members[name].rows)) for name in self._order}
        ticks = len(next(iter(members.values())).rows)
        for tick in range(ticks):
            for name in self._order:
                data.qpos[self._adr[name]] = values[name][tick]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_collision(model, data)
            for contact in data.contact[: data.ncon]:
                first = int(model.geom_bodyid[contact.geom1])
                second = int(model.geom_bodyid[contact.geom2])
                a, b = int(self._owner[first]), int(self._owner[second])
                if a < 0 or b < 0 or a == b:
                    continue
                if a > b:
                    first, second, a, b = second, first, b, a
                names = (self._order[a], self._order[b])
                return Clash(
                    tick,
                    names,
                    f"{_body(model, first, names[0])} would hit {_body(model, second, names[1])}",
                )
        return None


def _body(model: mujoco.MjModel, body: int, member: str) -> str:
    return f"{member} {model.body(body).name.removeprefix(f'{member}_')}"
