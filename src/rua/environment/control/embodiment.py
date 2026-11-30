"""The one per-robot seam. A new robot is a new class that satisfies this protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import NDArray

    from rua.environment.control.curve import Curve, Veto
    from rua.environment.control.spaces import RobotSpec


class Embodiment(Protocol):
    """Everything robot-specific. Values are in metres, radians and a 0 open to 1 closed grip."""

    def spec(self) -> RobotSpec:
        """The parts of this robot and the space each is commanded in, fixed for the run."""
        ...

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[str, NDArray[np.float64]]:
        """Each part's value in its own dimensions, from an observation's state.

        An ``ee_delta`` part gives its absolute pose, and a ``base_vel`` part its velocity.
        """
        ...

    def report(
        self, state: Mapping[str, NDArray[Any]]
    ) -> Mapping[str, Mapping[str, Mapping[str, float]]]:
        """Extra labelled readouts per part, in interface units (degrees).

        For example ``{"arm": {"joints": {"j1": 12.0}}}``. A key that names no part, such as a
        trunk no part commands, is shown under the reply's ``state``.
        """
        ...

    def realize(
        self, curve: Curve, measured: Mapping[str, NDArray[np.float64]]
    ) -> NDArray[np.float64] | Veto:
        """Controller rows ``(N, A)`` for the whole robot, or the first veto.

        The curve has every part's setpoints on the spec's flat columns, so a check can span
        parts and arm IK can compensate for torso motion. A veto names part, keyframe and reason.
        """
        ...
