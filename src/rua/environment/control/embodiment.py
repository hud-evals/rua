"""The one per-robot seam. A new robot is a new class that satisfies this protocol."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import NDArray

    from rua.environment.control.curve import Curve, Veto
    from rua.environment.control.spaces import Space, SpaceName


class Embodiment(Protocol):
    """Everything robot-specific. Spaces are in metres, radians and a 0 open to 1 closed grip."""

    def spaces(self) -> Mapping[SpaceName, Space]:
        """The spaces this robot is commanded in. A tool is served when its space is here."""
        ...

    def measure(self, state: Mapping[str, NDArray[Any]]) -> Mapping[SpaceName, NDArray[np.float64]]:
        """The robot's pose in every served space, from an observation's state."""
        ...

    def realize(
        self,
        space: SpaceName,
        curve: Curve,
        measured: Mapping[SpaceName, NDArray[np.float64]],
    ) -> NDArray[np.float64] | Veto:
        """Controller action rows ``(N, A)``, or the first reach, limit, collision or speed veto."""
        ...
