"""The ``openpi/0`` wire codec and agent-side client; unlike openpi, the env is the server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, ClassVar, Self, cast
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import websockets
import websockets.exceptions
from hud.capabilities import Capability, CapabilityClient
from openpi_client import msgpack_numpy

LOGGER = logging.getLogger(__name__)

# openpi's msgpack-numpy codec serializes nested numpy arrays, so neither end wraps
# obs/action fields by hand.
packb = msgpack_numpy.packb
unpackb = msgpack_numpy.unpackb


def normalize_url(url: str, *, default_scheme: str, default_port: int | None) -> str:
    """Coerce shorthand ``host[:port]`` into a full ``scheme://host:port[/path]`` URL."""
    full = url if "://" in url else f"{default_scheme}://{url}"
    parts = urlsplit(full)
    if parts.scheme == "":
        raise ValueError(f"invalid URL (no scheme): {url!r}")
    if parts.hostname is None:
        raise ValueError(f"invalid URL (no host): {url!r}")
    if parts.port is None and default_port is not None:
        userinfo = f"{parts.netloc.rpartition('@')[0]}@" if "@" in parts.netloc else ""
        hostname = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        netloc = f"{userinfo}{hostname}:{default_port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    return full


def robot_capability(*, name: str = "robot", url: str, contract: dict[str, Any]) -> Capability:
    """``openpi/0`` — schema-driven action/observation loop over WebSocket.

    ``contract`` is the env's self-describing config, passed verbatim through the
    manifest: ``robot_type``, ``control_rate``, and ``features``, each declaring
    its ``role`` (``"action"`` or ``"observation"``), layout and normalization
    ``stats``.
    """
    normalized = normalize_url(url, default_scheme="ws", default_port=9091)
    return Capability(name=name, protocol="openpi/0", url=normalized, params={"contract": contract})


class RobotClient(CapabilityClient):
    """Live ``openpi/0`` connection: send actions, receive observations."""

    protocol: ClassVar[str] = "openpi/0"

    def __init__(
        self, capability: Capability, ws: Any, *, seed: dict[str, Any] | None = None
    ) -> None:
        self.capability = capability
        self._ws = ws
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
        if seed is not None:
            self._queue.put_nowait(seed)  # first obs from connect's claim handshake
        self._mailman = asyncio.create_task(self._recv_loop())

    @property
    def contract(self) -> dict[str, Any]:
        """The env's full contract from the manifest (robot_type, control_rate, features, ...)."""
        return dict(self.capability.params.get("contract") or {})

    def get_control_rate(self, default: int = 10) -> int:
        """Control rate in Hz, rounded and at least 1; ``default`` when the contract sets none."""
        return max(1, round(self.contract.get("control_rate") or default))

    def spaces(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Split the contract's ``features`` into ``(action_space, observation_space)`` by role.

        The action space is the single action feature; the observation space maps
        names to observation features, in contract order.
        """
        features = self.contract.get("features", {})
        action = next((f for f in features.values() if f.get("role") == "action"), {})
        observations = {n: f for n, f in features.items() if f.get("role") == "observation"}
        return action, observations

    @classmethod
    async def connect(cls, cap: Capability, *, token: str | None = None) -> Self:
        """Dial the robot WebSocket; ``token`` claims a sim slot after the metadata frame.

        A ``None`` token binds the sole slot of a single-env bridge; vectorized bridges
        need the token from ``endpoint.reset()``. A rejected claim raises here rather
        than hanging the first ``get_observation``.
        """
        # Bounded dial: an undialed claim stalls the bridge's barrier for every peer.
        ws = await websockets.connect(cap.url, max_size=None, ping_interval=None, open_timeout=30.0)
        raw = await ws.recv()
        if isinstance(raw, str):
            raise RuntimeError(f"robot env error on connect:\n{raw}")
        # HUD bridges require a claim frame binding this connection to an episode slot;
        # plain openpi servers have no slots.
        meta = unpackb(raw)
        seed: dict[str, Any] | None = None
        if token is not None or (isinstance(meta, dict) and meta.get("claim_required")):
            await ws.send(cast("Any", packb({"claim": token})))
            try:
                first = await asyncio.wait_for(ws.recv(), timeout=30.0)
            except TimeoutError as exc:
                with contextlib.suppress(Exception):
                    await ws.close()
                raise RuntimeError("robot env timed out after slot claim") from exc
            if isinstance(first, str):
                with contextlib.suppress(Exception):
                    await ws.close()
                raise RuntimeError(f"robot env error on claim:\n{first}")
            seed = unpackb(first)
        return cls(cap, ws, seed=seed)

    async def get_observation(self, *, privileged: bool = False) -> dict[str, Any]:
        """Await the latest observation: ``{"data": {name: ndarray}, "terminated": bool}``.

        Features the contract marks ``"role": "privileged"`` are the env's hidden state. They
        stay out of ``data`` unless ``privileged`` is set, so a policy never sees them.

        A per-step ``"reward"`` and, from realtime bridges, ``"meta"`` ride alongside.
        Raises on an env error frame, and once the connection has ended.
        """
        msg = await self._queue.get()
        if "ended" in msg:
            # Every read after the end raises, not only the first.
            self._queue.put_nowait(msg)
            raise RuntimeError(f"robot env error:\n{msg['ended']}")
        if "error" in msg:
            raise RuntimeError(f"robot env error:\n{msg['error']}")
        # Scalar openpi: each connection is one slot; terminated is always a bool.
        terminated = msg.pop("terminated", False)
        meta = msg.pop("meta", None)
        reward = msg.pop("reward", None)
        if not privileged:
            for name, feature in self.contract.get("features", {}).items():
                if feature.get("role") == "privileged":
                    msg.pop(name, None)
        out: dict[str, Any] = {"data": msg, "terminated": terminated}
        if reward is not None:
            out["reward"] = reward
        if meta is not None:
            out["meta"] = meta
        return out

    async def send_action(self, action: Any) -> None:
        """Send a single action under the openpi ``"actions"`` key (sync path)."""
        await self._ws.send(packb({"actions": np.asarray(action, dtype=np.float32)}))

    async def send_chunk(
        self, chunk: Any, *, obs_index: int | None = None, delay_used: int | None = None
    ) -> None:
        """Send a whole action chunk ``[chunk_len, action_dim]`` to a realtime bridge.

        ``obs_index`` names the observation the chunk was inferred from, so the env can
        measure the real inference delay; ``delay_used`` is informational.
        """
        msg: dict[str, Any] = {"actions": np.asarray(chunk, dtype=np.float32)}
        if obs_index is not None:
            msg["obs_index"] = int(obs_index)
        if delay_used is not None:
            msg["delay_used"] = int(delay_used)
        await self._ws.send(packb(msg))

    async def close(self) -> None:
        self._mailman.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._mailman
        with contextlib.suppress(Exception):
            await self._ws.close()

    async def _recv_loop(self) -> None:
        try:
            async for raw in self._ws:
                # A string frame is the env's error convention (a traceback), not an obs.
                msg = {"error": raw} if isinstance(raw, str) else unpackb(raw)
                if self._queue.full():
                    self._queue.get_nowait()
                await self._queue.put(msg)
            ended = "the robot connection closed"
        except websockets.exceptions.ConnectionClosed as exc:
            ended = f"the robot connection closed: {exc}"
        except Exception as exc:
            LOGGER.exception("robot receive loop failed")
            ended = f"the robot receive loop failed: {exc!r}"
        # Queued behind any observation not yet read, so the next read after it raises.
        await self._queue.put({"ended": ended})
