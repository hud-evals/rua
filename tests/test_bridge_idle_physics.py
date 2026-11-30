"""Idle Kit pumps never advance physics; explicit sim touches run unfrozen.

``RobotBridge.serve`` keeps Omniverse alive by calling ``omni.kit.app`` ``update()``
while it waits for work. With the timeline playing, an update advances PhysX in
wall-clock time, so the sim must not be allowed to play during that pump. These
scenarios serve a bridge in this process against fake ``omni`` and ``carb`` modules.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time
from types import ModuleType
from typing import TYPE_CHECKING, Any

from rua.environment.bridge import PLAY_SIMULATIONS

from .sims import Reach

if TYPE_CHECKING:
    import pytest


class FakeSettings:
    def __init__(self) -> None:
        self.values: dict[str, Any] = {PLAY_SIMULATIONS: True}

    def get(self, key: str) -> Any:
        return self.values.get(key)

    def set_bool(self, key: str, value: bool) -> None:
        self.values[key] = value


class FakeKit:
    """Advances ``sim_time`` on every update that happens while physics may play."""

    def __init__(self, settings: FakeSettings) -> None:
        self.settings = settings
        self.sim_time = 0
        self.updates = 0

    def get_app(self) -> FakeKit:
        return self

    def update(self) -> None:
        self.updates += 1
        if self.settings.get(PLAY_SIMULATIONS):
            self.sim_time += 1


def install_fakes(monkeypatch: pytest.MonkeyPatch, *, carb: bool = True) -> FakeKit:
    settings = FakeSettings()
    kit = FakeKit(settings)
    modules = {"omni": ModuleType("omni"), "omni.kit": ModuleType("omni.kit")}
    app = ModuleType("omni.kit.app")
    app.get_app = kit.get_app  # type: ignore[attr-defined]
    modules["omni.kit.app"] = app
    if carb:
        pkg, mod = ModuleType("carb"), ModuleType("carb.settings")
        mod.get_settings = lambda: settings  # type: ignore[attr-defined]
        modules.update({"carb": pkg, "carb.settings": mod})
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return kit


def serve_while(bridge: Reach, drive: Any) -> None:
    """Serve ``bridge`` on this thread while ``drive`` runs on another, then SIGTERM it."""
    errors: list[BaseException] = []

    def run() -> None:
        try:
            drive()
        except BaseException as exc:
            errors.append(exc)
        finally:
            os.kill(os.getpid(), signal.SIGTERM)

    previous = signal.getsignal(signal.SIGTERM)
    threading.Thread(target=run, daemon=True).start()
    try:
        bridge.serve()
    finally:
        signal.signal(signal.SIGTERM, previous)
    if errors:
        raise errors[0]


def wait_for(condition: Any, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_idle_pumps_do_not_advance_physics_and_leave_the_player_setting_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kit = install_fakes(monkeypatch)
    seen: dict[str, Any] = {}

    def drive() -> None:
        wait_for(lambda: kit.updates >= 25)
        seen["idle_time"] = kit.sim_time
        seen["after_idle"] = kit.settings.get(PLAY_SIMULATIONS)

    serve_while(Reach(), drive)

    assert kit.updates >= 25
    assert seen["idle_time"] == 0
    assert seen["after_idle"] is True


def test_a_touch_runs_with_physics_enabled_and_idle_pumps_resume_frozen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kit = install_fakes(monkeypatch)
    bridge = Reach()
    seen: dict[str, Any] = {}

    def step() -> None:
        # An explicit sim step or render updates Kit itself and must be able to play.
        seen["during_touch"] = kit.settings.get(PLAY_SIMULATIONS)
        kit.update()

    def drive() -> None:
        wait_for(lambda: kit.updates >= 5)
        asyncio.run(bridge._run_on_sim(step))  # noqa: SLF001 - the sim-thread touch queue
        seen["after_touch"] = kit.sim_time
        updates = kit.updates
        wait_for(lambda: kit.updates >= updates + 10)
        seen["after_more_idle"] = kit.sim_time

    serve_while(bridge, drive)

    assert seen["during_touch"] is True
    assert seen["after_touch"] == 1
    assert seen["after_more_idle"] == 1


def test_a_paused_player_stays_paused_after_an_idle_pump(monkeypatch: pytest.MonkeyPatch) -> None:
    kit = install_fakes(monkeypatch)
    kit.settings.values[PLAY_SIMULATIONS] = False

    def drive() -> None:
        wait_for(lambda: kit.updates >= 5)

    serve_while(Reach(), drive)

    assert kit.settings.get(PLAY_SIMULATIONS) is False
    assert kit.sim_time == 0


def test_kit_without_carb_settings_is_still_pumped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "carb.settings", raising=False)
    kit = install_fakes(monkeypatch, carb=False)

    def drive() -> None:
        wait_for(lambda: kit.updates >= 5)

    serve_while(Reach(), drive)

    assert kit.updates >= 5
