"""The user's machine as the SDK under test meets it, and the fixtures that wire it in.

Every test runs against an isolated SDK configuration: a temporary home, no
developer credentials, telemetry uploads off, and every HUD service URL pointed
at a closed local port. ``HudEnv`` is the only place tests touch
``hud.settings``: the SDK reads its configuration from environment variables
once, when ``hud.settings`` is imported, so ``HudEnv`` sets them for this
process and every subprocess it starts and rebuilds the settings object from
them. A test that talks to HUD services asks for the
``services`` fixture, which points the SDK at the fake backend instead.

Tests marked ``e2e`` need something outside the process (a Docker daemon, a
Linux sandbox, a real HUD account) and only run when selected with ``-m``;
they skip themselves when what they need is missing.
"""

from __future__ import annotations

import importlib.util
import json
import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from hud.settings import Settings, settings
from hud.telemetry import flush

from tests.fixtures.services import SERVICE_ENV, FakeServices

if TYPE_CHECKING:
    from collections.abc import Iterator


# Every service the SDK calls points at a closed local port until a test opts into
# the fake services, so nothing a test does can reach a real HUD deployment. The
# web app is only ever printed as a link, so it keeps its default.
CLOSED_PORT = "http://127.0.0.1:9"

ISOLATED = {
    "HUD_TELEMETRY_ENABLED": "0",
    "HUD_CLI_ANALYTICS_ENABLED": "0",
    "HUD_SKIP_VERSION_CHECK": "1",
    **{var: f"{CLOSED_PORT}/{service}" for service, var in SERVICE_ENV.items() if service != "web"},
}

# Provider SDKs read these directly, bypassing hud.settings.
PROVIDER_ENV = (
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "GOOGLE_API_KEY",
    "GOOGLE_GENAI_USE_VERTEXAI",
)


class HudEnv:
    """Isolated SDK configuration for one test: a fresh home and no developer credentials."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
        self._monkeypatch = monkeypatch
        self.home = home
        home.mkdir(parents=True, exist_ok=True)
        # The Docker CLI finds its plugins (compose) and current context under its
        # config directory; keep the real one so a real daemon stays reachable.
        monkeypatch.setenv(
            "DOCKER_CONFIG", os.environ.get("DOCKER_CONFIG") or str(Path.home() / ".docker")
        )
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        settings_read = [
            field.validation_alias
            for field in Settings.model_fields.values()
            if isinstance(field.validation_alias, str)
        ]
        for name in (*settings_read, *PROVIDER_ENV):
            monkeypatch.delenv(name, raising=False)
        for name, value in ISOLATED.items():
            monkeypatch.setenv(name, value)
        self._apply()

    def set(self, **values: str | None) -> None:
        """Set variables (``None`` unsets one) and re-read the SDK settings from them."""
        for name, value in values.items():
            if value is None:
                self._monkeypatch.delenv(name, raising=False)
            else:
                self._monkeypatch.setenv(name, value)
        self._apply()

    def _apply(self) -> None:
        fresh = Settings(_env_file=None)
        for name in Settings.model_fields:
            self._monkeypatch.setattr(settings, name, getattr(fresh, name))


STEP_SCHEMA = "hud.step.v1"
ROBOT_STEP_SCHEMA = "hud.robot.step.v1"


def spans(trace_id: str | None, span_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every span exported for the run ``trace_id``, in start order.

    Spans land in ``<span_dir>/<trace id as 32 hex>.jsonl``; the span directory
    is the SDK's own (``HUD_TRACE_DIR``, else ``~/.hud/traces`` while
    uploads are off).
    """
    if trace_id is None:
        raise ValueError("the run has no trace id, so it exported no spans")
    directory = span_dir or Path(settings.trace_dir or "")
    path = directory / f"{uuid.UUID(trace_id).hex}.jsonl"
    if not path.exists():
        return []
    records = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    return sorted(records, key=lambda span: span.get("start_time", ""))


def steps(
    trace_id: str | None, span_dir: Path | None = None, *, schema: str = STEP_SCHEMA
) -> list[dict[str, Any]]:
    """The step payloads of a run, in order; ``schema=ROBOT_STEP_SCHEMA`` for robot telemetry."""
    return [
        span["attributes"]["hud.payload"]
        for span in spans(trace_id, span_dir)
        if span.get("attributes", {}).get("hud.schema") == schema
    ]


@pytest.fixture(autouse=True)
def hud_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> HudEnv:
    """The SDK's configuration for this test; change it with ``hud_env.set(...)``."""
    return HudEnv(monkeypatch, tmp_path)


@pytest.fixture(scope="session")
def services_server() -> Iterator[FakeServices]:
    server = FakeServices()
    server.start()
    yield server
    server.stop()


@pytest.fixture
def services(services_server: FakeServices, hud_env: HudEnv) -> FakeServices:
    """The fake HUD backend, with the SDK configured to reach it and no routes declared."""
    services_server.reset()
    hud_env.set(**services_server.env())
    return services_server


@pytest.fixture
def reporting(services: FakeServices, hud_env: HudEnv) -> Iterator[FakeServices]:
    """The HUD services accepting job and trace reports and span uploads, with telemetry on
    and a key.

    Span uploads drain before the test ends, so none reaches a later test's services.
    """
    hud_env.set(HUD_API_KEY="k", HUD_TELEMETRY_ENABLED="1")
    for path in ("/v2/trace/job/{id}/enter", "/v2/trace/{id}/enter", "/v2/trace/{id}/exit"):
        services.route("api", "POST", path, json={})
    services.route("telemetry", "POST", "/trace/{id}/telemetry-upload", json={})
    yield services
    assert flush(timeout=10)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip selected ``e2e`` tests whose daemon, sandbox, or credentials are missing. Runs
    after ``-m`` deselects, so only what a run selected is probed."""
    checks = {
        "lerobot": (
            lambda: importlib.util.find_spec("lerobot") is not None,
            "needs lerobot[dataset]",
        ),
    }
    available: dict[str, bool] = {}
    for item in items:
        for mark, (check, reason) in checks.items():
            if mark not in item.keywords:
                continue
            if mark not in available:
                available[mark] = check()
            if not available[mark]:
                item.add_marker(pytest.mark.skip(reason=reason))
    shard(config, items)


def shard(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep every n-th test when ``RUA_TEST_SHARD`` is ``i/n``, so CI can split the suite over n
    runners. Round-robin over collection order spreads each file's sim tests across shards."""
    spec = os.environ.get("RUA_TEST_SHARD")
    if not spec:
        return
    index, count = (int(part) for part in spec.split("/"))
    kept = items[index - 1 :: count]
    config.hook.pytest_deselected(
        items=[item for i, item in enumerate(items) if i % count != index - 1]
    )
    items[:] = kept


# The suite points HOME at a temp dir. The asset cache and the X authority file must keep
# resolving against the real one, so a download happens once per machine and not once per test.
ASSET_DIR = os.environ.get("RUA_ASSET_DIR") or str(Path.home() / ".cache" / "rua")
XAUTHORITY = os.environ.get("XAUTHORITY") or str(Path.home() / ".Xauthority")


@pytest.fixture(autouse=True)
def real_machine_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUA_ASSET_DIR", ASSET_DIR)
    if Path(XAUTHORITY).exists():
        monkeypatch.setenv("XAUTHORITY", XAUTHORITY)


# The YAM sim needs the optional ``yam`` extra.
collect_ignore = (
    []
    if importlib.util.find_spec("mujoco")
    else ["test_direct_control.py", "test_direct_agent.py", "test_grading.py"]
)
if importlib.util.find_spec("mujoco"):
    from tests.yam_rig import world  # noqa: F401
