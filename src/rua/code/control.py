"""Code Control: an LLM controls a robot by writing and running Python in its workspace.

``CodeControl(embodiment).attach(endpoint)`` publishes the agent's workspace shell beside direct
control's ``done``. There ``rua cell`` sends a cell to the episode's kernel, and a script gets the
same ``robot`` client from ``rua.connect()``. The client sends each call to this control over a
unix socket. ``robot.move`` is the ``move`` tool of direct control: this class builds that tool from
its parent and calls it, so a cell's motion gets the same schema check, refusals, vetoes,
playback and recording.

A request is one row of ``REQUESTS``. A feature adds its handler file, one row there, one method
on ``robot.Robot``, one setting in ``CODE_SETTINGS`` and a section file in ``manual/``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from rua.capabilities import RobotClient
from rua.code import services, wire, workspace
from rua.code.cameras import CameraSource, observed_cameras
from rua.code.preview import serve_preview
from rua.code.settings import read_code_settings, served_services
from rua.code.step import Stepper, serve_step
from rua.direct import control as direct
from rua.direct import rotation as orientation
from rua.direct.control import DirectControl, _SchemaTool
from rua.direct.fused import fuse_prompt
from rua.direct.reply import Content, Outcome, render
from rua.direct.settings import SETTINGS
from rua.direct.tools import bounds, describe, part_lines

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    from fastmcp.tools import Tool
    from hud.capabilities import Capability
    from hud.environment.workspace import Workspace

    from rua.direct.embodiment import Embodiment
    from rua.direct.recording import Task
    from rua.direct.settings import Settings
    from rua.sim.endpoint import RobotEndpoint

HERE = Path(__file__).parent
SHOWN_IMAGE_BYTES = 64 << 20
_REJECTED = ("Refused", "Vetoed")
_UNITS = {"m": "m", "rad": "deg", "1": "", "m/s": "m/s", "rad/s": "deg/s"}


@dataclass(frozen=True)
class Request:
    """One thing the kernel may ask. ``enabled`` says whether the settings serve it."""

    handler: Callable[[CodeControl, dict[str, Any]], Awaitable[Any]]
    enabled: Callable[[Settings], bool] = lambda _settings: True


async def serve_spec(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    return control.spec_payload()


async def serve_observe(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    obs = await control.snapshot()
    cameras = await control.calibrated_cameras(obs)
    await services.add_learned_depth(control, cameras)
    now = direct.sim_tick(obs)
    return {
        "state": control.state_of(obs),
        "cameras": cameras,
        "t": (len(control.recording.ticks) if now is None else now) / control.rate,
        "step": len(control.recording.ticks),
        "ended": bool(obs["terminated"]),
    }


async def serve_move(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    result = await control.move_tool.run({"keyframes": args["keyframes"]})
    body = json.loads(next(block.text for block in result.content if block.type == "text"))
    status, reason = body["status"], body.get("reason")
    if status == "refused":
        raise wire.RequestError("Refused", reason)
    if status == "vetoed":
        raise wire.RequestError("Vetoed", reason, min_duration_s=_least_seconds(reason))
    if status == "ended" and not body["steps"]:
        raise wire.RequestError("EpisodeOver", "the episode has ended")
    return body


# One row per request. A feature replaces its comment with its row; the blank lines keep two
# features' edits from touching the same hunk.
REQUESTS: dict[str, Request] = {
    "spec": Request(serve_spec),
    "observe": Request(serve_observe),
    "move": Request(serve_move),
    "preview": Request(serve_preview, lambda f: f["preview"]),
    "step": Request(serve_step, lambda f: f["step"]),
    "segment": Request(services.serve_segment, lambda f: "segment" in served_services(f)),
    "track": Request(services.serve_track, lambda f: "track" in served_services(f)),
}


async def serve_cell(control: CodeControl, args: dict[str, Any]) -> dict[str, Any]:
    return await control.cell_mark(args["phase"], args.get("images") or [])


async def serve_kernel(control: CodeControl, args: dict[str, Any]) -> None:
    control.kernels_started += 1


# What ``rua cell`` and the kernel ask besides the robot's calls: a cell's start and end, with the
# robot's state, and a kernel's start. They are not robot calls, so the result does not count them.
KERNEL_REQUESTS: dict[str, Request] = {
    "cell": Request(serve_cell),
    "kernel": Request(serve_kernel),
}

# The manual is these files of ``manual/``, joined in order, for the sections that are on.
MANUAL: list[tuple[str, Callable[[Settings], bool]]] = [
    ("basics", lambda _settings: True),
    ("preview", lambda f: f["preview"]),
    ("step", lambda f: f["step"]),
    ("cameras", lambda _settings: True),
    ("clips", lambda f: f["video_native"]),
    ("hybrid", lambda f: f["hybrid"]),
    ("segment", lambda f: "segment" in served_services(f)),
    ("track", lambda f: "track" in served_services(f)),
    ("depth", lambda f: "depth" in served_services(f)),
]


def manual_text(settings: Settings) -> str:
    """``MANUAL.md``: one section per feature that is switched on."""
    sections = [
        (HERE / "manual" / f"{name}.md").read_text().strip()
        for name, enabled in MANUAL
        if enabled(settings)
    ]
    return "\n\n".join(sections) + "\n"


def _least_seconds(reason: str | None) -> float | None:
    found = re.search(r"whole call lasts at least ([0-9.]+) s", reason or "") or re.search(
        r"at least ([0-9.]+) s", reason or ""
    )
    return float(found.group(1)) if found else None


@dataclass
class _Session:
    """One episode's request socket. ``turn`` lets one request at a time play, from any process
    in the workspace, ``requests`` are the ones in flight, ``connections`` every connection's
    handler, idle ones too."""

    turn: asyncio.Lock = field(default_factory=asyncio.Lock)
    server: asyncio.Server | None = None
    requests: set[asyncio.Task[Any]] = field(default_factory=set)
    connections: set[asyncio.Task[Any]] = field(default_factory=set)

    def close(self) -> None:
        for task in (*self.requests, *self.connections):
            task.cancel()
        if self.server is not None:
            self.server.close()


class _KeepAliveServer(FastMCP):
    """The control's MCP server, which keeps an idle connection open while the agent works in its
    shell: the client retires it first, so a call is never sent on a connection the server just
    closed."""

    async def run_async(self, *args: Any, **kwargs: Any) -> None:
        kwargs["uvicorn_config"] = {"timeout_keep_alive": 3600}
        await super().run_async(*args, **kwargs)


class CodeControl(DirectControl):
    """Serve the agent's workspace and ``done`` on a ``robot`` capability."""

    def __init__(
        self,
        embodiment: Embodiment,
        *,
        settings: Mapping[str, Any] | None = None,
        cameras: CameraSource | None = None,
        robot: str = "robot",
        name: str = "control",
        task: Task | None = None,
    ) -> None:
        self.code = read_code_settings(settings)
        self.camera_source = cameras
        super().__init__(
            embodiment,
            settings={setting: self.code[setting] for setting in SETTINGS},
            robot=robot,
            name=name,
            task=task,
        )
        self.services = services.Services(self.code)
        self._private: Path | None = None
        self._workspace: Workspace | None = None
        self.cells_run = 0
        self.kernels_started = 0
        self._cell_t0: int | None = None  # with video_native, where the running cell's video starts
        self.stepper = Stepper(self)
        self._session: _Session | None = None
        self._calls: list[tuple[str, str, str | None]] = []  # run, request, error kind
        self.move_tool_calls = 0
        self._latest: dict[str, Any] | None = None  # the observation of the latest tick played

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def move_tool(self) -> Tool:
        """Direct control's own ``move`` tool, which ``robot.move`` calls."""
        return self._move_tool

    @property
    def workspace(self) -> Path | None:
        """The workspace's directory on this side, which the agent sees as ``/workspace``. It
        keeps the last episode's files until the next episode starts."""
        return None if self._private is None else self._private / "workspace"

    def attach(self, endpoint: RobotEndpoint) -> CodeControl:
        super().attach(endpoint)
        return self

    def task_prompt(self, prompt: str) -> str:
        """The prompt the endpoint's ``reset`` returns: the overview, ``OVERVIEW_SEPARATOR`` and
        ``prompt``, so an agent the env does not build, such as a CLI agent, gets the overview in
        its first user message too. ``prompt`` alone when ``overview_placement`` is ``system``."""
        if self.code["overview_placement"] == "system":
            return prompt
        from rua.code.agent import overview  # noqa: PLC0415  (rua.code.agent imports this module)

        return fuse_prompt(
            overview(self.code, self.embodiment.spec(), real_time=self.real_time), prompt
        )

    async def capabilities(self, robot: Capability) -> list[Capability]:
        """The ``mcp`` capability and the workspace's ``ssh`` one, named ``shell``, which gives
        an agent its shell and file tools."""
        served = await self.start(robot)
        assert self._workspace is not None
        return [served, self._workspace.capability("shell")]

    async def start(self, robot: Capability) -> Capability:
        if self._workspace is None:
            self._workspace = await self._start_workspace()
        # Direct control builds its server inside start, so that is where the server class is
        # swapped, without editing it. The swap is undone by ``_tools``, which runs right after
        # the server is built with no await in between, so no other control's start sees it.
        served = direct.FastMCP
        direct.FastMCP = _KeepAliveServer  # type: ignore[misc]
        try:
            return await super().start(robot)
        finally:
            direct.FastMCP = served  # type: ignore[misc]

    async def stop(self) -> None:
        await super().stop()
        ws, self._workspace = self._workspace, None
        if ws is not None:
            await ws.stop()

    async def _start_workspace(self) -> Workspace:
        """Start the workspace, which raises where bubblewrap cannot isolate it."""
        if self._private is None:
            self._private = Path(tempfile.mkdtemp(prefix="rua-code-"))
            weakref.finalize(self, shutil.rmtree, self._private, ignore_errors=True)
        run = self._private / "run"
        run.mkdir(exist_ok=True)
        served = [name for name, request in REQUESTS.items() if request.enabled(self.code)]
        config = {
            "socket": f"{workspace.RUN_DIR}/robot.sock",
            "workspace": workspace.GUEST,
            "enabled": served,
            "max_images": self.code["max_images_per_cell"],
            "output_chars": self.code["output_chars"],
            "cell_timeout_s": self.code["cell_timeout_s"],
        }
        (run / "kernel.json").write_text(json.dumps(config))
        caps = workspace.login_profile(self.code["memory_mb"], self.code["file_mb"])
        (run / workspace.PROFILE).write_text(caps)
        launcher = run / "bin" / "rua"
        launcher.parent.mkdir(exist_ok=True)
        launcher.write_text(
            f'#!/bin/sh\nexec {sys.executable} -I {workspace.KERNEL_DIR}/kernel.py "$@"\n'
        )
        launcher.chmod(0o755)
        hidden = workspace.package_of(type(self.embodiment).__module__)
        ws = workspace.build(self._private / "workspace", run, [hidden] if hidden else [])
        await ws.start()
        return ws

    def result_extra(self) -> dict[str, Any]:
        """What an episode result records: the cells played and what they asked of the robot.
        An env passes it on: ``endpoint.result(**control.result_extra())``."""
        extra: dict[str, Any] = {
            **super().result_extra(),
            "cells": self.cells_run,
            "kernels_started": self.kernels_started,
            "robot_calls": self.call_summary(),
        }
        if self.code["hybrid"]:
            extra["move_tool_calls"] = self.move_tool_calls
        return extra

    def call_summary(self) -> dict[str, int]:
        """What this episode's cells and scripts asked of the robot: calls, the most in one run
        (a cell or a script), the moves that were refused or vetoed, and how many of those no
        later move corrected."""
        per_run: dict[str, int] = {}
        for run, _, _ in self._calls:
            per_run[run] = per_run.get(run, 0) + 1
        bad = [
            i
            for i, (_, name, kind) in enumerate(self._calls)
            if name == "move" and kind in _REJECTED
        ]
        last_good = max(
            (i for i, (_, name, kind) in enumerate(self._calls) if name == "move" and kind is None),
            default=-1,
        )
        return {
            "total": len(self._calls),
            "most_in_one_run": max(per_run.values(), default=0),
            "rejected": len(bad),
            "uncorrected": sum(i > last_good for i in bad),
        }

    async def reset(self) -> None:
        """Start a new episode with an empty workspace and the robot's socket listening, so an
        agent that only uses the shell finds both."""
        await super().reset()
        await self._open()

    def begin_episode(self) -> None:
        super().begin_episode()
        if self._session is not None:
            self._session.close()
        self._session = None
        self.cells_run = 0
        self.kernels_started = 0
        self.move_tool_calls = 0
        self._calls = []
        self._latest = None

    def _tick_recorded(self, obs: dict[str, Any]) -> None:
        super()._tick_recorded(obs)
        self._latest = obs

    async def _open_recording(self, obs: dict[str, Any]) -> None:
        self._latest = obs  # every move starts here, with the robot as it is
        await super()._open_recording(obs)

    def begin_try(self) -> None:
        """A new try keeps the kernel, its namespace and the workspace; only the scene restarts."""
        super().begin_try()
        self.services.reset()

    async def _reset(self) -> Content:
        async with (await self._open()).turn:
            return await super()._reset()

    def record_request(self, *args: Any, **kwargs: Any) -> dict[str, int] | None:
        self.stepper.record_run()
        return super().record_request(*args, **kwargs)

    async def end_episode(self) -> None:
        self.stepper.record_run()
        session, self._session = self._session, None
        if session is not None:
            session.close()
        if self._workspace is not None:
            await self._workspace.discard_sandbox()
        if session is not None and session.server is not None:
            await session.server.wait_closed()
        await super().end_episode()

    def _tools(self) -> list[Tool]:
        if direct.FastMCP is _KeepAliveServer:
            direct.FastMCP = FastMCP  # type: ignore[misc]
        inherited = super()._tools()
        self._move_tool = next(tool for tool in inherited if tool.name == "move")
        return [
            *([self._hybrid_move()] if self.code["hybrid"] else []),
            *(tool for tool in inherited if tool.name != "move"),
        ]

    def _hybrid_move(self) -> Tool:
        """Direct control's ``move`` for the agent to call, which takes its turn among the robot's
        requests. ``robot.move`` keeps calling the parent's own tool, inside the request that holds
        the turn."""
        parent = self._move_tool
        return _SchemaTool(
            name=parent.name,
            description=parent.description,
            parameters=parent.parameters,
            fn=self._stamped(self._move_call),
            refuse=self._refuse_call,
        )

    async def _move_call(self, keyframes: list[dict[str, Any]], note: str | None = None) -> Content:
        async with (await self._open()).turn:
            self.move_tool_calls += 1
            return await self._move(keyframes, note)

    async def _refuse_call(self, reason: str) -> Content:
        async with (await self._open()).turn:
            self.move_tool_calls += 1
            return await self._refuse(reason)

    def spec_payload(self) -> dict[str, Any]:
        """``robot.spec``: the move tool's text for the parts, and the parts as data."""
        move_text = describe(
            self._spec, self.settings, cameras=self.camera_text, real_time=self.real_time
        ).splitlines()[2:]
        text = "\n".join(
            [
                "Parts, with each dimension's range and unit:",
                *part_lines(self._spec, self.settings["rotation"]),
                "",
                *move_text,
            ]
        )
        arrows = self.settings["rotation"] == "axes"
        parts = {
            part.name: {
                "space": part.space,
                "frame": part.frame,
                "dims": {
                    dim.name: {
                        "low": bounds(part, dim)[0],
                        "high": bounds(part, dim)[1],
                        "unit": _UNITS[dim.unit],
                    }
                    for dim in part.dims
                    if not (arrows and orientation.rotates(part) and dim.name in orientation.ANGLES)
                }
                | (
                    {
                        axis.name: {"low": -1.0, "high": 1.0, "unit": "direction"}
                        for axis in (part.axes or ())
                    }
                    if arrows and orientation.rotates(part)
                    else {}
                ),
            }
            for part in self._spec.parts
        }
        return {"text": text, "control_rate": self._rate, "parts": parts}

    async def snapshot(self) -> dict[str, Any]:
        """The robot's latest observation, without the env's hidden state. Plays no tick."""
        async with self._lock:
            client = await RobotClient.connect(self._robot)
            try:
                obs = await client.get_observation()
            finally:
                await client.close()
        self._latest = obs
        return obs

    def state_of(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Each part's measured state and the embodiment's readouts, as ``move`` replies show."""
        body = self._body(obs)
        return {**body["parts"], **body.get("state", {})}

    def cameras_of(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        return {name: np.asarray(rgb) for name, rgb in self._cameras_of(obs).items()}

    async def calibrated_cameras(self, obs: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Each camera's image with the intrinsics, pose and depth the camera source gives."""
        images = self.cameras_of(obs)
        return await asyncio.to_thread(observed_cameras, self.camera_source, images, obs["data"])

    def _body(self, obs: dict[str, Any]) -> dict[str, Any]:
        measured = self.embodiment.measure(obs["data"])
        report = self.embodiment.report(obs["data"])
        reply = render(
            Outcome("completed", 0, 0.0),
            measured,
            report,
            [],
            self._spec,
            rotation=self.settings["rotation"],
            origins=self.origins(measured),
        )
        return json.loads(reply[0].text)  # type: ignore[union-attr]

    async def _open(self) -> _Session:
        """The episode's session, opened at reset: a workspace with nothing left from an earlier
        episode, and the robot's socket listening."""
        if self._session is not None:
            return self._session
        ws, private = self._workspace, self._private
        if ws is None or private is None:
            raise ToolError("the control is not serving")
        await ws.discard_sandbox()
        root = ws.root
        await asyncio.to_thread(_empty, root)
        folders = [root / folder for folder in ("images", "outputs", ".rua")]
        for folder in folders:
            folder.mkdir()
        workspace.hand_over(*folders)
        (root / "MANUAL.md").write_text(manual_text(self.code))
        session = self._session = _Session()
        path = private / "run" / "robot.sock"
        path.unlink(missing_ok=True)
        session.server = await asyncio.start_unix_server(
            lambda reader, writer: self._serve(session, reader, writer), path=str(path)
        )
        path.chmod(0o777)
        return session

    async def _serve(
        self, session: _Session, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Answer one request. A client that hangs up first cancels it, and so stops a move. A
        request ``done`` cancels answers that the episode has ended."""
        handler = asyncio.current_task()
        assert handler is not None
        session.connections.add(handler)
        try:
            message = await wire.arecv(reader)
            if message is None:
                return
            answer = asyncio.ensure_future(self._answer(session, message))
            hangup = asyncio.ensure_future(reader.read(1))
            session.requests.add(answer)
            hung_up = False
            try:
                finished, _ = await asyncio.wait(
                    {answer, hangup}, return_when=asyncio.FIRST_COMPLETED
                )
                hung_up = hangup in finished
            finally:
                session.requests.discard(answer)
                hangup.cancel()
                if not answer.done():
                    answer.cancel()
                    await asyncio.gather(answer, return_exceptions=True)
            if not answer.cancelled():
                await wire.asend(writer, answer.result())
            elif not hung_up:
                await wire.asend(writer, _error("EpisodeOver", "the episode has ended"))
        except (ConnectionError, ValueError):
            pass
        finally:
            session.connections.discard(handler)
            writer.close()

    async def _answer(self, session: _Session, message: dict[str, Any]) -> dict[str, Any]:
        name = message.get("name", "")
        request = REQUESTS.get(name) or KERNEL_REQUESTS.get(name)
        if request is None or not request.enabled(self.code):
            return _error("MoveError", f"the robot has no request {name!r}")
        # Only the robot's calls take turns. The kernel's own requests never wait for a move.
        turn = session.turn if name in REQUESTS else contextlib.nullcontext()
        async with turn:
            kind: str | None = None
            try:
                return {"value": await request.handler(self, message.get("args") or {})}
            except wire.RequestError as exc:
                kind = exc.kind
                return _error(exc.kind, exc.reason, **exc.extra)
            except asyncio.CancelledError:
                kind = "Cancelled"
                raise
            except Exception as exc:
                kind = "MoveError"
                return _error("MoveError", f"{type(exc).__name__}: {exc}")
            finally:
                if name in REQUESTS:
                    self._calls.append((str(message.get("run")), name, kind))

    async def _done(self, reason: str) -> Content:
        """End the episode for the agent: later moves are refused, and a move still playing,
        from a cell, a thread or a script, stops at the tick it reached."""
        self.recording.done_reason = reason
        if self._session is not None:
            for request in list(self._session.requests):
                request.cancel()
        return await super()._done(reason)

    async def cell_mark(self, phase: str, images: list[dict[str, Any]]) -> dict[str, Any]:
        """The start or end of a cell, from ``rua cell``: the ticks played so far, and at the end
        the robot's state for the reply's JSON body. The images the cell showed go to the
        trace."""
        if phase == "begin":
            self.cells_run += 1
            if self.settings["video_native"]:
                await self.open_recording()
                assert self._recorder is not None
                await asyncio.to_thread(self._recorder.flush)
                self._cell_t0 = self._recorder.video_end()
            return {"step": len(self.recording.ticks), "rate": self._rate}
        self.stepper.record_run()
        if images:
            await self.record_images(await asyncio.to_thread(self._shown, images))
        body: dict[str, Any] = {"step": len(self.recording.ticks)}
        if (clips := await self._cell_clips()) is not None:
            body["clips"] = clips
        try:
            if not self._lock.locked():
                obs = await asyncio.wait_for(self.snapshot(), timeout=30)
            elif self._latest is not None:
                obs = self._latest  # a move the cell left playing: its latest tick
            else:
                raise RuntimeError("a move is playing")
        except Exception as exc:
            body["state_error"] = f"{type(exc).__name__}: {exc}"
            return body
        shown = self._body(obs)
        body["parts"] = shown["parts"]
        if "state" in shown:
            body["state"] = shown["state"]
        if obs["terminated"]:
            body["episode"] = "ended"
        return body

    async def _cell_clips(self) -> list[dict[str, str]] | None:
        """With ``video_native``, save each camera's clip of what the cell played to ``clips/``
        in the workspace, and return their paths and cameras. ``None`` when video is off."""
        t0, self._cell_t0 = self._cell_t0, None
        if t0 is None or self._recorder is None:
            return None
        clips = await self.cut_clips(t0, self._recorder.video_end())
        assert self._private is not None
        root = self._private / "workspace"
        saved = []
        for camera, mp4 in clips.items():
            short = camera.rsplit("/", 1)[-1]
            with contextlib.suppress(OSError):
                path = await asyncio.to_thread(
                    save_clip, root, f"{self.cells_run:03d}-{short}", mp4
                )
                saved.append({"path": path, "camera": short})
        return saved

    def _shown(self, images: list[dict[str, Any]]) -> dict[str, bytes]:
        """The bytes of each image a cell showed, by path, leaving out one that cannot be read."""
        assert self._private is not None
        found = {}
        for image in images:
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                found[image["path"]] = shown_image(self._private / "workspace", image["path"])
        return found


def _empty(root: Path) -> None:
    """Remove everything in ``root``, whatever modes an earlier episode left on it."""
    for entry in root.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            for directory, _, _ in os.walk(entry):
                with contextlib.suppress(OSError):
                    Path(directory).chmod(0o700)
            shutil.rmtree(entry)
        else:
            entry.unlink()


def save_clip(root: Path, stem: str, mp4: bytes) -> str:
    """Write ``mp4`` as ``clips/<stem>.mp4`` in the workspace ``root``, or the next free
    ``<stem>-N.mp4``, and return that path. The agent owns the workspace, so a ``clips`` that is
    a symlink, or a file in the way, raises rather than being followed or overwritten."""
    with contextlib.suppress(FileExistsError):
        (root / "clips").mkdir()
    folder = os.open(root / "clips", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
        for n in range(100):
            name = f"{stem}.mp4" if n == 0 else f"{stem}-{n}.mp4"
            try:
                file = os.open(name, flags, 0o644, dir_fd=folder)
            except FileExistsError:
                continue
            with os.fdopen(file, "wb") as opened:
                opened.write(mp4)
            return f"clips/{name}"
    finally:
        os.close(folder)
    raise FileExistsError(f"clips/{stem}.mp4 and its next names are taken")


def shown_image(root: Path, path: object) -> bytes:
    """The bytes of ``images/NNN.png`` in the workspace ``root``. The kernel names the file, so
    a path of another form, one that passes through a symlink, or anything but a plain file,
    such as a pipe that would block, raises rather than being read."""
    if not isinstance(path, str) or not re.fullmatch(r"images/[0-9]{3,}\.png", path):
        raise ValueError(f"not an image the cell showed: {path!r}")
    folder = os.open(root / "images", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        file = os.open(path.removeprefix("images/"), flags, dir_fd=folder)
    finally:
        os.close(folder)
    if not stat.S_ISREG(os.fstat(file).st_mode):
        os.close(file)
        raise ValueError(f"{path} is not a file")
    with os.fdopen(file, "rb") as opened:
        data = opened.read(SHOWN_IMAGE_BYTES + 1)
    if len(data) > SHOWN_IMAGE_BYTES:
        raise ValueError(f"{path} is larger than {SHOWN_IMAGE_BYTES} bytes")
    return data


def _error(kind: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"error": {"kind": kind, "reason": reason, "extra": extra}}
