"""Code Control: an LLM controls a robot by writing Python cells, served over MCP.

``CodeControl(embodiment).attach(endpoint)`` serves ``python`` beside direct control's ``done``.
``python`` runs ``rua cell`` in the agent's workspace, which sends the cell to the episode's
kernel, a process there whose ``robot`` client sends each call to this control over a unix
socket. ``robot.move`` is the ``move`` tool of direct control: this class builds that tool from
its parent and calls it, so a cell's motion gets the same schema check, refusals, vetoes,
playback and recording.

A request is one row of ``REQUESTS``. A feature adds its handler file, one row there, one method
on ``robot.Robot``, one setting in ``CODE_SETTINGS`` and a section file in ``manual/``.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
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
from fastmcp.server.dependencies import get_context
from mcp.types import ImageContent, TextContent
from PIL import Image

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
from rua.direct.tools import NOTE, bounds, describe, object_schema, part_lines

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from fastmcp.tools import Tool
    from hud.capabilities import Capability
    from hud.environment.workspace import Workspace

    from rua.direct.embodiment import Embodiment
    from rua.direct.recording import Task
    from rua.direct.settings import Settings
    from rua.sim.endpoint import RobotEndpoint

HERE = Path(__file__).parent
HEARTBEAT_S = 60.0
# hud's MCP client drops a stream that sends no byte for 300 s, and one SSE event past 1 MiB. A
# reply streams, so a long cell can send a heartbeat, and its images are fitted under this size.
REPLY_IMAGE_BYTES = 700_000
SHOWN_IMAGE_BYTES = 64 << 20

PYTHON_DESCRIPTION = (
    "Run Python in this episode's kernel and return what it printed, its error if it raised, "
    "the value of its last expression, and the robot's state afterwards. Names, imports and "
    "files in the working directory carry over between calls. `robot` controls the robot, `np` "
    "is numpy, and `show(image)` puts an image in the reply. `MANUAL.md` in the working "
    "directory documents every call."
)
PREVIEW_HINT = (
    " `robot.preview(keyframes)` checks keyframes the way `robot.move` does and moves nothing: "
    "it returns `ok`, the reason and `min_duration_s` instead of raising."
)
VIDEO_HINT = " A video clip of what the cell played follows its reply."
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
    return {
        "state": control.state_of(obs),
        "cameras": cameras,
        "t": len(control.recording.ticks) / control.rate,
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
    handler, idle ones too, and ``cells`` is held by a ``python`` call while its cell runs."""

    cells: asyncio.Lock = field(default_factory=asyncio.Lock)
    turn: asyncio.Lock = field(default_factory=asyncio.Lock)
    server: asyncio.Server | None = None
    requests: set[asyncio.Task[Any]] = field(default_factory=set)
    connections: set[asyncio.Task[Any]] = field(default_factory=set)
    cell: int = 0  # the cell running, 0 for none

    def close(self) -> None:
        for task in (*self.requests, *self.connections):
            task.cancel()
        if self.server is not None:
            self.server.close()


class _StreamingServer(FastMCP):
    """The control's MCP server, answering as an SSE stream, which a heartbeat can keep alive.

    Direct control answers with one JSON body, which cannot carry a byte before the reply and so
    drops at the client's 300 s read timeout. The server also keeps an idle connection open: the
    client retires it first, so a call is never sent on a connection the server just closed.
    """

    async def run_async(self, *args: Any, **kwargs: Any) -> None:
        kwargs["json_response"] = False
        kwargs["uvicorn_config"] = {"timeout_keep_alive": 3600}
        await super().run_async(*args, **kwargs)


class CodeControl(DirectControl):
    """Serve ``python`` over MCP on a ``robot`` capability."""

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
        self.stepper = Stepper(self)
        self._session: _Session | None = None
        self._calls: list[tuple[int, str, str | None]] = []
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

        return fuse_prompt(overview(self.code, self.embodiment.spec()), prompt)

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
        direct.FastMCP = _StreamingServer  # type: ignore[misc]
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
            "memory_mb": self.code["kernel_memory_mb"],
            "file_mb": self.code["kernel_file_mb"],
        }
        (run / "kernel.json").write_text(json.dumps(config))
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
        """What this episode's cells asked of the robot: calls, the most in one cell, the moves
        that were refused or vetoed, and how many of those no later move corrected."""
        per_cell: dict[int, int] = {}
        for cell, _, _ in self._calls:
            per_cell[cell] = per_cell.get(cell, 0) + 1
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
            "most_in_one_cell": max(per_cell.values(), default=0),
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
        async with self._between_cells() as turn, turn:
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
        if direct.FastMCP is _StreamingServer:
            direct.FastMCP = FastMCP  # type: ignore[misc]
        inherited = super()._tools()
        self._move_tool = next(tool for tool in inherited if tool.name == "move")
        properties: dict[str, Any] = {
            "code": {"type": "string", "description": "The cell: Python source."}
        }
        if self.settings["notes"]:
            properties["note"] = {"type": ["string", "null"], "description": NOTE}
        return [
            _SchemaTool(
                name="python",
                description=PYTHON_DESCRIPTION
                + (PREVIEW_HINT if self.code["preview"] else "")
                + (VIDEO_HINT if self.settings["video_native"] else ""),
                parameters=object_schema(properties),
                fn=self._stamped(self._python),
            ),
            *([self._hybrid_move()] if self.code["hybrid"] else []),
            *(tool for tool in inherited if tool.name != "move"),
        ]

    def _hybrid_move(self) -> Tool:
        """Direct control's ``move`` for the agent to call, which takes its turn between cells.

        ``robot.move`` keeps calling the parent's own tool, inside the cell that holds the turn.
        """
        parent = self._move_tool
        return _SchemaTool(
            name=parent.name,
            description=parent.description,
            parameters=parent.parameters,
            fn=self._stamped(self._move_call),
            refuse=self._refuse_call,
        )

    async def _move_call(self, keyframes: list[dict[str, Any]], note: str | None = None) -> Content:
        async with self._between_cells() as turn, turn:
            self.move_tool_calls += 1
            return await self._move(keyframes, note)

    async def _refuse_call(self, reason: str) -> Content:
        async with self._between_cells() as turn, turn:
            self.move_tool_calls += 1
            return await self._refuse(reason)

    @contextlib.asynccontextmanager
    async def _between_cells(self) -> AsyncIterator[asyncio.Lock]:
        """Wait until no cell is running and give the lock that lets one request play at a time:
        a ``move`` call starts only when no cell is running, and a cell starts only when no
        ``move`` call is playing. Turns go in the order they asked."""
        session = await self._open()
        turn = session.cells
        acquiring = asyncio.ensure_future(turn.acquire())
        beats = 0
        try:
            while not (await asyncio.wait({acquiring}, timeout=HEARTBEAT_S))[0]:
                beats += 1
                await _heartbeat(f"a cell is still running ({beats * HEARTBEAT_S:.0f} s)")
        except BaseException:
            if not acquiring.cancel() and not acquiring.cancelled():
                turn.release()
            raise
        try:
            yield session.turn
        finally:
            turn.release()

    def spec_payload(self) -> dict[str, Any]:
        """``robot.spec``: the move tool's text for the parts, and the parts as data."""
        move_text = describe(self._spec, self.settings, cameras=self.camera_text).splitlines()[2:]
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
        (root / ".bash_profile").write_text(workspace.login_profile())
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
            cell = session.cell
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
                    self._calls.append((cell, name, kind))

    async def _done(self, reason: str) -> Content:
        """End the episode for the agent: later moves are refused, and a move still playing,
        from a cell, a thread or a script, stops at the tick it reached."""
        self.recording.done_reason = reason
        if self._session is not None:
            for request in list(self._session.requests):
                request.cancel()
        return await super()._done(reason)

    async def _python(self, code: str, note: str | None = None) -> Content:
        """Run one cell, and keep the video it played, however its moves and steps played it,
        for the reply's stamp."""
        await self.open_recording()
        session = await self._open()
        async with session.cells:
            recorder = self._recorder
            assert recorder is not None
            t0 = recorder.video_end()
            content = await self._run_cell(code)
            self.stepper.record_run()
            t1 = recorder.video_end()
            self._clip = {"t0": t0, "t1": t1, "fps": recorder.video_fps} if t1 > t0 else None
            return content

    async def _run_cell(self, code: str) -> Content:
        """Run ``rua cell`` in the workspace with ``code`` and turn its reply into content."""
        assert self._workspace is not None
        process = await self._workspace.launch([f"{workspace.RUN_DIR}/bin/rua", "cell", "--json"])
        process.stdin.write(code.encode())
        process.stdin.write_eof()
        finished = asyncio.ensure_future(process.complete())
        beats = 0
        try:
            while not (await asyncio.wait({finished}, timeout=HEARTBEAT_S))[0]:
                beats += 1
                await _heartbeat(f"the cell is still running ({beats * HEARTBEAT_S:.0f} s)")
        finally:
            if not finished.done():
                finished.cancel()
                await process.terminate()
        result = finished.result()
        try:
            reply = json.loads(result.stdout)
        except ValueError:
            failure = result.stderr.decode(errors="replace").strip()[-2000:]
            raise ToolError(f"the cell did not run: {failure or 'no output'}") from None
        return await self._content(reply)

    async def cell_mark(self, phase: str, images: list[dict[str, Any]]) -> dict[str, Any]:
        """The start or end of a cell, from ``rua cell``: the ticks played so far, and at the end
        the robot's state for the reply's JSON body. The images the cell showed go to the
        trace."""
        session = self._session
        if phase == "begin":
            self.cells_run += 1
            if session is not None:
                session.cell = self.cells_run
            return {"step": len(self.recording.ticks), "rate": self._rate}
        if session is not None:
            session.cell = 0
        if images:
            await self.record_images(await asyncio.to_thread(self._shown, images, strict=False))
        body: dict[str, Any] = {"step": len(self.recording.ticks)}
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

    def _shown(self, images: list[dict[str, Any]], *, strict: bool) -> dict[str, bytes]:
        """The bytes of each image a cell showed, by path. Unless ``strict``, one that cannot be
        read is left out."""
        assert self._private is not None
        found = {}
        for image in images:
            try:
                found[image["path"]] = shown_image(self._private / "workspace", image["path"])
            except (OSError, ValueError, KeyError, TypeError):
                if strict:
                    raise
        return found

    async def _content(self, reply: dict[str, Any]) -> Content:
        """A ``rua cell`` reply as tool content, its images shrunk to fit one reply."""
        content: Content = []
        if reply["text"]:
            content.append(TextContent(type="text", text=reply["text"]))
        content.append(TextContent(type="text", text=json.dumps(reply["body"])))
        try:
            shown = await asyncio.to_thread(self._shown, reply["images"], strict=True)
            saved = list(shown.values())
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ToolError(f"the cell's images could not be read: {exc!r}") from exc
        fitted = await asyncio.to_thread(_fit, saved)
        for image, (data, size) in zip(reply["images"], fitted, strict=True):
            caption = f"image {image['path']}" + (
                f": {image['caption']}" if image["caption"] else ""
            )
            content.append(TextContent(type="text", text=caption + _smaller(size)))
            content.append(_image(data))
        return content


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


def _fit(originals: list[bytes]) -> list[tuple[bytes, tuple[int, int] | None]]:
    """Each PNG, all shrunk by one factor until together they fit a reply. The size is ``None``
    for an image that is sent as saved."""
    if sum(len(data) for data in originals) * 4 // 3 <= REPLY_IMAGE_BYTES:
        return [(data, None) for data in originals]
    factor = 1.0
    while True:
        factor *= 0.8
        shrunk = []
        for data in originals:
            with Image.open(io.BytesIO(data)) as image:
                size = (max(1, round(image.width * factor)), max(1, round(image.height * factor)))
                shrunk.append(
                    (_png_bytes(image.convert("RGB").resize(size, Image.Resampling.LANCZOS)), size)
                )
        if sum(len(data) for data, _ in shrunk) * 4 // 3 <= REPLY_IMAGE_BYTES or factor < 0.05:
            return shrunk


def _png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def _smaller(size: tuple[int, int] | None) -> str:
    return "" if size is None else f" (shown at {size[0]}x{size[1]}; the saved file is larger)"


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


def _image(data: bytes) -> ImageContent:
    return ImageContent(type="image", data=base64.b64encode(data).decode(), mime_type="image/png")


def _error(kind: str, reason: str, **extra: Any) -> dict[str, Any]:
    return {"error": {"kind": kind, "reason": reason, "extra": extra}}


async def _heartbeat(message: str) -> None:
    """A log line to the client, so a silent cell does not look like a dead connection."""
    with contextlib.suppress(Exception):
        await get_context().info(message)
