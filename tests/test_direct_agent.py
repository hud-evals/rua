"""The direct-control agent: its prompt, its config, and what it sends a Claude model.

A fake Anthropic client plays a fixed script of tool calls against the cube sim, so the
requests the agent builds are the real ones and no model is called.
"""

from __future__ import annotations

import copy
import hashlib
import re
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from anthropic import Omit
from anthropic.types.beta import BetaMessage, BetaTextBlock, BetaToolUseBlock, BetaUsage
from hud import Task as HudTask
from hud.eval.run import rollout
from hud.runtime import LocalRuntime

from rua.direct import (
    OVERVIEW_SEPARATOR,
    SETTINGS,
    DirectControl,
    Settings,
    create_direct_agent,
    fuse_prompt,
    read_settings,
)
from rua.direct import (
    overview as direct_overview,
)
from rua.direct.agent import OPENAI_LIMITATION
from rua.direct.rotation import GIMBAL_LOCK

from .cube_sim import LIFT_TASK, cube_embodiment
from .sims import arm_env, cube_sim, filled

if TYPE_CHECKING:
    from pathlib import Path

SPEC = cube_embodiment().spec()
CAMERAS = 2
PLAYED = '{"status"'
TURNS = 15
SCRIPTED_MAX_TURNS = 37
MOTION = read_settings({"frame_history": (-14.0, -7.0, 0.0)})


def overview(settings, spec, max_turns=5):
    return direct_overview(settings, spec, max_turns=max_turns)


CATALOG = {"claude-test": "claude", "gpt-test": "openai"}


@pytest.fixture(autouse=True)
def gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    """A signed-in gateway whose catalog holds one Claude and one OpenAI model."""

    def resolve(model: str) -> SimpleNamespace:
        return SimpleNamespace(sdk_agent_type=CATALOG[model], model_name=model)

    monkeypatch.setattr("hud.agents.settings.api_key", "test-key")
    monkeypatch.setattr("hud.agents.resolve_gateway_model", resolve)
    monkeypatch.setattr("rua.direct.agent.resolve_gateway_model", resolve)


class Stream:
    """What ``client.beta.messages.stream`` returns: an empty event stream and a final message."""

    def __init__(self, message: BetaMessage) -> None:
        self.message = message

    async def __aenter__(self) -> Stream:
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def __aiter__(self) -> Stream:
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration

    async def get_final_message(self) -> BetaMessage:
        return self.message


class FakeAnthropic:
    """Calls ``move`` ``TURNS`` times, then answers in text. Keeps every request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self.stream))

    def stream(self, **request: Any) -> Stream:
        self.requests.append(copy.deepcopy(request))
        turn = len(self.requests)
        if turn > TURNS:
            return Stream(self.message([BetaTextBlock(type="text", text="Done.")], "end_turn"))
        tool = next(t for t in request["tools"] if t["name"].endswith("move"))
        side = 4.0 if turn % 2 else -4.0
        arguments = filled(
            tool["input_schema"],
            {"keyframes": [{"t": 0.5, "arm": {"j1": side}}], "note": f"turn {turn}"},
        )
        call = BetaToolUseBlock(
            type="tool_use", id=f"call_{turn}", name=tool["name"], input=arguments
        )
        return Stream(self.message([call], "tool_use"))

    @staticmethod
    def message(content: list[Any], reason: str) -> BetaMessage:
        return BetaMessage(
            id="msg",
            type="message",
            role="assistant",
            model="fake",
            content=content,
            stop_reason=reason,
            usage=BetaUsage(input_tokens=1, output_tokens=1),
        )

    def images_in(self, request: dict[str, Any]) -> int:
        return len(self.blocks(request, "image"))

    def texts_in(self, request: dict[str, Any]) -> list[str]:
        return [block["text"] for block in self.blocks(request, "text")]

    @staticmethod
    def blocks(request: dict[str, Any], kind: str) -> list[dict[str, Any]]:
        found = []
        for message in request["messages"]:
            if message["role"] != "user" or not isinstance(message["content"], list):
                continue
            for block in message["content"]:
                if block.get("type") != "tool_result":
                    continue
                found += [b for b in block["content"] if b.get("type") == kind]
        return found


async def play(
    tmp_path: Path, *, image_turns: int | None = 10, settings: Settings | None = None
) -> FakeAnthropic:
    settings = settings or SETTINGS
    fake = FakeAnthropic()
    embodiment = cube_embodiment("joint_abs")
    agent = create_direct_agent(
        "claude-test",
        spec=embodiment.spec(),
        settings=settings,
        cameras=CAMERAS,
        max_turns=TURNS + 5,
        image_turns=image_turns,
        model_client=fake,
    )
    control = DirectControl(embodiment, settings=settings)
    async with arm_env(cube_sim(tmp_path, reference="joint_abs"), control, LIFT_TASK) as env:
        await rollout(HudTask(env="arm", id="reach"), agent, runtime=LocalRuntime(env))
    return fake


def test_a_claude_agent_keeps_the_images_of_ten_turns() -> None:
    agent = create_direct_agent(
        "claude-test", spec=SPEC, settings=SETTINGS, cameras=CAMERAS, max_turns=SCRIPTED_MAX_TURNS
    )

    assert agent.config.max_tool_result_images == 20
    assert agent.config.max_steps == SCRIPTED_MAX_TURNS
    assert agent.overview == overview(SETTINGS, SPEC, SCRIPTED_MAX_TURNS)
    assert agent.config.thinking == {"type": "adaptive"}


def test_the_axes_format_refuses_a_spec_without_axes_before_any_turn() -> None:
    spec = cube_embodiment(axes=False).spec()

    with pytest.raises(ValueError, match=r"rotation.*axes.*arm.*declare.*offsets.*euler"):
        create_direct_agent(
            "claude-test",
            spec=spec,
            settings=read_settings(dict(rotation="axes")),
            cameras=CAMERAS,
            max_turns=5,
        )


def test_motion_frames_triple_the_image_limit() -> None:
    agent = create_direct_agent(
        "claude-test", spec=SPEC, settings=MOTION, cameras=CAMERAS, max_turns=5
    )

    assert agent.config.max_tool_result_images == 60


def test_observed_keyframes_raise_the_image_limit_to_the_most_a_reply_carries() -> None:
    settings = read_settings(dict(frame_history=(-14.0, 0.0), observe=True))
    agent = create_direct_agent(
        "claude-test", spec=SPEC, settings=settings, cameras=CAMERAS, max_turns=5, image_turns=5
    )

    assert agent.config.max_tool_result_images == 5 * CAMERAS * (2 + 5)


def test_a_three_camera_observe_config_is_capped_at_the_claude_image_limit() -> None:
    agent = create_direct_agent(
        "claude-test",
        spec=SPEC,
        settings=read_settings(dict(observe=True)),
        cameras=3,
        max_turns=5,
        image_turns=10,
    )

    assert agent.config.max_tool_result_images == 100


@pytest.mark.parametrize(
    ("settings", "cameras", "image_turns", "limit"),
    [
        (SETTINGS, 3, 10, 30),
        (MOTION, 3, 10, 90),
        (MOTION, 2, 10, 60),
        (read_settings(dict(frame_history=(0.0,), observe=True)), 2, 8, 96),
        (read_settings(dict(frame_history=(-30.0, -20.0, -10.0, -5.0, 0.0))), 2, 10, 100),
    ],
)
def test_configs_within_the_claude_image_limit_are_unchanged(
    settings: Settings, cameras: int, image_turns: int, limit: int
) -> None:
    agent = create_direct_agent(
        "claude-test",
        spec=SPEC,
        settings=settings,
        cameras=cameras,
        max_turns=5,
        image_turns=image_turns,
    )

    assert agent.config.max_tool_result_images == limit


def test_the_variables_reach_the_agent_and_the_control_alike(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUA_DC_FRAME_HISTORY", "-14,-7,0")
    monkeypatch.setenv("RUA_DC_HINDSIGHT", "1")

    agent = create_direct_agent("claude-test", spec=SPEC, cameras=CAMERAS, max_turns=5)
    control = DirectControl(cube_embodiment("joint_abs"))

    assert agent.config.max_tool_result_images == 60
    assert "recent moments" in agent.overview
    assert "`hindsight`" in agent.overview
    assert control.settings["frame_history"] == (-14, -7, 0)
    assert control.settings["hindsight"] is True
    assert agent.overview == overview(control.settings, SPEC)


def test_the_image_limit_follows_the_cameras_and_the_frame_history() -> None:
    settings = SETTINGS
    agent = create_direct_agent(
        "claude-test", spec=SPEC, settings=settings, cameras=3, max_turns=5, image_turns=4
    )

    assert agent.config.max_tool_result_images == 12


def test_no_image_horizon_leaves_the_limit_unset() -> None:
    agent = create_direct_agent(
        "claude-test",
        spec=SPEC,
        settings=SETTINGS,
        cameras=CAMERAS,
        max_turns=5,
        image_turns=None,
    )

    assert agent.config.max_tool_result_images is None
    assert agent.config.thinking is None


def test_an_openai_agent_is_refused_an_image_horizon_and_told_why() -> None:
    with pytest.raises(ValueError, match="server-side") as refused:
        create_direct_agent("gpt-test", spec=SPEC, settings=SETTINGS, cameras=CAMERAS, max_turns=5)

    assert OPENAI_LIMITATION in str(refused.value)
    assert "image_turns=None" in str(refused.value)


def test_an_openai_agent_builds_without_an_image_horizon() -> None:
    agent = create_direct_agent(
        "gpt-test",
        spec=SPEC,
        settings=SETTINGS,
        cameras=CAMERAS,
        max_turns=5,
        image_turns=None,
    )

    assert agent.config.max_steps == 5
    assert agent.overview == overview(SETTINGS, SPEC)


def test_the_prompt_gives_the_number_of_calls_and_no_time_limit_on_the_episode() -> None:
    for settings in (
        SETTINGS,
        read_settings(dict(hindsight=True, settle=True)),
        read_settings(dict(notes=False)),
        read_settings(dict(observe=True)),
    ):
        prompt = overview(settings, SPEC, SCRIPTED_MAX_TURNS)

        assert f"You have up to {SCRIPTED_MAX_TURNS} calls in this episode." in prompt
        assert not re.search(r"budget|time limit|remaining", prompt.replace(GIMBAL_LOCK, ""), re.I)


def test_the_prompt_names_the_robot_when_the_spec_does() -> None:
    named = replace(SPEC, name="RoboDojo (two ARX X5 arms)")

    assert "a robot named RoboDojo (two ARX X5 arms) through tool calls" in overview(
        SETTINGS, named
    )
    assert "a robot through tool calls" in overview(SETTINGS, SPEC)


def test_the_prompt_says_a_hand_moves_in_straight_lines_and_a_move_may_be_refused() -> None:
    prompt = overview(SETTINGS, SPEC)

    assert prompt.count("a hand moves in straight lines") == 1
    assert "Each move starts from the arm's current posture" in prompt
    assert "refused before it plays, and the refusal says how close the hand can get" in prompt
    assert "When trying to change posture, for example to reach a pose" in prompt
    assert "Be careful" not in prompt


def test_the_prompt_for_joints_has_no_hand_path_posture_or_reach_text() -> None:
    joints = cube_embodiment("joint_abs").spec()
    prompt = overview(SETTINGS, joints)

    assert "joint values for arm" in prompt
    assert '"arm": {"joint1"' in prompt or '"arm": {"j' in prompt
    for gone in ("straight line", "posture", "can't reach", "how close the hand"):
        assert gone not in prompt
    assert "a joint held back by the table, an object or another arm shows in the gap" in (
        prompt.replace("A joint", "a joint")
    )
    assert "max_deg" in prompt


def test_a_keyframe_is_explained_with_its_values_and_an_example() -> None:
    prompt = overview(SETTINGS, SPEC)

    assert "A keyframe has a time t, in seconds after the call starts, and the values for the" in (
        prompt.replace("\n", " ")
    )
    assert "a pose for arm, a closure for gripper" in prompt
    assert re.search(r'For example, \{"t": 2\.0, "arm": \{[^}]*\}\} puts arm at x = ', prompt)
    assert "Look at the part positions and the images" in prompt
    assert "smoothly" not in prompt
    assert "most_along in its gap is the axis with the largest miss" in prompt


def test_the_ten_second_cut_is_plain_and_the_next_call_is_the_one_to_adjust() -> None:
    prompt = overview(SETTINGS, SPEC)

    assert "keyframes past 10 s are not played. The call stops there" in prompt
    assert "Adjust the next call." in prompt
    assert "send it again" not in prompt
    assert "To grasp" not in prompt


def test_done_is_in_the_prompt_only_when_notes_are_on() -> None:
    assert "`done`" in overview(read_settings(dict(notes=True)), SPEC)
    assert "`done`" not in overview(read_settings(dict(notes=False)), SPEC)
    assert "`hindsight`" not in overview(SETTINGS, SPEC)
    assert "`hindsight`" in overview(read_settings(dict(hindsight=True)), SPEC)


def test_the_prompt_says_which_moments_the_cameras_show() -> None:
    assert "one image from each camera" in overview(SETTINGS, SPEC)
    assert "recent moments" not in overview(SETTINGS, SPEC)
    assert "several recent moments, oldest first and ending with now" in overview(MOTION, SPEC)


def test_the_prompt_mentions_observe_only_when_observe_is_on() -> None:
    assert "observe" not in overview(SETTINGS, SPEC)
    assert "observe set to true adds a snapshot of every camera at its t" in overview(
        read_settings(dict(observe=True)), SPEC
    )


def test_the_prompt_follows_the_path_density() -> None:
    assert "keyframe" in overview(SETTINGS, SPEC)
    assert "keyframe" not in overview(read_settings(dict(path_density="per_tick")), SPEC)


@pytest.mark.parametrize(("settings", "per_turn"), [(SETTINGS, 2), (MOTION, 6)])
async def test_after_ten_turns_older_images_become_stubs_and_all_text_stays(
    tmp_path: Path, settings: Settings, per_turn: int
) -> None:
    fake = await play(tmp_path, settings=settings)

    last = fake.requests[TURNS]
    assert len(fake.requests) == TURNS + 1
    assert fake.images_in(last) == 10 * per_turn
    texts = fake.texts_in(last)
    assert sum(text.startswith(PLAYED) for text in texts) == TURNS
    stubs = sum("omitted by image-history policy" in text for text in texts)
    assert stubs == (TURNS - 10) * per_turn
    assert [fake.images_in(r) for r in fake.requests[1:11]] == [per_turn * n for n in range(1, 11)]
    assert max(fake.images_in(r) for r in fake.requests) == 10 * per_turn


async def test_every_earlier_reply_text_survives_in_the_last_request(tmp_path: Path) -> None:
    fake = await play(tmp_path)

    earlier = set()
    for request in fake.requests[1:TURNS]:
        earlier |= {t for t in fake.texts_in(request) if t.startswith("Played")}
    assert earlier <= set(fake.texts_in(fake.requests[TURNS]))


async def test_no_horizon_keeps_every_image(tmp_path: Path) -> None:
    fake = await play(tmp_path, image_turns=None)

    assert fake.images_in(fake.requests[TURNS]) == TURNS * 2


async def test_the_model_is_served_move_and_done_and_nothing_else(
    tmp_path: Path,
) -> None:
    fake = await play(tmp_path)

    names = {tool["name"].rsplit("__", 1)[-1] for tool in fake.requests[0]["tools"]}
    assert names == {"move", "done"}
    served = str(fake.requests[0]["tools"]) + str(fake.requests[0]["system"])
    assert not re.search(r"budget", served.replace(GIMBAL_LOCK, ""), re.I)


async def test_the_model_gets_no_system_prompt_and_one_fused_first_user_message(
    tmp_path: Path,
) -> None:
    fake = await play(tmp_path)

    spec = cube_embodiment("joint_abs").spec()
    expected = overview(SETTINGS, spec, TURNS + 5) + OVERVIEW_SEPARATOR + LIFT_TASK.instruction
    for request in fake.requests:
        assert isinstance(request.get("system", Omit()), Omit)
        first = request["messages"][0]
        assert first["role"] == "user"
        assert [block["text"] for block in first["content"]] == [expected]
        assert [m["role"] for m in request["messages"]].count("system") == 0
    assert fuse_prompt(overview(SETTINGS, spec, TURNS + 5), LIFT_TASK.instruction) == expected


def test_a_system_prompt_is_refused_because_nothing_goes_there() -> None:
    with pytest.raises(ValueError, match="nothing goes in the system prompt"):
        create_direct_agent(
            "claude-test",
            spec=SPEC,
            settings=SETTINGS,
            cameras=CAMERAS,
            max_turns=5,
            system_prompt="be brief",
        )


OVERVIEW_SHA256 = {
    "joint_abs": (3524, "4bd9c77a3bd8679a5216db321fe2f6953f46a0db37905cb350714c1595110f86"),
    "ee_abs": (5223, "3e292802fb4d40f93cc6d228ea225a7024ea9bb3b6c8495c13a072a6470a83f1"),
}


@pytest.mark.parametrize("reference", sorted(OVERVIEW_SHA256))
def test_the_overview_text_is_byte_identical_to_the_one_rua_sent_as_the_system_prompt(
    reference: str,
) -> None:
    text = direct_overview(SETTINGS, cube_embodiment(reference).spec(), max_turns=37)

    length, sha256 = OVERVIEW_SHA256[reference]
    assert len(text) == length
    assert hashlib.sha256(text.encode()).hexdigest() == sha256


def test_the_fused_message_is_the_overview_bytes_then_two_newlines_then_the_task_bytes() -> None:
    text = direct_overview(SETTINGS, SPEC, max_turns=37)
    task = "Lift the cube 5 cm.\n\nA second paragraph, with \u00e9 and a trailing space. "

    fused = fuse_prompt(text, task)

    assert OVERVIEW_SEPARATOR == "\n\n"
    assert fused.encode() == text.encode() + b"\n\n" + task.encode()


def test_the_overview_goes_in_the_user_message_by_default() -> None:
    assert SETTINGS["overview_placement"] == "user"
    assert read_settings({}, {})["overview_placement"] == "user"


def test_the_placement_reads_its_variable_and_names_a_bad_value() -> None:
    assert read_settings({}, {"RUA_DC_OVERVIEW_PLACEMENT": "system"})["overview_placement"] == (
        "system"
    )
    with pytest.raises(ValueError, match=r"RUA_DC_OVERVIEW_PLACEMENT='both'.*user.*system"):
        read_settings({}, {"RUA_DC_OVERVIEW_PLACEMENT": "both"})


def test_the_system_placement_sets_the_overview_as_the_system_prompt() -> None:
    settings = read_settings({"overview_placement": "system"}, {})

    agent = create_direct_agent(
        "claude-test", spec=SPEC, settings=settings, cameras=CAMERAS, max_turns=SCRIPTED_MAX_TURNS
    )

    assert agent.config.system_prompt == overview(settings, SPEC, SCRIPTED_MAX_TURNS)
    assert not hasattr(agent, "overview")


async def test_the_system_placement_sends_the_overview_as_the_system_prompt_and_the_task_alone(
    tmp_path: Path,
) -> None:
    settings = read_settings({"overview_placement": "system"}, {})

    fake = await play(tmp_path, settings=settings)

    expected = overview(settings, cube_embodiment("joint_abs").spec(), TURNS + 5)
    for request in fake.requests:
        system = request["system"]
        assert (system if isinstance(system, str) else "".join(b["text"] for b in system)) == (
            expected
        )
        first = request["messages"][0]
        assert first["role"] == "user"
        assert [block["text"] for block in first["content"]] == [LIFT_TASK.instruction]
