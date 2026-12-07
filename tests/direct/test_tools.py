from __future__ import annotations

import copy
import json
import math
import re

import pytest
from hud.agents.openai.tools.strict_schema import ensure_strict_json_schema
from jsonschema import ValidationError, validate

from rua.direct import SETTINGS, Dim, Part, RobotSpec, read_settings
from rua.direct.agent import overview
from rua.direct.rotation import GIMBAL_LOCK
from rua.direct.tools import describe, move_schema
from tests.direct.conftest import arm_spec, base_spec

HEAD = Part(
    "head",
    "joint_abs",
    (Dim("neck_yaw", "rad", -math.radians(70), math.radians(70), 1.0),),
)
LIFT = Part("torso", "joint_abs", (Dim("lift", "m", 0.0, 0.35, 0.1),))


def whole_robot() -> RobotSpec:
    arm, gripper = arm_spec().parts
    return RobotSpec(
        "mobile_manipulator",
        "base_vel + ee_abs",
        (*base_spec().parts, LIFT, HEAD, arm, gripper),
    )


def keyframe_of(schema):
    return schema["properties"]["keyframes"]["items"]


def test_the_schema_has_optional_nested_parts_with_degree_ranges_and_null(spec):
    schema = move_schema(spec, SETTINGS)
    keyframes = schema["properties"]["keyframes"]
    keyframe = keyframe_of(schema)

    assert schema["required"] == ["keyframes"]
    assert schema["additionalProperties"] is False
    assert keyframes["minItems"] == 1
    assert keyframes["maxItems"] == 10
    assert keyframe["required"] == ["t"]
    assert keyframe["additionalProperties"] is False
    assert keyframe["properties"]["t"]["exclusiveMinimum"] == 0
    arm = keyframe["properties"]["arm"]
    assert arm["type"] == ["object", "null"]
    assert arm["additionalProperties"] is False
    assert "required" not in arm
    assert arm["properties"]["x"] == {
        "type": ["number", "null"],
        "minimum": 0.0,
        "maximum": 0.7,
        "description": "m",
    }
    assert (arm["properties"]["yaw"]["minimum"], arm["properties"]["yaw"]["maximum"]) == (-180, 180)
    gripper = keyframe["properties"]["gripper"]
    assert (gripper["type"], gripper["minimum"], gripper["maximum"]) == (["number", "null"], 0, 1)


def test_an_ee_delta_part_takes_offsets_up_to_its_range_and_half_turns():
    arm = keyframe_of(move_schema(arm_spec("ee_delta"), SETTINGS))["properties"]["arm"]

    assert (arm["properties"]["x"]["minimum"], arm["properties"]["x"]["maximum"]) == (-0.7, 0.7)
    assert (arm["properties"]["roll"]["minimum"], arm["properties"]["roll"]["maximum"]) == (
        -180,
        180,
    )


def test_a_joint_part_takes_degrees_and_a_prismatic_one_metres():
    head = keyframe_of(move_schema(whole_robot(), SETTINGS))["properties"]
    assert head["head"]["properties"]["neck_yaw"]["maximum"] == pytest.approx(70)
    assert head["torso"]["properties"]["lift"]["maximum"] == 0.35


def test_the_keyframe_cap_and_t_follow_the_settings(spec):
    capped = move_schema(spec, read_settings(dict(max_keyframes=4)))
    assert capped["properties"]["keyframes"]["maxItems"] == 4
    per_tick = move_schema(spec, read_settings(dict(path_density="per_tick")))
    assert "t" not in keyframe_of(per_tick)["properties"]
    assert "required" not in keyframe_of(per_tick)
    assert "note" not in move_schema(spec, read_settings(dict(notes=False)))["properties"]


def test_observe_is_in_the_schema_and_description_only_when_observe_is_on(spec):
    assert "observe" not in keyframe_of(move_schema(spec, SETTINGS))["properties"]
    assert "observe" not in describe(spec, SETTINGS, cameras="")

    settings = read_settings(dict(observe=True))
    schema = move_schema(spec, settings)
    assert keyframe_of(schema)["properties"]["observe"]["type"] == ["boolean", "null"]
    assert keyframe_of(schema)["required"] == ["t"]
    validate({"keyframes": [{"t": 1.0, "observe": True}]}, schema)
    with pytest.raises(ValidationError):
        validate({"keyframes": [{"t": 1.0, "observe": "yes"}]}, schema)
    strict = ensure_strict_json_schema(copy.deepcopy(schema))
    validate(
        {"keyframes": [{"t": 1.0, "arm": None, "gripper": None, "observe": None}], "note": None},
        strict,
    )
    text = describe(spec, settings, cameras="")
    assert "every camera at its t, captioned with that t" in text
    assert "At most 5 keyframes of a call may observe" in text
    assert "give keyframes with only t and observe" in text
    assert "give rows with only observe" in describe(
        spec, read_settings(dict(path_density="per_tick", observe=True)), cameras=""
    )


def test_a_pause_does_not_promise_that_a_velocity_part_stops():
    base = base_spec()
    prompt = overview(SETTINGS, base, max_turns=5)
    tool = describe(base, SETTINGS, cameras="")

    assert "holds the whole robot" not in prompt
    assert "holds the robot still" not in tool
    assert "command 0 to stop it" in prompt
    assert "The robot moves smoothly through the keyframes" not in prompt


def test_the_motion_section_states_only_what_the_solver_does(spec):
    keyframes = describe(spec, SETTINGS, cameras="")
    rows = describe(spec, read_settings(dict(path_density="per_tick")), cameras="")

    assert "A rotation turns along the shortest arc between keyframes." in keyframes
    for invented in ("easing", "slows to a stop", "The path starts"):
        assert invented not in keyframes
    assert "at its t" not in rows


def test_an_out_of_range_value_names_its_path(spec):
    call = {"keyframes": [{"t": 1}, {"t": 2, "arm": {"x": 0.95}}]}
    with pytest.raises(ValidationError) as caught:
        validate(call, move_schema(spec, SETTINGS))

    assert "/".join(str(step) for step in caught.value.absolute_path) == "keyframes/1/arm/x"
    assert "0.95 is greater than the maximum of 0.7" in caught.value.message


@pytest.mark.parametrize(
    "call",
    [
        {"keyframes": [{"arm": {"x": 0.3}}]},
        {"keyframes": [{"t": 0, "arm": {"x": 0.3}}]},
        {"keyframes": [{"t": 1, "wrist": {"x": 0.3}}]},
        {"keyframes": [{"t": 1, "arm": {"q": 0.3}}]},
        {"keyframes": [{"t": 1, "gripper": {"grip": 1}}]},
        {"keyframes": []},
        {"keyframes": [{"t": i + 1} for i in range(11)]},
    ],
)
def test_the_schema_rejects_a_malformed_call(spec, call):
    with pytest.raises(ValidationError):
        validate(call, move_schema(spec, SETTINGS))


def test_strict_mode_still_lets_a_keyframe_omit_dimensions_with_null(spec):
    original = move_schema(spec, SETTINGS)
    strict = ensure_strict_json_schema(copy.deepcopy(original))
    keyframe = keyframe_of(strict)
    assert set(keyframe["required"]) == set(keyframe["properties"])
    assert set(keyframe["properties"]["arm"]["required"]) == set(
        keyframe["properties"]["arm"]["properties"]
    )

    nulls = {name: None for name in keyframe["properties"]["arm"]["properties"]}
    call = {
        "keyframes": [{"t": 2.0, "arm": {**nulls, "x": 0.4}, "gripper": None}],
        "note": None,
    }
    validate(call, strict)
    validate(call, original)
    only_t = {"keyframes": [{"t": 1.0, "arm": None, "gripper": None}], "note": None}
    validate(only_t, strict)
    validate(only_t, original)


def test_the_description_has_a_line_per_space_and_an_example_naming_every_part_type():
    spec = whole_robot()
    text = describe(spec, SETTINGS, cameras="")
    lines = [line for line in text.splitlines() if line.startswith("- ")]

    assert [line.split(":")[0] for line in lines] == [
        "- base",
        "- torso, head",
        "- arm",
        "- gripper",
    ]
    assert any(line.startswith("- gripper: how closed the jaws should be") for line in lines)
    assert any(line.startswith("- base: the speed the base should move at") for line in lines)
    assert "x forward, y left and z up" in text
    assert "up to 10 keyframes" in text

    example = json.loads(text.splitlines()[-1])
    named = {name for keyframe in example for name in keyframe} - {"t"}
    assert named == {"base", "torso", "arm", "gripper"}
    validate({"keyframes": example}, move_schema(spec, SETTINGS))


def test_the_description_states_no_budget():
    text = describe(whole_robot(), SETTINGS, cameras="")
    assert not re.search(
        r"budget|remaining|time limit|simulated|wait", text.replace(GIMBAL_LOCK, ""), re.I
    )
