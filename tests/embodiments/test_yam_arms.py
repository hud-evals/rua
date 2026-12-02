"""Two YAM arms 60 cm apart served as one robot by ``yam_arms``, with and without the opt-in
arm-arm check."""

from __future__ import annotations

import logging
import time

import mujoco
import numpy as np
import pytest

from rua.embodiments import yam
from rua.embodiments.collision import Planned
from rua.embodiments.composite import Composite
from rua.embodiments.mujoco_clash import ModelClash
from rua.embodiments.yam import GRIPPER_OPEN_M, YamEmbodiment, yam_arms
from rua.embodiments.yam_sim import HOME_Q, RATE
from rua.environment.control import Call, Settings, Veto, parse, through

pytestmark = pytest.mark.yam

KEYS = {"left": "observation/left", "right": "observation/right"}
HOME = {key: np.array([*HOME_Q, GRIPPER_OPEN_M]) for key in KEYS.values()}
# Both shoulders turned 60 degrees inwards with the forearms out: the forearms cross.
INWARD = {"j1": 60.0, "j2": 106.0, "j3": 92.0}


def mount(y: float) -> np.ndarray:
    transform = np.eye(4)
    transform[1, 3] = y
    return transform


MOUNTS = {"left": mount(0.3), "right": mount(-0.3)}


@pytest.fixture(scope="module")
def joints():
    return yam_arms(MOUNTS, state_keys=KEYS, reference="joint_abs", clash=True)


@pytest.fixture(scope="module")
def hands():
    return yam_arms(MOUNTS, state_keys=KEYS)


def realize(robot, *keyframes, state=HOME):
    measured = robot.measure(state)
    spec = robot.spec()
    start = spec.flatten(measured)
    call = parse(list(keyframes), None, spec=spec, start=start, settings=Settings(), rate=RATE)
    assert isinstance(call, Call), call
    return robot.realize(through(call, start, spec, RATE, "keyframes"), measured)


def inward(sign: float) -> dict[str, float]:
    return {**INWARD, "j1": sign * INWARD["j1"]}


def test_two_arms_turned_into_each_other_are_vetoed_naming_both_arms_and_what_touches(joints):
    veto = realize(joints, {"t": 3.0, "left_arm": inward(-1), "right_arm": inward(1)})

    assert isinstance(veto, Veto)
    assert veto.min_duration_s is None
    assert veto.reason.startswith("left_arm and right_arm, keyframe 1: collision, left ")
    assert " would hit right " in veto.reason
    assert veto.reason.endswith(" s.")


def test_one_arm_turned_in_alone_does_not_reach_the_other_and_plays(joints):
    rows = realize(joints, {"t": 3.0, "left_arm": inward(-1)})

    assert not isinstance(rows, Veto)
    assert rows.shape == (45, 14)


def test_a_path_that_crosses_the_other_arm_and_comes_back_is_vetoed_on_its_first_keyframe(joints):
    home = {f"j{i + 1}": float(np.degrees(v)) for i, v in enumerate(HOME_Q[:3])}
    veto = realize(
        joints,
        {"t": 3.0, "left_arm": inward(-1), "right_arm": inward(1)},
        {"t": 6.0, "left_arm": home, "right_arm": home},
    )

    assert isinstance(veto, Veto)
    assert veto.reason.startswith("left_arm and right_arm, keyframe 1: collision")


def test_an_arms_own_veto_comes_before_the_arm_arm_check(joints):
    # j2 at 106 and j3 at 40 folds the left gripper into its own base.
    veto = realize(
        joints,
        {"t": 3.0, "left_arm": {"j1": -60.0, "j2": 106.0, "j3": 40.0}, "right_arm": inward(1)},
    )

    assert isinstance(veto, Veto)
    assert veto.reason.startswith("left_arm, keyframe 1: self-collision")


def test_hand_poses_are_in_the_shared_base_frame(hands):
    measured = hands.measure(HOME)
    single = YamEmbodiment().measure({"observation/state": HOME[KEYS["left"]]})["arm"]

    shift = np.array([0.0, 0.3, 0.0])
    np.testing.assert_allclose(measured["left_arm"][:3], single[:3] + shift, atol=1e-9)
    np.testing.assert_allclose(measured["right_arm"][:3], single[:3] - shift, atol=1e-9)
    x, y = hands.spec().part("left_arm").dims[:2]
    np.testing.assert_allclose([x.low, x.high, y.low, y.high], [-0.6, 0.6, -0.3, 0.9])


def test_a_hand_target_in_the_shared_frame_solves_as_the_same_target_in_the_arms_own_frame(
    hands,
):
    rows = realize(hands, {"t": 2.0, "left_arm": {"x": 0.35, "y": 0.35}})
    alone = YamEmbodiment()
    measured = alone.measure({"observation/state": HOME[KEYS["left"]]})
    spec = alone.spec()
    start = spec.flatten(measured)
    call = parse(
        [{"t": 2.0, "arm": {"x": 0.35, "y": 0.05}}],
        None,
        spec=spec,
        start=start,
        settings=Settings(),
        rate=RATE,
    )
    assert isinstance(call, Call)
    single = alone.realize(through(call, start, spec, RATE, "keyframes"), measured)

    assert not isinstance(rows, Veto) and not isinstance(single, Veto)
    np.testing.assert_allclose(rows[:, :7], single, atol=1e-6)


def test_a_single_arm_without_a_mount_is_unchanged():
    yam = YamEmbodiment()

    assert yam.base_from_arm is None
    assert yam.spec() == YamEmbodiment(base_from_arm=np.eye(4)).spec()


def test_a_mount_must_be_a_rigid_transform():
    with pytest.raises(ValueError, match="rigid"):
        YamEmbodiment(base_from_arm=np.diag([2.0, 1.0, 1.0, 1.0]))


def test_a_model_with_no_bodies_for_a_member_is_refused():
    model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")

    with pytest.raises(ValueError, match="left_"):
        ModelClash(model, {"left": lambda rows: rows})


def test_the_arm_arm_check_costs_well_under_a_millisecond_a_tick(joints):
    clash = joints._clash  # noqa: SLF001
    rows = np.tile(np.array([*HOME_Q, 0.0]), (150, 1))
    planned = {
        name: Planned(YamEmbodiment("joint_abs").spec(), {}, rows) for name in ("left", "right")
    }
    started = time.perf_counter()
    assert clash(planned) is None
    per_tick = (time.perf_counter() - started) / len(rows)

    assert per_tick < 1e-3


def test_by_default_two_arms_turned_into_each_other_play():
    robot = yam_arms(MOUNTS, state_keys=KEYS, reference="joint_abs")

    rows = realize(robot, {"t": 3.0, "left_arm": inward(-1), "right_arm": inward(1)})

    assert not isinstance(rows, Veto)
    assert rows.shape == (45, 14)


def test_a_clash_model_that_cannot_be_built_logs_a_warning_and_serves_the_arms_unchecked(
    monkeypatch, caplog
):
    def broken(mounts):
        raise RuntimeError("no menagerie")

    monkeypatch.setattr(yam, "_arms_model", broken)
    with caplog.at_level(logging.WARNING):
        robot = yam_arms(MOUNTS, state_keys=KEYS, reference="joint_abs", clash=True)

    assert "no arm-arm check" in caplog.text
    rows = realize(robot, {"t": 3.0, "left_arm": inward(-1), "right_arm": inward(1)})
    assert not isinstance(rows, Veto)


def test_a_clash_check_that_raises_logs_a_warning_and_the_call_plays(caplog):
    def broken(members):
        raise RuntimeError("bad geometry")

    members = {name: YamEmbodiment("joint_abs", state_key=KEYS[name]) for name in KEYS}
    robot = Composite(members, columns={"left": range(7), "right": range(7, 14)}, clash=broken)

    with caplog.at_level(logging.WARNING):
        rows = realize(robot, {"t": 3.0, "left_arm": inward(-1), "right_arm": inward(1)})

    assert not isinstance(rows, Veto)
    assert "arm-arm check failed" in caplog.text
