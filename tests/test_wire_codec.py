"""The wire bytes are fixed: frames captured from the codec rua used before it owned one."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from rua.capabilities import packb, unpackb

GOLDEN = {
    "greeting": (
        "83aa726f626f745f74797065a379616dac636f6e74726f6c5f726174650a"
        "ae636c61696d5f7265717569726564c3"
    ),
    "claim": ("81a5636c61696dc0"),
    "action": (
        "81a7616374696f6e7384c40b5f5f6e6461727261795f5fc3c40464617461"
        "c41c00000000cdcccc3dcdcc4c3e9a99993ecdcccc3e0000003f9a99193f"
        "c4056474797065a33c6634c40573686170659107"
    ),
    "observation": (
        "86a5737461746584c40b5f5f6e6461727261795f5fc3c40464617461c418"
        "000000000000e03f000000000000d0bf000000000000f03fc40564747970"
        "65a33c6638c40573686170659103a5696d61676584c40b5f5f6e64617272"
        "61795f5fc3c40464617461c40c000102030405060708090a0bc405647479"
        "7065a37c7531c405736861706593020203a4666c616784c40b5f5f6e6461"
        "727261795f5fc3c40464617461c4020100c4056474797065a37c6231c405"
        "73686170659102aa7465726d696e61746564c2a672657761726483c40d5f"
        "5f6e7067656e657269635f5fc3c40464617461cb3fe0000000000000c405"
        "6474797065a33c6634a46d65746182a47469636b03ac696e666572656e63"
        "655f6d73cb4029000000000000"
    ),
}

FRAMES: dict[str, dict[str, Any]] = {
    "greeting": {"robot_type": "yam", "control_rate": 10, "claim_required": True},
    "claim": {"claim": None},
    "action": {"actions": np.arange(7, dtype=np.float32) / 10},
    "observation": {
        "state": np.array([0.5, -0.25, 1.0], dtype=np.float64),
        "image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
        "flag": np.array([True, False]),
        "terminated": False,
        "reward": np.float32(0.5),
        "meta": {"tick": 3, "inference_ms": np.float64(12.5)},
    },
}


def same(a: Any, b: Any) -> bool:
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray | np.generic):
        return type(a) is type(b) and a.dtype == b.dtype and np.array_equal(a, b)
    return bool(a == b)


@pytest.mark.parametrize("name", list(GOLDEN))
def test_a_frame_packs_to_the_bytes_the_wire_has_always_carried(name: str) -> None:
    assert packb(FRAMES[name]) == bytes.fromhex(GOLDEN[name])


@pytest.mark.parametrize("name", list(GOLDEN))
def test_a_frame_from_the_wire_unpacks_to_what_was_sent(name: str) -> None:
    assert same(unpackb(bytes.fromhex(GOLDEN[name])), FRAMES[name])


def test_a_dtype_the_wire_cannot_carry_is_refused() -> None:
    with pytest.raises(ValueError, match="dtype"):
        packb({"x": np.array([1 + 2j])})
