import pytest

from rua import Action, Agent, Observation, Robot, ScriptedAgent, Tool, run


class Slider:
    def tools(self):
        return [Tool("move_by")]

    def reset(self):
        self.x = 0.0
        return Observation(text="x=0.0")

    def step(self, action):
        self.x += action.args["dx"]
        reached = self.x == 3.0
        return Observation(text=f"x={self.x}", done=reached, success=reached or None)


def moves(*dxs):
    return ScriptedAgent([Action("move_by", {"dx": dx}) for dx in dxs])


def test_protocols():
    assert isinstance(Slider(), Robot)
    assert isinstance(moves(), Agent)


def test_success_stops_at_done():
    t = run(moves(1.0, 2.0, 5.0), Slider())
    assert t.success
    assert len(t.steps) == 2
    assert t.last.text == "x=3.0"


def test_agent_stops_early():
    t = run(moves(1.0), Slider())
    assert not t.success
    assert len(t.steps) == 1


def test_no_steps():
    t = run(moves(), Slider())
    assert not t.success
    assert t.last is t.start


def test_max_steps():
    t = run(moves(*[0.5] * 10), Slider(), max_steps=3)
    assert len(t.steps) == 3


def test_no_cap_by_default():
    t = run(moves(*[0.0] * 200), Slider())
    assert len(t.steps) == 200


def test_unknown_tool():
    with pytest.raises(ValueError):
        run(ScriptedAgent([Action("jump")]), Slider())
