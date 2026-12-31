"""The versions and measures of the comparisons: simpler models of the moment and of the return, the selection without rules, the
emergency check, a ship that does not respond as predicted, the hulls."""
import numpy as np
import pytest

from tern import agent
from tern.baselines import runner as baselines
from tern.core import plane
from tern import core as T
from tern import scene_metrics as sm
from tern.agent import Policy
from tern.config import NM, merged
from test_passed_and_overtaking import AHEAD, OV, U, scene, ship

M = dict(reach=dict(med={}, all=0.5), when_type={}, when_pool={}, when_base=0.2, when_bg=0.05, when_const=0.03 + 0.05, when_dcpa={0: 0.15}, back={}, back_base=0.1)


def decide(kind, look, rel=None, cmd=(0.0, 1.0), m=M, seed=0):
    return agent.decide(Policy(m, kind), np.random.default_rng(seed), cmd, look, OV, 0.0, lambda q: "cargo", rel)


def test_the_moment_by_simpler_models():
    s = dict(mn=0.01, tm=10.0, role="HEADON")
    assert Policy(M, "when_const").when(s) == pytest.approx(0.03) and Policy(M, "when_dcpa").when(s) == pytest.approx(0.10)
    p = Policy(M, "agent").when(s)
    assert p == pytest.approx(0.15) and Policy(M, "h_x2").when(s) == pytest.approx(2 * p) and Policy(dict(M, when_base=0.9), "h_x4").when(s) == 1.0


def test_the_return_once_the_ship_has_passed():
    p = Policy(M, "back_passed")
    assert p.back(dict(mp=0.1, passed=1)) == 1.0 and p.back(dict(mp=5.0, passed=0)) == 0.0


def test_the_accumulated_probability():
    """p = 0.15 at every step: 1 - 0.85^n reaches 0.5 at the fifth step, whatever the random numbers are."""
    for seed in (0, 1):
        rel, acted = plane.relations(), []
        for _ in range(5):
            _, _, _, _, ev = decide("when_cum", scene([AHEAD]), rel, seed=seed)
            acted.append(ev is not None)
        assert acted == [False] * 4 + [True] and rel.log_none == 0.0


def test_the_selection_without_the_rules():
    """The other ship is a little to starboard of a head-on course: port is the smaller turn, the rule asks for starboard."""
    look, m = scene([ship(1, 0.1, 5.0, 180, U)]), dict(M, when_base=2.0)
    new, _, _, _, ev = decide("agent", look, m=m)
    free, _, _, _, ev2 = decide("no_rules", look, m=m)
    assert new[0] > 0 and ev["ok"] and free[0] < 0 and not ev2["ok"] and ev2["how"] == "level" and abs(free[0]) < abs(new[0])


def test_the_limit_of_the_emergency_check():
    look, m = scene([ship(1, 0.15, 1.5, 180, U)]), dict(M, when_base=0.0, when_bg=0.0)        # DCPA 0.15 n mile, TCPA about 4 min, table H silent
    assert decide("guard01", look, m=m)[4] is None and decide("agent", look, m=m)[4]["guard"] == "late"


def test_the_simulated_ship_responds_as_predicted_unless_told_otherwise(monkeypatch):
    x0 = (0.0, 0.0, 0.0, U)
    want = agent.advance(*x0, np.radians(20.0), U, 150.0)
    assert agent.Plant()(*x0, 0.0, (20.0, 1.0), U, 150.0) == want
    monkeypatch.setattr(agent, "LATE", 1)                    # one decision step later: the plan is still being followed
    p = agent.Plant()
    first = p(*x0, 0.0, (20.0, 1.0), U, 150.0)
    assert first[2] == 0.0 and p(*first, 0.0, (20.0, 1.0), U, 150.0)[2] > 0
    monkeypatch.setattr(agent, "LATE", 0)
    monkeypatch.setattr(agent, "DRIFT", (0.6, 0.0))
    assert agent.Plant()(*x0, 0.0, (20.0, 1.0), U, 150.0)[0] == pytest.approx(want[0] + 0.6 * 30)


def test_the_planners_are_simulated_with_the_same_response(monkeypatch):
    P = plane.params(150.0)
    assert baselines.simulated(P) == P
    monkeypatch.setattr(agent, "PLANT", dict(delay_s=60, lag=1.5, rate=0.5, current_ms=0.0, current_deg=0))
    q = baselines.simulated(P)
    assert (q.delay, q.Tn, q.kR) == (60.0, P.Tn * 1.5, P.kR * 2)


def test_a_setting_that_does_not_exist_is_refused():
    assert merged(dict(a=1, b=dict(c=2, d=3)), dict(b=dict(c=5)), "x") == dict(a=1, b=dict(c=5, d=3))
    with pytest.raises(SystemExit):
        merged(dict(a=1), dict(A=2), "x")


def test_hulls():
    """Two tankers side by side on the same course: 20 m between the reference points is less than the half widths; 60 m is not."""
    s = sm.hull(256, 43, 214, 42, 29, 14)
    assert s == (214, 42, 29, 14) and sm.hull(200, None, None, None, None, None)[0] == 100 and sm.hull(None, None, 0, 0, 0, 0) is None
    t = np.arange(4)[:, None] * np.array([[0.0, 150.0]])
    h = np.zeros(4)
    beside = lambda dx, dy=0.0: sm.contact(t, h, t + np.array([dx, dy]), h, s, s)
    assert beside(20.0) and not beside(60.0) and beside(0.0, 250.0) and not beside(0.0, 260.0)
    across = np.c_[np.linspace(-600, 600, 4), np.full(4, 225.0)]                            # crosses ahead between two steps
    assert sm.contact(t, h, across, np.full(4, np.pi / 2), s, s) and not sm.contact(t, h, across + [0, 2000], np.full(4, np.pi / 2), s, s)
    assert not sm.contact(t, h, t, h, s, None)
    assert np.allclose(sm.courses(t), 0.0)
