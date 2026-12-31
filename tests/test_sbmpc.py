"""SB-MPC (Johansen et al. 2016): the prediction, the hazard, the violation of the rules and the choice of the behaviour, on scenes built by hand."""
import numpy as np
import pytest

from tern.baselines import runner as bl
from tern import core as T
from tern.baselines.published import SBMPC
from tern.config import NM, B


@pytest.fixture(autouse=True)
def shared_distance(monkeypatch):
    """These tests set the shared safety distance themselves: the planner's own one (configs/baselines.json, the distance of the main table) is out of the way."""
    monkeypatch.setitem(B["sbmpc"], "d_safe", None)

L, U = 150.0, 6.0                                              # own ship: 150 m, 6 m/s, heading north on her plan


def controller(**new):
    return SBMPC({**B["sbmpc"], **new})


def ctx(c, ships, psi=0.0):
    """What the own ship sees: ships = [(name, east m, north m, course deg, speed m/s)], each 150 m long."""
    a = bl.ship("own", 0.0, 0.0, np.array([U * np.sin(psi), U * np.cos(psi)]), L, plan_v=np.array([0.0, U]), ctrl=c)
    o = [bl.ship(n, x, y, V * np.array([np.sin(np.radians(q)), np.cos(np.radians(q))]), L) for n, x, y, q, V in ships]
    return bl.Ctx(a, o, 0.0, a.P, 6 * NM)


def chosen(c, ships):
    c.log = []
    cmd = c.decide(ctx(c, ships))["cmd"]
    return cmd, c.log[-1] if c.log else None


def test_the_behaviours_are_those_of_the_paper():
    c = controller()
    assert len(c.chi) == 13 * len(B["sbmpc"]["propulsion"]) and (B["sbmpc"]["p"], B["sbmpc"]["q"], c.dec_s) == (1, 4, 5.0)
    assert sorted(set(np.degrees(c.chi).round(6))) == list(np.arange(-90.0, 91.0, 15.0))
    assert ((c.chi == 0) & (c.pr == 1)).sum() == 1                # the nominal behaviour


def test_the_prediction_is_the_response_of_the_study():
    """With a look-ahead that keeps the line-of-sight course on the plan, a behaviour is one constant order: the same track as step_ship."""
    c = controller(route_lookahead_s=1e12)
    k = ctx(c, [("t", 0.0, 9000.0, 180.0, U)])
    X, V, H, t = c.predict(k)
    i = int(np.flatnonzero((np.abs(c.chi - np.radians(30)) < 1e-9) & (c.pr == 0.5))[0])
    s, n = k.own, int(t[-1] / 5)
    s.order(0.0, np.radians(30), 0.5 * U)
    for q in range(n):
        bl.step_ship(s, q * 5.0, 5.0, s.P)
    assert X.shape == (len(c.chi), len(t), 2) and t[-1] == B["sbmpc"]["t_horizon_min"] * 60
    assert np.allclose(X[i, -1], [s.x, s.y], atol=1e-3) and np.allclose(V[i, -1], s.v, atol=1e-6) and H[i, -1] == pytest.approx(s.psi, abs=1e-6)      # the look-ahead is long, not infinite


def test_the_offset_is_added_to_the_course_back_to_the_route():
    c = controller()
    k = ctx(c, [])
    k.own.x = 500.0                                                # 500 m to starboard of the route, nobody around: back to the route at nominal speed
    course, speed = c.decide(k)["cmd"]
    assert course == pytest.approx(-np.arctan2(500.0, 90 * U)) and speed == U and c.last == (0.0, 1.0)


def test_when_a_rule_is_violated():
    c, v0, far = controller(), np.array([[[0.0, U]]]), 2400.0
    v = lambda x, y, course, speed, close=far: bool(c.violation(np.array([[[x, y]]]), np.array([[np.hypot(x, y)]]), v0, np.zeros((1, 1)),
                                                                speed * np.array([np.sin(np.radians(course)), np.cos(np.radians(course))]), close)[0, 0])
    assert v(100, 1500, 180, U) and not v(-100, 1500, 180, U)      # head-on: the other ship to starboard is a violation (Rule 14), to port it is not
    assert v(1000, 1000, 270, U) and not v(-1000, 1000, 90, U)     # crossing from starboard (Rule 15); from port
    assert not v(300, -500, 10, 2 * U)                             # a faster ship on nearly the same course overtakes: she keeps clear
    assert not v(100, 1500, 180, U, close=1000.0)                  # not CLOSE
    assert not v(100, 1500, 180, 0.0) and not v(1500, 100, 180, 0.0)      # a ship that does not move is neither head-on nor crossing


def test_a_clear_scene_keeps_the_nominal_behaviour():
    cmd, log = chosen(controller(), [("t", 5000.0, 0.0, 0.0, U)])  # abeam, same course and speed, 2.7 n mile away
    assert cmd == (0.0, U) and log[1:4] == (0.0, 1.0, 0.0)


def test_head_on_turns_to_starboard_at_nominal_speed():
    (course, speed), log = chosen(controller(), [("t", 0.0, 5000.0, 180.0, U)])
    assert course > 0 and speed == U and log[1] > 0
    side = [("t", 150.0, 5000.0, 180.0, U)]                        # the other ship 150 m to starboard of the own track: port needs the smaller change
    (free, _), a = chosen(controller(kappa=0.0), side)
    (ruled, _), b = chosen(controller(), side)
    assert free < 0 < ruled and abs(a[1]) < abs(b[1])              # without the cost of a violation: to port; with it: to starboard, though farther (Rule 14)


def test_the_hazard_of_the_formula():
    """One other ship far ahead on the same course and slower, one behaviour: C R at the sample with the largest value, written out."""
    c = controller(offsets_deg=[0], propulsion=[1.0], kappa=0.0, route_lookahead_s=1e12)
    _, log = chosen(c, [("t", 0.0, 1000.0, 0.0, 0.5 * U)])
    ds = T.d_safe_m(B["d_safe"], L, L)
    t = np.arange(10.0, B["sbmpc"]["t_horizon_min"] * 60 + 1, 10.0)
    d = np.maximum(np.abs(1000.0 - 0.5 * U * t), 1.0)
    want = np.where(d <= ds, B["sbmpc"]["k_coll"] * (0.5 * U) ** 2 / t * (ds / d) ** 4, 0.0).max()
    assert log[3] == pytest.approx(want, rel=1e-6)


def test_the_last_choice_is_kept_unless_the_hazard_asks_for_another():
    c = controller()
    f = c.effort()
    nominal, right, left = ((np.abs(c.chi - np.radians(a)) < 1e-9) & (c.pr == 1.0) for a in (0, 30, -30))
    assert f[nominal][0] == 0.0 and f[right][0] < f[left][0]       # leaving the plan to starboard costs less than to port
    c.last = (np.radians(30), 1.0)
    g = c.effort()
    assert g[right][0] < f[right][0] and g[nominal][0] > 0.0       # after a turn of 30 deg: staying is cheaper than before, going back costs something
    assert f[(c.chi == 0) & (c.pr == 0.5)][0] == pytest.approx(B["sbmpc"]["k_p"] * 0.5 + B["sbmpc"]["k_dp"] * 0.5)


def test_it_is_a_method_of_the_study():
    c = bl.policy("sbmpc")
    assert isinstance(c, SBMPC) and c.name == "sbmpc" and bl.settings("sbmpc")["own"] == B["sbmpc"] and bl.safe_spec("sbmpc") == B["d_safe"]
