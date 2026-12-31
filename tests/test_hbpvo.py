"""HB-PVO (Yuan et al. 2026) as written in tern.baselines.published: its parts, and the scenarios of its own paper."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from tern.baselines import runner as baselines
from tern.baselines.published import HBPVO, omega, p_collision, r_aug, tcr_of
from tern.config import B, USET

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import hbpvo_original as SC                                 # noqa: E402

C = dict(B["hbpvo"], speeds=USET.tolist())


@pytest.fixture(autouse=True)
def shared_distance(monkeypatch):
    """These tests set the shared safety distance themselves: the planner's own one (configs/baselines.json, the distance of the main table) is out of the way."""
    monkeypatch.setitem(B["hbpvo"], "d_safe", None)


def test_collision_probability_against_draws():
    """The closed form of p_collision against 200 000 drawn relative velocities, for a ship 3 km ahead with a contact radius of 400 m."""
    rng = np.random.default_rng(0)
    p, v_t, R, sigma = np.array([0.0, 3000.0]), np.array([0.0, -5.0]), 400.0, 1.0
    half = np.arcsin(R / 3000.0)
    for course in (0.0, 8.0, 12.0, 16.0, 25.0):               # own course in deg at 5 m/s: from the middle of the cone to well outside
        v = 5.0 * np.array([np.sin(np.radians(course)), np.cos(np.radians(course))])
        w = (v - v_t)[None, :] + rng.normal(0.0, sigma, (200_000, 2))
        inside = np.abs(np.arctan2(w[:, 0], w[:, 1])) < half   # the drawn relative velocity points into the cone around north
        assert abs(inside.mean() - p_collision(p, v_t, v, R, sigma)[0]) < 0.01, course


def test_collision_probability_limits():
    p, v_t = np.array([0.0, 3000.0]), np.array([0.0, -5.0])
    mid = p_collision(p, v_t, np.array([0.0, 5.0]), 400.0, 1.0)[0]                  # straight at the other ship: both edges 10 sin(half-angle) away
    assert abs(mid - (2 * ndtr(10.0 * 400.0 / 3000.0) - 1)) < 1e-9 and mid > 0.8
    assert p_collision(p, v_t, np.array([5.0, 0.0]), 400.0, 1.0)[0] < 1e-3          # across, far outside the cone
    assert p_collision(p, np.array([0.0, 9.0]), np.array([0.0, 5.0]), 400.0, 1.0)[0] == 0.0     # the other ship is faster and ahead: opening
    assert p_collision(np.array([0.0, 300.0]), v_t, np.array([5.0, 0.0]), 400.0, 1.0)[0] == 1.0  # already inside the radius
    late = p_collision(p, v_t, np.array([[0.0, 5.0]]), 400.0, 1.0, t_h=120.0)[0]                  # closest approach after 300 s
    assert late == 0.0


def test_response_factor_and_radius():
    cv = B["hbpvo"]["curve"]
    assert abs(omega(cv, "head-on", cv["head-on"][1]) - 0.5) < 1e-12                # at beta, half of the crews have acted
    assert omega(cv, "crossing", 0.0) < omega(cv, "crossing", 0.3) < omega(cv, "crossing", 0.9) < 1.0
    assert abs(r_aug(400.0, C) - (400.0 + 1.959964 * 8.0)) < 1e-3                   # 95 %, two-sided, sigma_p 8 m


def test_risk_is_a_share_of_courses():
    """Head-on at 3 km: the courses near the planned one are dangerous, symmetrically; a ship that moves away gives no risk."""
    p, R = np.array([0.0, 3000.0]), r_aug(400.0, C)
    x = tcr_of(p, np.array([0.0, -10.0]), R, "head-on", 0.0, 10.0, C)
    assert 0.2 < x < 0.4                                       # 181 courses, about +-25 deg of them in the obstacle
    assert tcr_of(p, np.array([0.0, 20.0]), R, "overtaking", 0.0, 10.0, C) == 0.0
    near = tcr_of(np.array([0.0, 1200.0]), np.array([0.0, -10.0]), R, "head-on", 0.0, 10.0, C)
    assert near > x                                            # the same ship closer: more courses are dangerous


def test_no_ship_means_the_plan():
    own = SC.craft("own", 0.0, 0.0, 0.0, 10.0, ctrl=HBPVO(C))
    own.order(0.0, np.radians(20.0), 8.0)
    cmd = own.ctrl.decide(baselines.Ctx(own, [], 5.0, own.P, 1e9))["cmd"]
    assert abs(cmd[0] - own.plan_psi) < 1e-9 and abs(cmd[1] - own.plan_U) < 1e-9


def test_paper_scenarios():
    """S1 (head-on) and S2 (crossing from starboard) of the paper: the ship turns to starboard, stays outside the radius, and keeps
    more distance than the control with the constant factor 0.5, as the paper reports; the distances are within 45 % of the paper's."""
    for name in ("S1 head-on", "S2 crossing"):
        paper = SC.SCEN[name][3]
        hb, pvo = SC.run(name, B["hbpvo"]), SC.run(name, B["hbpvo"], fixed=0.5)
        assert hb["dmin"][0] > SC.RADIUS and pvo["dmin"][0] > SC.RADIUS, name
        assert hb["dmin"][0] >= pvo["dmin"][0], name
        assert abs(hb["dmin"][0] / paper["hb"][0] - 1) < 0.45 and abs(pvo["dmin"][0] / paper["pvo"][0] - 1) < 0.45, name
        assert hb["states"]["fail-safe"] == 0, name


def test_rule_side_in_a_head_on_encounter():
    """Head-on: no order to port of the planned course, and no turn back before the ships open."""
    old, B["d_safe"] = B["d_safe"], dict(mode="fixed", nm=SC.RADIUS / SC.NM)
    try:
        own = SC.craft("own", 0, -1500, 0, 10, ctrl=HBPVO(C))
        ts = SC.craft("TS", 0, 1500, 0, -10)
        offs, opening = [], []
        for i in range(60):
            t = i * 5.0
            o = own.ctrl.decide(baselines.Ctx(own, [ts], t, own.P, 1e9))
            own.order(t, *o["cmd"])
            offs.append(float(np.degrees(baselines.wrap(o["cmd"][0] - own.plan_psi))))
            opening.append(float(np.array([ts.x - own.x, ts.y - own.y]) @ (ts.v - own.v)) >= 0)
            for s in (own, ts):
                baselines.step_ship(s, t, 5.0, s.P)
        offs, k = np.array(offs), int(np.argmax(opening))      # k = first step at which the ships open
        assert offs.min() > -0.5 and offs.max() > 10.0
        assert (np.diff(offs[:k]) > -0.5).all()                # the offset never shrinks while the ships close
        assert abs(offs[-1]) < 0.5                             # back on the planned course at the end
    finally:
        B["d_safe"] = old


def test_fit_of_the_curve():
    rng = np.random.default_rng(1)
    x = rng.logistic(0.25, 1.0 / 12.0, 4000)
    a, b = baselines.hb_fit(x)
    assert abs(a - 12.0) < 1.0 and abs(b - 0.25) < 0.01
    a, b = baselines.hb_fit(np.full(50, 0.3))                 # all values equal: the scale stops at its floor
    assert a == 200.0 and abs(b - 0.3) < 0.01


def test_settings_on_record():
    s = baselines.settings("hbpvo_pub")
    assert s["own"]["sigma_v"] == B["hbpvo"]["sigma_v"] and "d_safe" in s["shared"]
    assert baselines.settings("kvo")["own"] == B["kvo"] and baselines.settings("keep")["own"] is None
