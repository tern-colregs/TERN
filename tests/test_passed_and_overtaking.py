"""(1) A ship whose predicted TCPA is 0 does not count in m_t(c). (2) An overtaking relation is kept until the ships are past and clear."""
import numpy as np
import pytest

from tern import agent
from tern.core import plane
from tern import core as T
from tern.agent import Policy
from tern.config import BAND, KN, NM, OT_END, OT_START
from tern.core import Relations, colregs_role

U = 6.0                                                     # own speed (m/s), course north
OV = np.array([0.0, U])


def ship(m, x_nm, y_nm, course, speed):
    c = np.radians(course)
    return m, "track", np.array([x_nm, y_nm]) * NM, speed * np.array([np.sin(c), np.cos(c)]), ""


def scene(ships, cmd=(0.0, 1.0), L=150.0):
    sc = T.Scene(U, 0.0, [T.Target(str(m), p, v) for m, _, p, v, _ in ships])
    ini = T.Init(0.0, 0.0, 0.0, 0.0, U, np.radians(cmd[0]), cmd[1] * U)
    return lambda cmds: (ships, T.simulate(sc, plane.params(L), ini, [np.radians(c[0]) for c in cmds], [c[1] * U for c in cmds]))


def decide(look, p_act=1.0, p_back=0.0, cmd=(0.0, 1.0), rel=None):
    M = dict(reach=dict(med={}, all=0.5), when_type={}, when_pool={}, when_base=p_act, when_bg=0.0, back={}, back_base=p_back)
    return agent.decide(Policy(M, "agent"), np.random.default_rng(0), cmd, look, OV, 0.0, lambda m: "cargo", rel)


PASSED = ship(1, 0.0, -0.2, 180, U)                         # 0.2 n mile astern, sailing away
AHEAD = ship(2, 0.0, 3.0, 180, U)                           # head-on, 3 n mile ahead


# ---------------------------------------------------------------- (1) ships that move away
def test_a_ship_that_moves_away_does_not_block_the_selection(monkeypatch):
    monkeypatch.setattr(plane, "SKIP_PASSED", True)
    look = scene([PASSED, AHEAD])
    new, s, _, _, ev = decide(look)
    assert s["mmsi"] == 2 and ev["how"] == "level, compliant" and new[0] > 0           # the head-on ship is avoided to starboard, at the distance D
    alone, _, _, _, _ = decide(scene([AHEAD]))
    assert new == alone                                     # as if the other ship were not there
    monkeypatch.setattr(plane, "SKIP_PASSED", False)        # without skip_passed: no command reaches the band edge (levels 1 to 8 are empty),
    new, _, _, _, ev = decide(look)                         # level 9 drops the directional condition: 60 deg to port in a head-on encounter
    assert ev["how"] == "largest" and new == (-60.0, 1.0) and not ev["ok"]


def test_a_ship_that_moves_away_does_not_start_an_avoidance(monkeypatch):
    monkeypatch.setattr(plane, "SKIP_PASSED", True)
    _, s, _, _, ev = decide(scene([PASSED, ship(2, 3.0, 3.0, 0, U + 1)]))
    assert s["m0"] >= BAND and not s["in_band"] and ev is None


def test_the_test_is_made_for_every_command(monkeypatch):
    """A ship abeam on the same course that slowly draws away counts for the turns towards it."""
    monkeypatch.setattr(plane, "SKIP_PASSED", True)
    _, sim = scene([ship(1, 0.25, 0.0, 1, U)])([(0.0, 1.0), (30.0, 1.0), (-30.0, 1.0)])
    f = plane.field(sim)[0]
    assert np.isinf(f[0]) and f[1] < 0.25 * NM and np.isinf(f[2])


def test_table_b_still_sees_the_ship_that_has_passed(monkeypatch):
    monkeypatch.setattr(plane, "SKIP_PASSED", True)
    tg, sim = scene([PASSED])([(20.0, 1.0), (0.0, 1.0)])
    s = agent.origin_state(tg, sim, OV)
    assert s["passed"] == 1 and s["mp"] == pytest.approx(0.2, abs=1e-6)


# ---------------------------------------------------------------- (2) overtaking
def rel():
    return Relations(3.0, 1.0)


SLOW = dict(course=0, speed=3.0)                            # a slower ship on the own course


def test_the_values_of_the_paper():
    assert (OT_START, OT_END) == (3.0, 1.0)


def test_a_change_of_bearing_does_not_end_overtaking():
    """Rule 13 (d): the overtaken ship draws abeam to starboard and turns across: by the geometry alone, a crossing."""
    r = rel()
    assert r.update(OV, [ship(1, 0.3, 2.0, **SLOW)], [20.0]) == ["OVERTAKING"]
    now = ship(1, 0.8, 0.3, 300, 3.0)
    geo = colregs_role(T.Ship("o", np.zeros(2), 0.0, U), T.Ship("j", now[2], np.radians(300), 3.0))
    assert geo == "CROSS_GIVEWAY" and r.update(OV, [now], [60.0]) == ["OVERTAKING"]
    assert rel().update(OV, [now], [60.0]) == ["CROSS_GIVEWAY"]                            # without the history


@pytest.mark.parametrize("why, target, tcpa", [("beyond 3 n mile", ship(1, 0.3, 3.2, **SLOW), 20.0), ("not approaching", ship(1, 0.3, 2.0, **SLOW), 0.0),
                                               ("not faster", ship(1, 0.3, 2.0, 0, U + 1), 20.0)])
def test_what_does_not_start_a_relation(why, target, tcpa):
    r = rel()
    r.update(OV, [target], [tcpa])
    assert not r.kept, why


def test_past_and_clear():
    r = rel()
    r.update(OV, [ship(1, 0.3, 2.0, **SLOW)], [20.0])
    r.update(OV, [ship(1, 0.3, -0.9, **SLOW)], [0.0])        # moving away, but nearer than 1 n mile
    assert r.kept == {1: "OVERTAKING"}
    r.update(OV, [ship(1, 0.3, -1.2, **SLOW)], [5.0])        # 1 n mile away, but approaching
    assert r.kept == {1: "OVERTAKING"}
    r.update(OV, [ship(1, 0.3, -1.2, **SLOW)], [0.0])
    assert not r.kept


def test_the_two_ships_agree():
    """Seen from the slower ship, the same pair is OVERTAKEN, and stays so when the bearing changes."""
    r, slow = rel(), np.array([0.0, 3.0])
    assert r.update(slow, [ship(9, -0.3, -2.0, 0, U)], [20.0]) == ["OVERTAKEN"]
    assert r.update(slow, [ship(9, -0.8, 0.1, 60, U)], [20.0]) == ["OVERTAKEN"]


def test_ships_are_kept_apart_and_the_order_does_not_matter():
    r = rel()
    a, b = ship(1, 0.3, 2.0, **SLOW), ship(2, 2.0, 2.0, 270, U)
    assert r.update(OV, [a, b], [20.0, 20.0]) == ["OVERTAKING", "CROSS_GIVEWAY"]
    assert r.update(OV, [b, a], [20.0, 20.0]) == ["CROSS_GIVEWAY", "OVERTAKING"]


def test_start_0_keeps_nothing():
    r = Relations(0, 1)
    r.update(OV, [ship(1, 0.3, 2.0, **SLOW)], [20.0])
    assert not r.kept


def test_the_decision_uses_the_kept_type():
    """The type decides which commands are allowed: with the relation kept, the port turn past the crossing ship is open."""
    r, now = rel(), ship(1, 0.9, 1.0, 300, 3.0)
    first = decide(scene([now]), rel=rel())[1]["role"]
    r.kept[1] = "OVERTAKING"
    _, s, _, _, ev = decide(scene([now]), rel=r)
    assert first == "CROSS_GIVEWAY" and s["role"] == "OVERTAKING" and ev["role"] == "OVERTAKING" and ev["ok"]
