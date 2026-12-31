"""The action plane on a head-on meeting built by hand, and the response of the own ship to a command."""
import numpy as np

from tern import agent
from tern.core import plane
from tern.config import DT, K_RATE, NM

L, U = 150.0, 6.0                                              # own ship: 150 m, 6 m/s, heading north


def head_on():
    t = np.arange(181) * DT                                    # 30 min, one point every 10 s
    return [(np.zeros(181), 6000.0 - U * t)]                   # the other ship starts 6 km ahead and comes straight at us


def test_head_on_plane():
    cmds = [(0.0, 1.0), (30.0, 1.0), (-30.0, 1.0), (0.0, 0.5)]
    r = plane.sim_paths(L, 0.0, U, (0.0, U), (0.0, 1.0), cmds, head_on())
    d = r["dmin"][0]
    assert d[0] < 1.0 and abs(r["tmin"][0, 0] - 500.0) < 10.0   # keeping the plan: collision after 6000 / 12 s
    assert d[1] > 0.3 * NM and abs(d[1] - d[2]) < 1.0           # 30 deg to either side clears the 0.3 n mile band, symmetrically
    assert r["lab"][0, 1] == -r["lab"][0, 2] != 0               # the two sides are two passing orders
    assert d[3] < 1.0                                           # slowing down does not help in a head-on meeting


def test_response_to_a_turn_order():
    x, y, psi, sp = 0.0, 0.0, 0.0, U
    for _ in range(20):                                         # 20 decisions of 30 s
        x, y, psi2, sp = agent.advance(x, y, psi, sp, np.radians(30.0), U, L)
        assert abs(psi2 - psi) <= U / (K_RATE * L) * 30.0 + 1e-9    # never faster than the largest rate of turn
        psi = psi2
    assert abs(np.degrees(psi) - 30.0) < 0.5 and x > 0 and abs(sp - U) < 1e-6


def test_other_methods_in_a_head_on_meeting():
    """Two ships of 150 m meet head-on, 6 km apart. Both run the same method. keep: they collide; kvo, zvo, ism, sbmpc: they pass clear."""
    from tern.baselines import runner as bl
    closest = {}
    for method in ("keep", "kvo", "zvo", "ism", "sbmpc"):
        a = bl.ship("a", 0.0, 0.0, np.array([0.0, U]), L, ctrl=bl.policy(method))
        b = bl.ship("b", 0.0, 6000.0, np.array([0.0, -U]), L, ctrl=bl.policy(method))
        d = np.inf
        for i in range(240):                                    # 20 min in steps of 5 s
            t = i * 5.0
            for s, o in ((a, b), (b, a)):
                if i % s.every == 0:
                    out = s.ctrl.decide(bl.Ctx(s, [o], t, s.P, 6 * NM))
                    if out.get("cmd") is not None:
                        s.order(t, *out["cmd"])
            d = min(d, float(np.hypot(a.x - b.x, a.y - b.y)))
            for s in (a, b):
                bl.step_ship(s, t, 5.0, s.P)
        closest[method] = d
    assert closest["keep"] < 1.0
    assert all(closest[m] > 150.0 for m in ("kvo", "zvo", "ism", "sbmpc")), closest


def test_the_main_table_compares_the_planners_at_one_safety_distance():
    """0.52 n mile for every planner that reads a distance; zvo works out its own region (configs/baselines.json)."""
    from tern.baselines import runner as bl
    from tern.config import B
    assert all(bl.safe_spec(m) == dict(mode="fixed", nm=0.52) for m in ("kvo", "hbpvo", "hbpvo_pub", "sbmpc")) and B["ism"]["r_fixed_nm"] == 0.52
