"""The draw of a crew episode from the risk set, the plane check, and the list of steps of every stage."""
import importlib

import numpy as np

from tern import agent
from tern.core import plane
from tern.agent import Policy
from tern.cli import STAGES
from tern.config import BAND, DELTA, GUARD_T, NM


def test_smallest_turn_that_leaves_the_band():
    row = np.where((DELTA >= 10) | (DELTA <= -20), 0.5 * NM, 0.05 * NM)          # the band ends 10 deg to starboard and 20 deg to port
    assert agent.leave(row, 0.05 * NM, True) == 10 and agent.leave(row, 0.05 * NM, False) == 10      # the smaller turn, whatever side was asked
    tie = np.where(np.abs(DELTA) >= 15, 0.5 * NM, 0.05 * NM)
    assert agent.leave(tie, 0.05 * NM, True) == 15 and agent.leave(tie, 0.05 * NM, False) == -15     # a tie: the side asked for
    inside = np.full(len(DELTA), 0.05 * NM)
    assert agent.leave(inside, 0.05 * NM, True) is None                          # nothing better on the row: no step
    inside[0] = 0.2 * NM
    assert agent.leave(inside, 0.05 * NM, True) == DELTA[0]                      # the band cannot be left: the largest DCPA of the row


def scene_head_on(gap, offset=0.0):
    """Head-on, 150 m and 6 m/s each; the other ship `offset` m to starboard of the own track and `gap` m ahead."""
    L, U, t = 150.0, 6.0, np.arange(181) * 10.0
    paths = [(np.full(181, offset), gap - U * t)]
    tg = [(1, "rec", np.array([offset, gap]), np.array([0.0, -U]), L)]
    look = lambda cmds: (tg, plane.sim_paths(L, 0.0, U, (0.0, U), (0.0, 1.0), cmds, paths))
    _, sim = look([(0.0, 1.0), (0.0, 1.0)])
    return tg, look, sim, agent.origin_state(tg, sim, np.array([0.0, U])), np.array([0.0, U])


def test_plane_check_at_the_last_moment():
    """The plane check (version 'net'). Nothing is issued. With 6 km to go (TCPA 8.3 min) the check waits; with
    4 km to go (TCPA 5.6 min) it orders the smallest turn that leaves the band, and that command really leaves it."""
    for gap, fires in ((6000.0, False), (4000.0, True)):
        tg, look, sim, s, ov = scene_head_on(gap)
        assert s["mn"] < 0.01 and (s["tm"] < GUARD_T) == fires
        new, ev = agent.check((0.0, 1.0), None, (0.0, 1.0), s, look, sim, ov, lambda m: "cargo", tg)
        if not fires:
            assert ev is None and new == (0.0, 1.0)
        else:
            assert ev["guard"] == "late" and ev["type"] == "step" and abs(new[0]) == ev["size"] > 0
            assert look([new])[1]["dmin"][:, 0].min() >= BAND * NM


def test_the_agent_takes_its_command_from_the_plane():
    """Head-on at the last moment, the other ship 150 m to starboard of the own track: port leaves the band with the smaller turn.
    The agent turns to starboard (Rule 14: port to port) and opens the distance to the level of the crews; 'open': 'band' gives the
    smaller starboard turn."""
    tg, look, sim, s, ov = scene_head_on(4000.0, 150.0)
    M = dict(reach=dict(med={"HEADON": 0.45}, all=0.5), when_type={}, when_pool={}, when_base=0.0, when_bg=0.0, back={}, back_base=0.0)
    run = lambda kind: agent.decide(Policy(M, kind), np.random.default_rng(0), (0.0, 1.0), look, ov, 0.0, lambda m: "cargo")
    new, _, _, _, ev = run("agent")
    assert ev["guard"] == "late" and ev["stbd"] and ev["ok"] and ev["how"] == "level, compliant" and ev["role"] == "HEADON"
    assert look([new])[1]["dmin"][:, 0].min() >= 0.45 * NM - 5.0          # a few metres: a heading counts as settled within 0.3 deg (plane.sim_paths), and the
                                                                          # commands of one reading settle together: with the speed column they settle later
    like, _, _, _, ev2 = run("agent_like")
    assert 0 < like[0] < new[0] and ev2["D"] == BAND                      # just outside the band: a smaller turn, to the same side
    out = agent.new_out()                                                 # the outcome of a run keeps how every command was taken
    agent.book(out, 0, new, dict(s, dev=False), ev)
    assert out["taken"] == [["HEADON", "level, compliant", 1, 1]]


def test_turn_needed_to_leave_the_band():
    row = np.where(np.abs(DELTA) >= 12, 0.4, 0.1) * NM                            # plane.need: both sides leave the band from 12 deg
    assert plane.need(row, None, BAND) == 12.0 and plane.need(row, DELTA >= 30, BAND) == 30.0 and plane.need(row, DELTA > 99, BAND) == 12.0
    assert plane.need(np.full(len(DELTA), 0.1 * NM), None, BAND) == float("inf") and plane.need(np.full(len(DELTA), 0.5 * NM), None, BAND) == 0.0


def test_when_table_per_type_of_encounter():
    """The table of the type of encounter is read; a cell the type never visited falls back on the table of all types."""
    M = dict(when_type={(0, 1, "CROSS_GIVEWAY"): 0.06}, when_pool={(0, 1): 0.03}, when_base=0.01, when_bg=0.005)
    s = dict(mn=0.02, tm=4.0, role="CROSS_GIVEWAY")
    assert abs(Policy(M, "agent").when(s) - 0.055) < 1e-9 and abs(Policy(M, "agent").when(dict(s, role="HEADON")) - 0.025) < 1e-9


def test_a_version_is_four_choices():
    """The five versions of the configuration. Each ablation of the paper changes one choice of the agent."""
    from tern.config import CHOICES, VERSIONS
    choice = lambda p: (p.when_by, p.take, p.open, p.back_by)
    agent_, like, act_now, return_now = (Policy({}, k) for k in ("agent", "agent_like", "act_now", "return_now"))
    assert choice(agent_) == ("table", "plane", "crews", "table") == tuple(v[0] for v in CHOICES.values())[:4] and agent_.net is None
    assert agent_.rules and agent_.guard == agent.GUARD_D and agent_.scale == 1.0
    assert choice(like) == ("table", "plane", "band", "table") and choice(act_now) == ("now", "plane", "crews", "table") and choice(return_now) == ("table", "plane", "crews", "now")
    assert act_now.when({}) == 1.0 and return_now.back({}) == 1.0                # probability 1 in place of table H, and of table B
    net_ = Policy(dict(net=dict(when=None)), "net")
    assert choice(net_)[:2] == ("net", "net") and net_.net is not None
    assert all(set(v) <= set(CHOICES) | {"label", "short"} and all(v[c] in CHOICES[c] for c in CHOICES) for v in VERSIONS.values())


def test_probability_of_the_network():
    """net.p_when: the probability as trained, with the background of the network taken off; no ship in the scene: no draw."""
    from tern import network as net
    rng = np.random.default_rng(0)
    sig = lambda x: 1 / (1 + np.exp(-x))
    W = {k: rng.normal(0, 0.3, shape) for k, shape in (("e1.weight", (net.WIDTH, net.N_SHIP + net.N_OWN)), ("e1.bias", net.WIDTH), ("e2.weight", (net.WIDTH, net.WIDTH)),
                                                         ("e2.bias", net.WIDTH), ("a.weight", (1, net.WIDTH)), ("a.bias", 1), ("o1.weight", (net.WIDTH, net.WIDTH + net.N_OWN)),
                                                         ("o1.bias", net.WIDTH), ("o2.weight", (1, net.WIDTH)), ("o2.bias", 1))}
    sc = (rng.normal(0, 1, net.N_OWN).astype(np.float32), rng.normal(0, 1, (3, net.N_SHIP)).astype(np.float32))
    N = dict(when=W, shift=-4.0 - float(net.forward(W, *sc)[0][0]), bg=0.004)      # the logit of this scene is -4: probability 1.8 %
    assert abs(net.p_when(N, sc) + N["bg"] - sig(-4.0)) < 1e-9
    assert net.p_when(N, (sc[0], sc[1][:0])) == 0.0


def test_command_taken_from_the_plane():
    """plane.pick: the nearest command that opens the distance to the level and is compliant; compliance is given up only when no
    compliant command leaves the band; a command in force outside the band needs no change; the smallest change is 5 deg."""
    row = np.where(DELTA <= -8, 0.6, np.where(DELTA >= 36, 0.6, 0.05)) * NM       # port is free from 8 deg, starboard from 36 deg
    lab = np.where(DELTA >= 2, 1, -1)                                             # the other ship draws left for starboard turns of 2 deg or more
    ok = plane.comply_row("CROSS_GIVEWAY", lab)
    assert plane.pick(row, ok, 0.5, BAND, 0.05 * NM, 5.0) == (36.0, "level, compliant")      # give-way: starboard, though port is 28 deg cheaper
    assert plane.pick(row, plane.comply_row("OVERTAKING", lab), 0.5, BAND, 0.05 * NM, 5.0) == (-8.0, "level, compliant")     # no rule names a side: the nearer one
    closed = np.where(DELTA <= -8, 0.6, 0.05) * NM                                # no way out to starboard
    assert plane.pick(closed, ok, 0.5, BAND, 0.05 * NM, 5.0) == (-8.0, "level")   # nothing compliant leaves the band: safety comes first
    assert plane.pick(row, ok, 0.5, BAND, 0.35 * NM, 5.0) == (None, "outside the band")
    step = np.where(DELTA >= 40, 0.6, np.where(DELTA >= 20, 0.35, 0.05)) * NM     # starboard: outside the band from 20 deg, at the level from 40 deg
    assert plane.pick(step, ok, 0.5, BAND, 0.05 * NM, 5.0)[0] == 40.0 and plane.pick(step, ok, BAND, BAND, 0.05 * NM, 5.0)[0] == 20.0
    near = np.where(np.abs(DELTA) >= 2, 0.6, 0.05) * NM
    assert plane.pick(near, plane.comply_row("OVERTAKEN", lab), 0.5, BAND, 0.05 * NM, 5.0)[0] == 5.0      # never less than 5 deg; a tie goes to starboard
    assert list(plane.comply_row("CROSS_STANDON", lab)[[0, 59, 60, 120]]) == [False, True, True, True]        # stand-on: no turn to port
    assert plane.comply_row("HEADON", lab).sum() == (DELTA >= 2).sum()


def test_the_network_reads_the_scene():
    from tern import network as net
    tg = [(1, "track", np.array([2000.0, 4000.0]), np.array([-5.0, 0.0]), ""), (2, "track", np.array([-300.0, 900.0]), np.array([0.0, 6.0]), "")]
    own, ships = net.scene(tg, np.array([0.0, 6.0]), 0.0, (0.0, 1.0), lambda m: "cargo" if m == 1 else "fishing")
    assert own.shape == (4,) and ships.shape == (2, 8)
    assert ships[0, 4] < ships[1, 4] and ships[0, 7] == 0 and ships[1, 7] == 1         # nearest first; ship 1 is a large vessel
    assert abs(ships[0, 0] * net.R0 - 900.0) < 1 and abs(ships[0, 1] * net.R0 + 300.0) < 1     # 900 m ahead, 300 m to port
    rng = np.random.default_rng(0)
    W = {"e1.weight": rng.normal(size=(8, 12)), "e1.bias": np.zeros(8), "e2.weight": rng.normal(size=(8, 8)), "e2.bias": np.zeros(8), "a.weight": rng.normal(size=(1, 8)),
         "a.bias": np.zeros(1), "o1.weight": rng.normal(size=(8, 12)), "o1.bias": np.zeros(8), "o2.weight": rng.normal(size=(2, 8)), "o2.bias": np.zeros(2)}
    z, a = net.forward(W, own, ships)
    z2, a2 = net.forward(W, own, ships[::-1])
    assert z.shape == (2,) and abs(a.sum() - 1) < 1e-9 and np.allclose(z, z2) and np.allclose(a, a2[::-1])       # the order of the ships does not matter


def test_stage_steps():
    for name, module in STAGES.items():
        steps = importlib.import_module(module).STEPS
        names = [s[0] for s in steps]
        assert steps and len(names) == len(set(names)), name
        assert all(len(s) == 4 and callable(s[1]) and isinstance(s[2], list) for s in steps), name


def test_passing_class_is_the_sign_of_the_winding_angle():
    """A ship that crosses from starboard: passing ahead of it and passing astern of it give opposite signs."""
    import json

    class Day:                                               # the other ship sails west along y = 2000 m, 10 m/s
        def own(self, m, k):
            return np.array([3000.0 - 100.0 * k, 2000.0]), np.array([-10.0, 0.0])

    K = list(range(0, 61, 3))
    e = dict(conflict="111")
    ahead = agent.around(Day(), e, K, [0.0] * len(K), [150.0 * k for k in K])          # fast: north at 15 m/s, crosses ahead
    astern = agent.around(Day(), e, K, [0.0] * len(K), [40.0 * k for k in K])          # slow: north at 4 m/s, passes astern
    wa, ws = json.loads(ahead["wind"])["111"][0], json.loads(astern["wind"])["111"][0]
    assert wa * ws < 0 and abs(wa) > 90 and abs(ws) > 90
    assert abs(ahead["path"] - 150.0 * 60 / 1852) < 1e-6
    assert json.loads(agent.around(Day(), dict(conflict=""), K, [0.0] * len(K), [0.0] * len(K))["wind"]) == {}


def test_speed_is_read_after_the_course_row():
    """plane.take with the speed column as a second set: a compliant course change that leaves the band comes before any change of
    speed, also before a slow-down that would open to the level; the slow-down comes before a course change that is not compliant."""
    lab = np.where(DELTA >= 2, 1, -1)
    ok = plane.comply_row("CROSS_GIVEWAY", lab)
    step = np.where(DELTA >= 40, 0.6, np.where(DELTA >= 20, 0.35, 0.05)) * NM     # starboard: outside the band from 20 deg, at the level from 40 deg
    us = np.array([0.95, 0.9, 0.8, 0.7])                                          # the speed column: reductions from full speed
    col = np.array([0.1, 0.2, 0.6, 0.7]) * NM                                     # slowing to 0.8 opens to the level
    sets = lambda row, level=0.5: ([(row, ok, plane.row_cost(5.0)), (col, np.ones(4, bool), 1.0 - us)], level, BAND, 0.05 * NM)
    assert plane.take(*sets(step)) == (0, 100, "level, compliant")                # the course row opens to the level at 40 deg: no speed
    low = np.where(DELTA >= 20, 0.35, 0.05) * NM                                  # the course row only leaves the band
    assert plane.take(*sets(low)) == (0, 80, "band, compliant")                   # still the course change (20 deg), though the slow-down to 0.8 would open to the level
    shut = np.where(DELTA <= -8, 0.6, 0.05) * NM                                  # no compliant course change leaves the band
    assert plane.take(*sets(shut)) == (1, 2, "level, compliant")                  # the slow-down comes before the turn to port that is not compliant
    assert plane.take([(shut, ok, plane.row_cost(5.0))], 0.5, BAND, 0.05 * NM) == (0, 52, "level")      # without a speed column: the turn to port
    assert list(plane.comply_cmd("CROSS_STANDON", [0, 0], [0.0, -10.0])) == [True, False]     # a change of speed is no turn to port


def test_groups_of_the_test_set_lie_inside_the_window_of_the_run():
    """Six encounters with the window of the run k = 100 ... 160. 1: an opening turn in the band inside the window (A). 2: the same
    turn after the end of the window, the plan in the band before it (Nin: the run does not see that turn). 3: no change, never in
    the band (Nout). 4: a change before the window (left out). 5: the first change inside the window is no opening turn (no group).
    6: a turn that does not open the distance, dated at the start of the window, with no step of its own (the table of changes shows
    it: no 'no change' encounter, and no group)."""
    import pandas as pd
    W = pd.DataFrame(dict(date="d", enc=[1, 2, 3, 4, 5, 6], k_start=100, k_end=160))
    turn = lambda enc, k_d, turn=20.0, m_old=0.1, gain=0.3, i=1: dict(date="d", enc=enc, i=i, k_d=k_d, turn=turn, m_old=m_old, gain_j=gain)
    C = pd.DataFrame([turn(1, 130), turn(2, 190), turn(4, 90), turn(4, 130, i=2), turn(5, 130, turn=3.0), turn(6, 100, gain=-0.08)])
    step = lambda enc, k, m, acted=0: dict(date="d", enc=enc, k=k, seg=0, acted=acted, m=m * NM, tau=300.0)
    S = pd.DataFrame([step(e, k, m, int((e, k) in ((1, 130), (2, 190), (5, 130)))) for e, m in ((1, 0.1), (2, 0.1), (3, 0.8), (4, 0.1), (5, 0.1), (6, 0.1))
                      for k in range(103 if e == 6 else 100, 200, 3)])
    A, Nin, Nout = (set(x["enc"]) for x in agent.groups(W, C, S))
    assert A == {1} and Nin == {2} and Nout == {3}


def test_an_action_is_read_in_the_replayed_world():
    """agent.world_point: the ship that limits the predicted plane is followed on its recorded track. Ship 1 is dead ahead on the
    reciprocal course and limits the prediction (distance 0); in the record it turns away at once and passes at 0.56 n mile. Ship 2
    passes 1 n mile to starboard in both. The point is the recorded passage of ship 1, not the prediction and not ship 2."""
    t = np.arange(400) * 10.0

    class Store:                                             # recorded tracks from k = 0, one point every 10 s
        x = np.concatenate([-3.0 * t, np.full(400, 1852.0)])
        y = np.concatenate([4000.0 - 5.2 * t, 9000.0 - 6.0 * t])
        svx, svy = np.concatenate([np.full(400, -3.0), np.zeros(400)]), np.concatenate([np.full(400, -5.2), np.full(400, -6.0)])

        def contiguous_from(self, m, k):
            return (m - 1) * 400 + k, m * 400

    class Day:
        store = Store()

        def targets(self, ego, k, op):                       # what the own ship observes: both ships on a course of 180 deg at 6 m/s
            return [(1, "track", np.array([0.0, 4000.0]) - op, np.array([0.0, -6.0]), ""), (2, "track", np.array([1852.0, 9000.0]) - op, np.array([0.0, -6.0]), "")]

    own = (np.zeros(2), np.array([0.0, 6.0]))
    tg, sim = plane.cpa(Day(), 0, 0, 150.0, 0.0, 6.0, (0.0, 1.0), [(0.0, 1.0)], own=own)
    assert sim["dmin"][0, 0] < 0.01 * NM and abs(sim["dmin"][1, 0] - NM) < 0.02 * NM          # predicted: ship 1 at distance 0, ship 2 at 1 n mile
    d, tau = agent.world_point(Day(), 0, 0, 150.0, 0.0, 6.0, (0.0, 1.0), own)
    assert abs(d - 1035.0 / NM) < 0.02 and abs(tau - 333.0 / 60) < 0.2
    away = (np.array([0.0, 20000.0]), np.array([0.0, 6.0]))                                   # both ships astern and opening: no ship approaches
    assert all(np.isnan(agent.world_point(Day(), 0, 0, 150.0, 0.0, 6.0, (0.0, 1.0), away)))


def test_a_stage_runs_again_only_if_a_stage_it_reads_has_run(tmp_path, monkeypatch):
    """A step whose results exist is skipped. Once a step has run, the later steps run too - but not those of a stage that does not
    read from the stage in which it ran (needs): a new step of stage compare must not make the ablation run its versions again."""
    from tern import util
    monkeypatch.setattr(util, "OUT", tmp_path)
    monkeypatch.setitem(util._run, "steps", [])
    monkeypatch.setitem(util._run, "ran", set())
    ran = []

    def step(name):
        def fn(workers):
            ran.append(name)
            (tmp_path / f"{name}.txt").write_text("x")
        return name, fn, [f"{name}.txt"], name
    for n in ("a", "b", "c", "d"):
        (tmp_path / f"{n}.txt").write_text("x")
    util.run_steps("compare", [step("a"), step("new"), step("b")], 1)         # 'a' exists: skipped; 'new' is missing: it runs, and 'b' after it
    util.run_steps("ablation", [step("c")], 1, needs=("fit", "validate"))     # does not read stage compare: skipped
    util.run_steps("figures", [step("d")], 1)                                 # reads every stage before it: runs
    assert ran == ["new", "b", "d"]
    assert [s["status"] for s in util._run["steps"]] == ["skipped", "done", "done", "skipped", "done"]
