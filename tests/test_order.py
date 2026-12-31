"""The order of the tests of one decision step: ordinary avoidance, emergency check, return request, keep. The first test that
holds decides the step."""
import numpy as np
import pytest

from tern import agent
from tern.core import plane
from tern.agent import Policy
from tern.config import BAND, GUARD_D, GUARD_T


class Count:
    """A random generator that counts the numbers it hands out."""

    def __init__(self):
        self.g, self.n = np.random.default_rng(0), 0

    def random(self):
        self.n += 1
        return self.g.random()


def scene(gap, offset, cmd):
    """Head-on, 150 m and 6 m/s each, the other ship `gap` m ahead and `offset` m to starboard of the plan line; the own ship sails the
    command in force `cmd` (off the plan)."""
    L, U, t = 150.0, 6.0, np.arange(181) * 10.0
    h = np.radians(cmd[0])
    ov = np.array([U * np.sin(h), U * np.cos(h)])
    paths = [(np.full(181, float(offset)), gap - U * t)]
    tg = [(1, "rec", np.array([float(offset), float(gap)]), np.array([0.0, -U]), L)]
    look = lambda cmds: (tg, plane.sim_paths(L, 0.0, U, ov, cmd, cmds, paths))
    return look, ov


def model(p_act, p_back):
    """Tables that give the same probability everywhere: of acting, and of returning."""
    return dict(reach=dict(med={"HEADON": 0.45}, all=0.5), when_type={}, when_pool={}, when_base=p_act, when_bg=0.0, back={}, back_base=p_back, net={})


def step(kind, gap, offset, cmd, p_act, p_back):
    look, ov = scene(gap, offset, cmd)
    rng = Count()
    new, s, _, _, ev = agent.decide(Policy(model(p_act, p_back), kind), rng, cmd, look, ov, 0.0, lambda m: "cargo")
    return new, s, ev, rng.n


A = (4000.0, 0.0, (5.0, 1.0))        # emergency state; the plan passes closer than the command in force: a return is refused
B = (4000.0, 250.0, (5.0, 1.0))      # emergency state; the plan passes farther than the command in force: a return is allowed
C = (4000.0, 2500.0, (10.0, 1.0))    # the command in force is outside the band and off the plan


@pytest.fixture
def by_net(monkeypatch):
    """A version whose command does not come from the plane, as the command of the network: table H says when, a stand-in for the
    network gives the side and the size (starboard, 20 deg), and the plane check reads the command. The network itself needs trained
    weights; this version runs the same lines of decide() without them. It is defined for the test only."""
    monkeypatch.setitem(agent.VERSIONS, "_net", dict(when="table", take="net", open="crews", back="table", label="test"))
    monkeypatch.setattr(agent.net, "how", lambda N, sc: (0.9, 20.0))
    return "_net"


def test_the_three_states_are_what_the_cases_need():
    for state, urgent, refused in ((A, True, True), (B, True, False), (C, False, False)):
        _, s, _, _ = step("agent", *state, 0.0, 0.0)
        assert (s["mn"] < GUARD_D and 0 < s["tm"] < GUARD_T) == urgent == s["urgent"] and s["in_band"] == urgent and s["dev"]
        assert (s["mp"] < BAND and s["mp"] < s["m0"]) == refused


@pytest.mark.parametrize("kind", ["agent", "_net"])
def test_a_return_does_not_hide_the_emergency(kind, by_net):
    """State A, the table of acting silent, the return always drawn: the emergency check acts, and no return is drawn."""
    new, s, ev, n = step(kind, *A, 0.0, 1.0)
    assert s["branch"] == 2 and ev["type"] == "step" and ev["guard"] == "late" and new != A[2]
    assert n == 1 and np.isnan(s["r_B"])                    # one draw (table H), none for the return


@pytest.mark.parametrize("kind", ["agent", "_net"])
def test_the_emergency_check_comes_before_an_allowed_return(kind, by_net):
    """State B: the plan passes farther than the command in force, so a return would be allowed; the emergency check acts first."""
    new, s, ev, _ = step(kind, *B, 0.0, 1.0)
    assert s["branch"] == 2 and ev["type"] == "step" and ev["guard"] == "late"


def test_the_ordinary_avoidance_needs_the_band():
    """State C, both draws always come up: outside the band the ordinary avoidance is not entered, so the return request is made
    and allowed."""
    new, s, ev, n = step("agent", *C, 1.0, 1.0)
    assert s["branch"] == 3 and ev == dict(type="back") and new == (0.0, 1.0) and n == 2 and not s["in_band"]


def test_the_ordinary_avoidance_comes_first():
    """State A with the table of acting always drawn: the command is selected by the first test (no 'last moment' in its record)."""
    new, s, ev, n = step("agent", *A, 1.0, 1.0)
    assert s["branch"] == 1 and ev["type"] == "step" and "guard" not in ev and n == 1


def test_nothing_holds_and_the_command_stays():
    new, s, ev, n = step("agent", *C, 0.0, 0.0)
    assert s["branch"] == 4 and ev is None and new == C[2] and n == 2 and s["r_B"] >= 0.0
    look, ov = scene(*A)
    new, s, _, _, ev = agent.decide(Policy(model(1.0, 1.0), "agent"), Count(), (0.0, 1.0), lambda cmds: ([], None), ov, 0.0, lambda m: "cargo")
    assert s["branch"] == 4 and ev is None and np.isnan(s["r_H"]) and s["m0"] == np.inf       # no ship: no draw, nothing to do


def test_the_command_of_the_network_goes_through_the_plane_check(by_net):
    """State E, table H always drawn: the stand-in orders 20 deg to starboard by the first test; the event notes the network as its source."""
    new, s, ev, n = step("_net", *E, 1.0, 0.0)
    assert s["branch"] == 1 and ev["type"] == "step" and ev["stbd"] and n == 1
    assert (ev["how"] == "net" and new == (20.0, 1.0)) or ev["how"] == "check, step"       # the plane check keeps the command, or replaces it on the same side


# ---------------------------------------------------------------- the two ablations that put a fixed rule in the place of a table
D = (8000.0, 0.0, (10.0, 1.0))       # no emergency; the command in force is outside the band, the plan passes inside it and closer: a return is refused
E = (8000.0, 0.0, (0.0, 1.0))        # no emergency (TCPA about 11 min); the command in force is the plan and lies inside the band
STATES = (A, B, C, D, E)


def same_step(a, b):
    """Two steps took the same test, ordered the same command and drew the same number of random numbers."""
    return a[1]["branch"] == b[1]["branch"] and a[0] == b[0] and a[3] == b[3]


def test_the_states_of_the_two_ablations_are_what_the_cases_need():
    _, s, _, _ = step("agent", *D, 0.0, 0.0)
    assert s["dev"] and not s["urgent"] and not s["in_band"] and s["mp"] < BAND and s["mp"] < s["m0"]
    _, s, _, _ = step("agent", *E, 0.0, 0.0)
    assert not s["dev"] and not s["urgent"] and s["in_band"]


def test_act_now_is_the_agent_with_probability_one_in_place_of_table_h():
    """'act_now' does not read table H: whatever the table says, its step is the step of the agent whose table gives 1 everywhere."""
    for state in STATES:
        for p_act in (0.0, 0.3, 1.0):
            for p_back in (0.0, 1.0):
                assert same_step(step("act_now", *state, p_act, p_back), step("agent", *state, 1.0, p_back)), (state, p_act, p_back)


def test_act_now_acts_at_the_first_step_inside_the_band_and_only_there():
    """State E, table H silent: the agent keeps its command, 'act_now' selects a command on the plane by the first test, with the same
    single draw. State C (outside the band): no avoidance is selected."""
    new, s, ev, n = step("agent", *E, 0.0, 0.0)
    assert s["branch"] == 4 and ev is None and new == E[2] and n == 1
    new, s, ev, n = step("act_now", *E, 0.0, 0.0)
    assert s["branch"] == 1 and ev["type"] == "step" and "guard" not in ev and new != E[2] and n == 1
    new, s, ev, n = step("act_now", *C, 0.0, 0.0)
    assert s["branch"] == 4 and ev is None and new == C[2]


def test_return_now_is_the_agent_with_probability_one_in_place_of_table_b():
    """'return_now' does not read table B: whatever the table says, its step is the step of the agent whose table gives 1 everywhere."""
    for state in STATES:
        for p_act in (0.0, 1.0):
            for p_back in (0.0, 0.3, 1.0):
                assert same_step(step("return_now", *state, p_act, p_back), step("agent", *state, p_act, 1.0)), (state, p_act, p_back)


def test_return_now_returns_as_soon_as_the_return_check_allows():
    """Table B silent. State C, the plan is clear: the agent stays, 'return_now' returns. State D, the plan lies in the band and closer
    than the command in force: 'return_now' asks and the return check refuses."""
    new, s, ev, n = step("agent", *C, 0.0, 0.0)
    assert s["branch"] == 4 and new == C[2]
    new, s, ev, n = step("return_now", *C, 0.0, 0.0)
    assert s["branch"] == 3 and ev == dict(type="back") and new == (0.0, 1.0) and n == 2
    new, s, ev, n = step("return_now", *D, 0.0, 0.0)
    assert s["branch"] == 3 and ev is None and new == D[2] and n == 2


def test_the_notes_beside_the_result_files():
    """A note holds the choices of a version. Runs noted by an earlier version of the code are the runs of the same version now: that note holds the parts
    every version shares as further keys, and names the return only where it is not table B. A changed choice is seen."""
    from tern.stages.validate import choices, same
    assert choices("agent") == dict(when="table", take="plane", open="crews", back="table", rules="on", guard="set", scale=1, seed=0)
    assert choices("act_now")["when"] == "now" and choices("return_now")["back"] == "now" and choices("agent_like")["open"] == "band"
    old = dict(when="table", plane="predicted", take="plane", open="crews", speed="last", tables="type", late="moment", check=True)
    assert same(old, "agent") and same(dict(old, back="now"), "return_now") and same(dict(old, when="now"), "act_now") and same(dict(old, open="band"), "agent_like")
    assert same(dict(when="net", plane="predicted", take="net", open="crews", speed="none", tables="type", late="moment", check=True), "net")
    assert not same(old, "return_now") and not same(old, "act_now") and not same(dict(old, back="now"), "agent") and not same(None, "agent")
    assert all(same(choices(k), k) for k in ("agent", "agent_like", "act_now", "return_now", "net", "no_rules", "guard01", "net_s1"))
    assert not same(choices("agent"), "no_rules") and not same(choices("agent"), "guard01") and not same(choices("net"), "net_s1")      # every choice is seen


def test_an_ablation_file_older_than_stage_validate_is_run_again(tmp_path, monkeypatch):
    """A command stopped inside the ablation leaves the files of an earlier run beside the new files of stage validate. The step must not
    be skipped then: its STALE function gives the reason."""
    import os
    from tern.stages import ablation as X
    monkeypatch.setattr(X, "OUT", tmp_path)
    for n, t in (("abl_multi", 1000), ("multi", 2000), ("replay", 2000), ("abl_replay", 3000)):
        (tmp_path / f"{n}.parquet").write_bytes(b"x")
        os.utime(tmp_path / f"{n}.parquet", (t, t))
    assert "older" in X.STALE["multi"]() and X.STALE["replay"]() == ""
    os.utime(tmp_path / "abl_multi.parquet", (3000, 3000))
    assert X.STALE["multi"]() == ""
    (tmp_path / "abl_multi.parquet").unlink()
    assert X.STALE["multi"]() == ""                          # no file: the step runs anyway
