"""
The step agent on the action plane.

Every 30 s the agent reads the plane at the origin (the command in force): the limiting ship, its DCPA and TCPA, and the type
of encounter (the role of the own ship towards it). The other ships are assumed to go straight on (the predicted plane).
Then it decides, in a fixed order; the first test that holds decides the step (decide):
    1 ordinary avoidance   the command in force is inside the band and the draw of table H comes up
    2 emergency check      the limiting ship is below GUARD_D n mile and its TCPA below GUARD_T min: it acts at once, without a draw
    3 return request       the command is off the plan and the draw of table B comes up; a return into the band, closer than the
                           command in force, is not issued (return check)
    4 otherwise            the command in force stays
    WHEN   table H of the type of encounter gives the probability of acting at this step (Policy.when).
    WHAT   the command is selected on the plane (select, plane.take): among the course changes that are safe (the DCPA field over
           all ships reaches the distance D) and compliant towards the limiting ship (plane.comply_cmd: Rules 14, 15, 17 c), the
           one nearest to the command in force. D = the median distance the crews' opening turns reach in this type of encounter.
           The course row is read first. If no compliant course change leaves the band, the agent reads the speed column and
           slows down (Rule 8 (c) and (e); crews turn in 93 % of the cases in which both would do). Speed is only reduced.
           Compliance is given up only when no compliant command leaves the band. A command is changed only while it lies
           inside the band.
    BACK   while away from the plan: table B gives the probability of requesting the return, by the DCPA of the plan and
           whether the ship has passed (Policy.back).
That is the agent of the paper (version 'agent'). A version is a set of choices (configs/method.json, "versions"); Policy(M, kind) reads them:
    when   table  table H                    now  probability 1: it acts at the first step at which its command lies inside the band
           net    the network gives the probability
           const  one probability inside the band        dcpa   the probability by DCPA alone
           cum    acts when the accumulated probability of table H inside the band reaches CUM_LEVEL (no draw)
    take   plane  the selection above        net  the network gives the side and the size; the plane check reads its command (check)
    open   crews  the distance D             band the edge of the band (0.3 n mile) in place of D
                                             all  one distance for every type of encounter: the median of all types (reach['all'])
    back   table  table B                    now  probability 1: the return is requested at every step off the plan
           passed the return is requested once the closest ship under the plan has passed
    rules  on     compliant commands first   off  the directional condition is left out of the selection
    guard  the DCPA limit of the emergency check (n mile); scale: factor on the probability of acting; seed: training of the network
Some of the versions of the configuration:
    agent        the agent of the paper (TERN)
    agent_like   the same with the edge of the band in place of the distance D
    act_now      the same with probability 1 in place of table H
    return_now   the same with probability 1 in place of table B
    net          the learned policy: a network that reads the ships themselves (net.py), in the same loop
fit() learns the tables from the fit days; run() replays one encounter; test_set() defines the validation encounters.
"""
import json
import os
import pickle
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")              # one thread per process: the days run side by side

import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402
from sklearn.linear_model import LogisticRegression        # noqa: E402

from tern import config                                             # noqa: E402
from tern.config import (BAND, DB, DELTA, DT, FIT_END, GIVE, GUARD_D, GUARD_T, K_RATE, KN, LEVEL, NM, OUT, PS, RB, ROOT, SHRINK, STEP,       # noqa: E402
                            T_HEAD, T_SPEED, TB, TURN_MIN, DU_MIN, GAIN_MIN, US, VERSIONS, ABLATION, KINDS, CUM_LEVEL, EXTEND, NET_SEEDS, PLANT,
                            TEST_BAND, TEST_GAIN, TEST_KIND, TEST_N)
from tern import network as net                                        # noqa: E402
from tern.core import plane as ap                                # noqa: E402
from tern.core import Relations                             # noqa: E402
from tern.util import log                                   # noqa: E402


# ------------------------------------------------------------------ fitting
def side_d(f):
    """Turn that port needs minus turn that starboard needs to reach LEVEL, in units of 10 deg (a side without a way out counts 90 deg)."""
    return float(np.clip(np.nan_to_num(f[f"P{LEVEL}"], nan=90.0) - np.nan_to_num(f[f"S{LEVEL}"], nan=90.0), -30, 30) / 10.0)


def side_x(f):
    """Attributes of the starboard step minus those of the port step (the logit with three terms)."""
    b = lambda v: 1.0 if v is True or v == 1 else 0.0
    return [side_d(f), b(f["okS"]) - b(f["okP"]), b(f["keepS"]) - b(f["keepP"])]


def fit_steps():
    """The samples every table is counted on: the steps of the fit days, each with the change of command made at it (if any), and
    all changes of command."""
    S = pd.read_parquet(OUT / "steps.parquet")
    C = pd.read_parquet(OUT / "changes.parquet")
    S = S.merge(C[["date", "enc", "i", "turn", "du", "gain_j", "dpsi", "dp0"]].rename(columns={"i": "ev_i"}), on=["date", "enc", "ev_i"], how="left")
    return S[S["date"] <= FIT_END].copy(), C


def back_steps(S, C):
    """The steps table B is counted on: steps whose command in force is away from the plan, in the encounters whose first change of
    command is an opening turn made in the band. back = at this step the crew brings the course nearer to the plan by more than 1 deg;
    mp = DCPA of the plan (n mile; no ship: 9); passed = the ship that comes nearest under the plan is no longer approaching."""
    first = C.sort_values(["date", "enc", "i"]).groupby(["date", "enc"]).first().reset_index()
    first = first[(first["turn"].abs() >= 5) & (first["m_old"] < BAND) & (first["gain_j"] > GAIN_MIN)][["date", "enc"]]
    R = S[S["dev"]].merge(first, on=["date", "enc"])
    R["back"] = ((R["acted"] == 1) & (R["dpsi"].abs() < R["dp0"].abs() - 1)).astype(int)
    R["mp"], R["passed"] = (R["m_plan"] / NM).fillna(9), (R["tau_plan"].fillna(0) <= 0).astype(int)
    return R


def fit(workers=1):
    S, C = fit_steps()
    S["mn"], S["tm"] = (S["m"] / NM).fillna(9.0), (S["tau"] / 60).fillna(40.0)
    S["resolve"] = ((S["acted"] == 1) & (S["turn"].abs() >= TURN_MIN) & (S["gain_j"] > GAIN_MIN)).astype(int)        # opening turn
    M = {}
    # WHEN (table H): opening turns per step, by predicted DCPA and TCPA; background = the same rate between 0.5 and 1 n mile (turns unrelated to ships)
    G = pd.DataFrame(dict(d=np.digitize(S["mn"], DB) - 1, t=np.digitize(S["tm"], TB) - 1, role=S["role"], y=S["resolve"]))
    base = float(S["resolve"].mean())
    bg = float(S.loc[(S["mn"] >= 0.5) & (S["mn"] < 1.0), "resolve"].mean())
    g = G.groupby(["d", "t"])["y"].agg(["sum", "size"])                      # the table of all types (read when the type of encounter is unknown)
    M["when_pool"] = {k: float(v) for k, v in ((g["sum"] + SHRINK * base) / (g["size"] + SHRINK)).items()}
    # one table per type of encounter: a cell with few steps leans on the same cell of the table of all types
    g = G[G["role"].isin(list(GIVE))].groupby(["d", "t", "role"])["y"].agg(["sum", "size"])
    prior = np.array([M["when_pool"][(d, t)] for d, t, _ in g.index])
    M["when_type"] = {k: float(v) for k, v in ((g["sum"] + SHRINK * prior) / (g["size"] + SHRINK)).items()}
    M["when_type_n"] = {k: int(v) for k, v in g["size"].items()}
    M["when_bg"], M["when_base"] = bg, base
    # simpler models of the moment, for the comparisons: one probability for every step inside the band; the probability by DCPA alone
    M["when_const"] = float(S.loc[(S["mn"] < BAND) & (S["tau"] > 0), "resolve"].mean())
    g = G.groupby("d")["y"].agg(["sum", "size"])
    M["when_dcpa"] = {int(k): float(v) for k, v in ((g["sum"] + SHRINK * base) / (g["size"] + SHRINK)).items()}
    # BACK (table B): excursions that started with an opening turn inside the band
    R = back_steps(S, C)
    g = pd.DataFrame(dict(d=np.digitize(R["mp"], RB) - 1, p=R["passed"], y=R["back"])).groupby(["d", "p"])["y"].agg(["sum", "size"])
    rb = float(R["back"].mean())
    M["back"] = {k: float(v) for k, v in ((g["sum"] + SHRINK * rb) / (g["size"] + SHRINK)).items()}
    M["back_base"] = rb
    # the opening turns inside the band: the distance they reach (D), and what the records say about their side, size and time
    Tn = pd.read_parquet(OUT / "turns.parquet")
    Tn = Tn[Tn["fit"] & Tn["opens"]].copy()
    log.info(f"   tables H and B counted on {len(S)} steps; now the distance, side, size and time of the {len(Tn)} opening turns")
    lg = LogisticRegression(C=1.0).fit(np.array([side_x(r) for r in Tn.to_dict("records")]), Tn["stbd"])
    M["side"] = dict(coef=lg.coef_[0].tolist(), const=float(lg.intercept_[0]))
    M["steps"] = np.sort(Tn["aturn"].to_numpy(float))
    M["act_time"] = dict(q25=float(Tn["tau"].quantile(.25)), q50=float(Tn["tau"].median()), n=int(len(Tn)))                # TCPA at the crews' opening turns (min; turns.parquet holds minutes)
    out = Tn[(Tn["m_new"] >= BAND) & np.isfinite(Tn["m_new"])]              # opening turns that end outside the band: the distance they reach (inf: no ship approaches any more, there is no distance to read)
    M["reach"] = dict(med={q: float(g["m_new"].median()) for q, g in out.groupby("role")}, n={q: int(len(g)) for q, g in out.groupby("role")},
                      all=float(out["m_new"].median()))
    B = S[(S["mn"] < BAND) & (S["tm"] > 0) & (S["tm"] <= 30)]
    M["when_role"] = {r: [float(v), int(n)] for r, (v, n) in B[B["role"] != ""].groupby("role")["resolve"].agg(["mean", "size"]).iterrows()}
    if any("net" in (VERSIONS[k]["when"], VERSIONS[k]["take"]) for k in {*KINDS, *ABLATION}):      # the black box: a network on the scene itself
        used = {VERSIONS[k]["seed"] for k in {*KINDS, *ABLATION} if "net" in (VERSIONS[k]["when"], VERSIONS[k]["take"])}
        M["nets"] = net.fit(S, Tn, workers, [s for s in NET_SEEDS if s in used])
        if 0 in M["nets"]:
            M["net"] = M["nets"][0]
    pickle.dump(M, open(OUT / "models.pkl", "wb"))
    log.info(f"WHEN: {int(S['resolve'].sum())} opening turns in {len(S)} steps; background {bg * 100:.2f} per 100 steps")
    log.info("WHEN inside the band, opening turns per 100 steps by role: " + ", ".join(f"{r} {v * 100:.2f} (n={n})" for r, (v, n) in M["when_role"].items()))
    log.info(f"BACK: {int(R['back'].sum())} turns back in {len(R)} steps")
    log.info("REACH: median distance the opening turns reach (n mile), by type of encounter: "
             + ", ".join(f"{q} {v:.2f} (n {M['reach']['n'][q]})" for q, v in M["reach"]["med"].items()) + f"; all types {M['reach']['all']:.2f}")
    log.info(f"SIDE of the crews: logit on {len(Tn)} turns: P(starboard) = sigmoid({M['side']['const']:.2f} + {lg.coef_[0][0]:.2f} x (theta_P - theta_S)/10 "
             f"+ {lg.coef_[0][1]:.2f} x (S compliant - P compliant) + {lg.coef_[0][2]:.2f} x (S keeps side - P keeps side))")
    log.info(f"SIZE of the crews: {len(Tn)} turns, quantiles 10/25/50/75/90 % = {np.quantile(M['steps'], [.1, .25, .5, .75, .9]).round(1).tolist()} deg")
    log.info(f"TIME of the crews: TCPA at their opening turns: lower quartile {M['act_time']['q25']:.1f} min, median {M['act_time']['q50']:.1f} min (n {M['act_time']['n']})")
    return M


# ------------------------------------------------------------------ the policy of one version
class Policy:
    def __init__(self, M, kind):
        """kind = name of a version of configs/method.json; its choices set what the policy does."""
        v = VERSIONS[kind]
        self.M, self.kind = M, kind
        self.when_by = v["when"]                            # table: table H gives the probability of acting; now: probability 1; net: the network gives it
        self.take = v["take"]                               # plane: the command is selected on the action plane; net: the network gives the side and the size
        self.open = v.get("open", "crews")                  # crews: the selection opens the distance to D, the distance the crews reach; band: to the edge of the band; all: to the median over all types
        self.back_by = v.get("back", "table")               # table: table B gives the probability of requesting the return; now: probability 1
        self.rules = v.get("rules", "on") == "on"           # on: compliant commands come first in the selection; off: the directional condition is left out
        self.guard = GUARD_D if v.get("guard", "set") == "set" else float(v["guard"])      # DCPA limit of the emergency check (n mile)
        self.scale = float(v.get("scale", 1))               # factor on the probability of acting
        seed = v.get("seed", 0)                             # which training of the network
        self.net = (M.get("net") if seed == 0 else M["nets"][seed]) if "net" in (self.when_by, self.take) else None

    def when(self, s):
        """Probability of acting at this step."""
        if self.when_by == "now":                           # probability 1 in place of table H: decide() acts at the first step at which the command in
            return 1.0                                      # force lies inside the band (the draw is still made, so the random numbers stay those of the agent)
        if self.when_by == "net":
            return net.p_when(self.net, s.get("scene"))
        if self.when_by == "const":
            return min(self.scale * max(self.M["when_const"] - self.M["when_bg"], 0.0), 1.0)
        if self.when_by == "dcpa":
            return min(self.scale * max(self.M["when_dcpa"].get(int(np.digitize(s["mn"], DB) - 1), self.M["when_base"]) - self.M["when_bg"], 0.0), 1.0)
        M = self.M                                          # table H: the table of the type of encounter (type unknown: the table of all types), its background taken off
        d, t = int(np.digitize(s["mn"], DB) - 1), int(np.digitize(s["tm"], TB) - 1)
        pool = M["when_pool"].get((d, t), M["when_base"])
        return min(self.scale * max((M["when_type"].get((d, t, s["role"]), pool) if s["role"] in GIVE else pool) - M["when_bg"], 0.0), 1.0)

    def back(self, s):
        """Probability of requesting the return to the plan at this step (the command in force is off the plan)."""
        if self.back_by == "now":                           # probability 1 in place of table B: the return is requested at every step off the plan,
            return 1.0                                      # so the ship returns as soon as the return check allows it
        if self.back_by == "passed":
            return float(s["passed"])
        return self.M["back"].get((int(np.digitize(s["mp"], RB) - 1), int(s["passed"])), self.M["back_base"])


# ------------------------------------------------------------------ what the agent reads from the plane
def relations(D=None, ego=None, k0=None):
    """What one ship remembers during one run: the overtaking relations she is in (core.Relations), at the start read from the recorded
    tracks before it (plane.relations). One for every ship and run."""
    return ap.relations(D, ego, k0)


def origin_state(tg, sim, ov, rel=None):
    """DCPA field at the origin (command 0 of sim) and at the plan (command 1); type of encounter towards the limiting ship.
    rel = the relations of this ship and run (relations()), brought up to date here, once per step; None: the present geometry alone.
    mp and passed, the inputs of table B, keep every ship: 'passed' says that the closest one under the plan is moving away."""
    s = dict(n_ships=len(tg), mn=9.0, tm=40.0, n05=0, j=-1, rng=np.inf, mp=9.0, passed=1, role="", tk=-1.0)
    if not tg:
        return s
    dm, tm = sim["dmin"][:, 0], sim["tmin"][:, 0]
    s["rng"] = float(min(np.hypot(*x[2]) for x in tg))
    types = (rel or Relations(0, 0)).update(ov, tg, tm)
    app = np.flatnonzero(tm > 0)
    if len(app):
        j = int(app[np.argmin(dm[app])])
        s.update(mn=float(dm[j] / NM), tm=float(tm[j] / 60), n05=int((dm[app] < 0.5 * NM).sum()), j=j, mmsi=int(tg[j][0]), role=types[j],
                 tk=float(np.hypot(*tg[j][3]) / KN))
    jp = int(np.argmin(sim["dmin"][:, 1]))
    s.update(mp=float(sim["dmin"][jp, 1] / NM), passed=int(sim["tmin"][jp, 1] <= 0))
    return s


def world_point(D, ego, k, L, psi, U, cmd, own):
    """Where an action lies in the replayed world. It is read in one way for the crews (stage process, hind.parquet), the agent,
    its versions and the published methods: the ship that limits the predicted plane at this step is followed on its recorded
    track while the own ship keeps the command in force 'cmd'. Returns (smallest distance to that ship in n mile, time until it
    in min); (nan, nan) if no ship approaches on the predicted plane."""
    res = ap.cpa(D, ego, k, L, psi, U, cmd, [cmd], own=own)
    if res is None or res[1] is None:
        return np.nan, np.nan
    tg, sim = res
    app = np.flatnonzero(sim["tmin"][:, 0] > 0)
    if not len(app):
        return np.nan, np.nan
    j = int(app[np.argmin(sim["dmin"][app, 0])])
    real = ap.cpa(D, ego, k, L, psi, U, cmd, [cmd], own=own, tg=tg, real=True)[1]
    return float(real["dmin"][j, 0] / NM), float(real["tmin"][j, 0] / 60)


def side_feats(tg, sim, j, ov, role):
    """What the course row centred on the command in force says about the two sides, noted with every command of a run: the type of
    encounter towards ship j (role, read by origin_state); the smallest turn to starboard and to port that opens the DCPA field to LEVEL n mile (S, P; nan: none
    within 60 deg); and for each of these two turns: is it compliant towards ship j, does it keep the passing side."""
    n = len(DELTA)
    m_row = ap.field(sim)[:, :n].min(axis=0)
    _, ahead = ap.role_ahead(ov, tg[j][2], tg[j][3], sim, j, n)
    f = dict(role=role, S=ap.theta(m_row, LEVEL, 1), P=ap.theta(m_row, LEVEL, -1))
    f["okS"], f["keepS"] = ap.cand(m_row, sim["lab"][j, :n], sim["dmin"][j, :n], ahead, role, LEVEL, 1)
    f["okP"], f["keepP"] = ap.cand(m_row, sim["lab"][j, :n], sim["dmin"][j, :n], ahead, role, LEVEL, -1)
    return f


def advance(x, y, psi, U, psi_c, U_c, L, sec=STEP * DT, dt=5.0, lag=1.0, rate=1.0, drift=(0.0, 0.0)):
    """Own-ship response to a course and speed order: first-order heading with a rate limit, first-order speed. lag, rate: factors on the
    time constants and on the largest rate of turn; drift: velocity of a current (m/s, east and north)."""
    for _ in range(int(sec / dt)):
        Uu = max(U, 0.3)
        e = (psi_c - psi + np.pi) % (2 * np.pi) - np.pi
        st = np.sign(e) * min(abs(e) * (1 - np.exp(-dt / max(T_HEAD * L / Uu * lag, 1.0))), Uu / (K_RATE * L) * dt * rate)
        x, y = x + dt * U * np.sin(psi) + dt * drift[0], y + dt * U * np.cos(psi) + dt * drift[1]
        psi, U = psi + st, U + (U_c - U) * (1 - np.exp(-dt / (T_SPEED * L * lag)))
    return x, y, psi, U


DRIFT = (PLANT["current_ms"] * float(np.sin(np.radians(PLANT["current_deg"]))), PLANT["current_ms"] * float(np.cos(np.radians(PLANT["current_deg"]))))
LATE = int(round(PLANT["delay_s"] / (STEP * DT))) - 1          # decision steps an order waits longer than the agent expects


class Plant:
    """The simulated response of one ship during one run (configs/method.json, plant). The agent predicts with 'response'; with the values of
    the paper the two are the same. Call it once per decision step with the order that was in force when the step began."""

    def __init__(self):
        self.orders = []

    def __call__(self, x, y, hd, sp, psi, cmd, U, L):
        self.orders.append(cmd)
        c = self.orders[-1 - LATE] if len(self.orders) > LATE else (0.0, 1.0)
        return advance(x, y, hd, sp, psi + np.radians(c[0]), c[1] * U, L, lag=PLANT["lag"], rate=PLANT["rate"], drift=DRIFT)


def plane(D, ego, k, L, psi, U, cmd, own=None, tg=None, real=False):
    """DCPA field of the whole plane (course offset from the plan x speed ratio), 0..255 = 0..1 n mile. real: the other ships on their
    recorded tracks instead of straight on (shown beside the predicted plane in the case figures)."""
    res = ap.cpa(D, ego, k, L, psi, U, cmd, [(a, b) for a in PS for b in US], own=own, tg=tg, real=real)
    if res is None or res[1] is None:
        return np.full(len(PS) * len(US), 255, np.uint8)
    return np.clip((res[1]["dmin"] if real else ap.field(res[1])).min(axis=0) / NM * 255, 0, 255).astype(np.uint8)


def decide(pol, rng, cmd, look, ov, psi, typ, rel=None):
    """One decision of the agent at the present state. look(commands) -> (ships, DCPA / TCPA of the commands). rel = the overtaking
    relations of this ship (relations(), the same object at every step of a run); None: the type of encounter of the present geometry.
    Returns the new command, the state read at the origin, the two probabilities and the event (None: nothing done)."""
    tg, sim = look([cmd, (0.0, 1.0)])
    s = origin_state(tg, sim, ov, rel)
    dev = s["dev"] = abs(cmd[0]) >= TURN_MIN - 1e-9 or abs(cmd[1] - 1) >= DU_MIN - 1e-9      # the command in force is away from the plan
    if pol.net is not None:
        s["scene"] = net.scene(tg, ov, psi, cmd, typ)       # the network reads the ships themselves
    p_act = pol.when(s)
    p_back = pol.back(s) if dev else 0.0
    new, ev = cmd, None
    # The order of one step. The first test that holds decides the step:
    #   1 ordinary avoidance   the command in force is inside the band and the draw of table H came up -> the command is selected on the plane
    #   2 emergency check      the limiting ship is below GUARD_D n mile and its TCPA below GUARD_T min -> the same selection, at once
    #   3 return request       the command is off the plan and the draw of table B came up -> the return check decides whether the plan is ordered
    #   4 otherwise            the command in force stays
    # s keeps what was read and drawn at this step: m0, in_band, urgent, r_H, r_B, and branch = the number of the test that held.
    s["m0"] = float(ap.field(sim)[:, 0].min() / NM) if tg else np.inf    # m_t of the command in force: smallest DCPA over the ships that still approach (n mile)
    s["in_band"] = bool(s["m0"] < BAND)
    s["urgent"] = urgent = bool(s["j"] >= 0 and s["mn"] < pol.guard and 0 < s["tm"] < GUARD_T)
    s["r_H"] = float(rng.random()) if s["j"] >= 0 else np.nan            # the draw of table H, made whenever a ship approaches
    s["r_B"], s["branch"] = np.nan, 4
    hit = bool(s["r_H"] < p_act)
    if pol.when_by == "cum":                                # no draw decides: the probabilities of the steps inside the band are accumulated
        if s["in_band"] and s["j"] >= 0:
            rel.log_none += float(np.log1p(-min(p_act, 1 - 1e-9)))
        hit = bool(s["in_band"] and 1 - np.exp(rel.log_none) >= CUM_LEVEL)
        if hit:
            rel.log_none = 0.0

    def back():                                             # the draw of table B, made when the step comes to the return request
        s["r_B"] = float(rng.random())
        return s["r_B"] < p_back

    if pol.take == "plane":
        if hit and s["in_band"]:                            # 1 ordinary avoidance
            s["branch"], (new, ev) = 1, select(pol, cmd, s, look, sim, ov, typ, tg)
        elif urgent:                                        # 2 emergency check: the same selection, without a draw
            s["branch"], (new, ev) = 2, select(pol, cmd, s, look, sim, ov, typ, tg, late=True)
        elif dev and back():                                # 3 return request
            s["branch"], new, ev = 3, (0.0, 1.0), dict(type="back")
            if tg:
                new, ev = check(new, ev, cmd, s, look, sim, ov, typ, tg)       # return check: a return into the band, closer than now, is not issued
        return new, s, p_act, p_back, ev
    if hit:                                                 # the network: 1 it gives the side and the size of the turn; the plane check below reads the command
        s["branch"] = 1
        tg2, sim2 = look([(cmd[0] + d, cmd[1]) for d in DELTA])
        f = side_feats(tg2, sim2, s["j"], ov, s["role"])
        pS, size = net.how(pol.net, s["scene"])
        stbd = bool(pS >= 0.5)                              # the more likely side, not a draw
        new = (float(np.clip(cmd[0] + (size if stbd else -size), -90, 90)), cmd[1])
        ev = dict(type="step", pS=pS, stbd=stbd, size=size, du=0.0, role=f["role"], S=f["S"], P=f["P"], okS=f["okS"], okP=f["okP"],
                  keepS=f["keepS"], keepP=f["keepP"], mmsi=int(tg[s["j"]][0]), type_j=typ(tg[s["j"]][0]), how="net")
        read_step(ev, new[0] - cmd[0], sim2, s["j"])
    elif urgent:                                            # 2 emergency check: no return is drawn; the plane check below orders the smallest turn that leaves the band
        s["branch"] = 2
    elif dev and back():                                    # 3 return request; the plane check below is its return check
        s["branch"], new, ev = 3, (0.0, 1.0), dict(type="back")
    if s["j"] >= 0 or (tg and ev is not None and ev["type"] == "back"):
        new, ev = check(new, ev, cmd, s, look, sim, ov, typ, tg)
        if ev is not None and ev.get("guard") == "late":
            s["branch"] = 2
    return new, s, p_act, p_back, ev


def select(pol, cmd, s, look, sim, ov, typ, tg, late=False):
    """The command selected on the plane (plane.take): among the commands that open the DCPA field (all ships) to the distance D and are
    compliant towards the limiting ship, the one nearest to the command in force. D = the median distance the crews' opening turns reach
    in this type of encounter, or the edge of the band ('open': 'band'). The course row is read first, then the speed column at the course
    in force: the speeds below the speed in force, by at least DU_MIN (Rule 8 (e): slacken speed), the smallest reduction first.
    late: the emergency check asked for the command, not the draw of table H. Returns (command, event); (cmd, None): nothing better."""
    n, j = len(DELTA), s["j"]
    us = [float(u) for u in US if u <= cmd[1] - DU_MIN + 1e-9]
    tg2, sim2 = look([(cmd[0] + d, cmd[1]) for d in DELTA] + [(cmd[0], u) for u in us])
    f = side_feats(tg2, sim2, j, ov, s["role"])
    role = f["role"]
    dd, uu = np.r_[DELTA, np.zeros(len(us))], np.r_[np.full(n, cmd[1]), us]
    fd = ap.field(sim2)                                     # a ship that moves away under a command does not count for it
    m = np.where(np.abs(cmd[0] + dd) <= 90 + 1e-9, fd.min(axis=0), -1.0)       # a command beyond the edge of the plane (course offset over 90 deg) is not offered
    ok = ap.comply_cmd(role, sim2["lab"][j], dd)            # compliance of every command towards the limiting ship
    D = BAND if pol.open == "band" else pol.M["reach"]["all"] if pol.open == "all" else pol.M["reach"]["med"].get(role, pol.M["reach"]["all"])
    use = ok if pol.rules else np.ones(len(ok), bool)
    groups = [(m[:n], use[:n], ap.row_cost(TURN_MIN))] + ([(m[n:], use[n:], cmd[1] - uu[n:])] if us else [])
    g, i, how = ap.take(groups, D, BAND, float(ap.field(sim)[:, 0].min()))
    if g is None:
        return cmd, None                                    # the command in force is outside the band, or the plane offers nothing better
    how = how if pol.rules else how.replace(", compliant", "")
    i += n * g
    d, u = float(dd[i]), float(uu[i])
    if abs(d) < 0.5 and g == 0:
        return cmd, None
    ev = dict(type="step", pS=np.nan, stbd=bool(d > 0), size=abs(d), du=u - cmd[1], role=role, S=f["S"], P=f["P"], okS=f["okS"], okP=f["okP"],
              keepS=f["keepS"], keepP=f["keepP"], mmsi=int(tg[j][0]), type_j=typ(tg[j][0]), how=("speed, " if g else "") + how, D=float(D))
    if late:
        ev["guard"] = "late"
    ev = read_step(ev, d, sim2, j)
    ev["ok"] = bool(ok[i])                                  # the command itself (a change of speed is not on the row)
    can = ok & np.isfinite(np.r_[ap.row_cost(TURN_MIN), np.zeros(len(us))])      # the compliant commands that are offered: how far does the best of them open?
    ev["best_ok"] = float(m[can].max() / NM) if can.any() else -1.0
    jm = int(np.argmin(fd[:, i]))
    ev["t_cpa"] = float(sim2["tmin"][jm, i] / 60)           # when the command taken reaches its closest distance (min); the window ends at WIN
    return (float(np.clip(cmd[0] + d, -90, 90)), u), ev


def read_step(ev, d, sim2, j):
    """What the row of the plane says about the course change d (deg) of a step: is it compliant towards the limiting ship j
    (plane.comply_row, the reading every version and the crews are measured by), and the turn each side needs to leave the band."""
    n = len(DELTA)
    z, m_row = n // 2, ap.field(sim2)[:, :n].min(axis=0)
    ev.update(ok=bool(ap.comply_row(ev["role"], sim2["lab"][j, :n])[z + int(np.clip(round(d), -z, z))]), S_band=ap.theta(m_row, BAND, 1), P_band=ap.theta(m_row, BAND, -1))
    return ev


def leave(m_row, m_old, stbd, keep=False):
    """Smallest course change of the row that leaves the band; the side asked for wins a tie. keep: the side asked for is kept
    whenever the band can be left on that side. If the row never leaves the band:
    the course change with the largest DCPA, if that is larger than the DCPA of the command in force. None: nothing better."""
    a, b = ap.theta(m_row, BAND, 1 if stbd else -1), ap.theta(m_row, BAND, -1 if stbd else 1)
    if keep and not np.isnan(a):
        return float(a if stbd else -a)
    if not (np.isnan(a) and np.isnan(b)):
        return float((a if stbd else -a) if np.isnan(b) or a <= b else (-b if stbd else b))
    i = int(np.argmax(m_row))
    return float(DELTA[i]) if m_row[i] > m_old + 1.0 else None


def check(new, ev, cmd, s, look, sim, ov, typ, tg):
    """Plane check. The command about to be issued is read on the plane before it goes out.
    1. A step that ends inside the band and closer than the command in force is replaced by the smallest turn on the same side that leaves the band.
    2. Return check: a return to the plan that ends inside the band and closer than the command in force is not issued.
    3. Emergency check: the limiting ship is below GUARD_D and its TCPA below GUARD_T, and nothing is issued: the smallest turn that leaves the band.
    DCPA of a command = smallest closest distance over all ships (the field of the plane). A version that selects its command on the plane
    uses rule 2 only: its command is read on the plane already, and its emergency check makes the same selection (decide). The network
    uses all three: its command comes from outside the plane."""
    fd = ap.field(sim)
    m_old, why = float(fd[:, 0].min()), None
    if ev is not None and ev["type"] == "back":
        m_plan = float(fd[:, 1].min())
        return (cmd, None) if m_plan < BAND * NM and m_plan < m_old else (new, ev)
    if ev is not None:                                      # a step
        m_new = float(ap.field(look([new])[1])[:, 0].min())
        if m_new < BAND * NM and m_new < m_old:
            why = "step"
    elif s.get("urgent", s["mn"] < GUARD_D and 0 < s["tm"] < GUARD_T):
        why = "late"
    if why is None:
        return new, ev
    tg2, sim2 = look([(cmd[0] + d, cmd[1]) for d in DELTA])
    f = side_feats(tg2, sim2, s["j"], ov, s["role"])
    m_row = np.where(np.abs(cmd[0] + DELTA) <= 90 + 1e-9, ap.field(sim2)[:, :len(DELTA)].min(axis=0), -1.0)      # only commands of the plane
    d = leave(m_row, m_old, ev["stbd"] if ev else True, keep=why == "step")
    if d is None or abs(d) < 0.5:
        return cmd, None                                    # the row offers nothing better: the command in force stays
    new = (float(np.clip(cmd[0] + d, -90, 90)), cmd[1])
    asked = dict(asked_stbd=bool(ev["stbd"]), asked_size=float(ev["size"]), asked_pS=float(ev["pS"])) if ev else {}       # the step the check replaced
    ev = dict(type="step", guard=why, **asked, pS=np.nan, stbd=bool(d > 0), size=abs(d), du=0.0, role=f["role"], S=f["S"], P=f["P"], okS=f["okS"],
              okP=f["okP"], keepS=f["keepS"], keepP=f["keepP"], mmsi=int(tg[s["j"]][0]), type_j=typ(tg[s["j"]][0]), how="check, " + why)
    return new, read_step(ev, d, sim2, s["j"])


def new_out():
    return dict(acted=0, k_first=-1, side_first=0, step_first=np.nan, pS_first=np.nan, role_first="", n_steps=0, max_dev=0.0, back=0, min_rng=np.inf,
                tm_first=np.nan, mn_first=np.nan, evs=[], guard=0, turn_first=0, taken=[], near_edge=0)


def book(out, k, cmd, s, ev, pt=None):
    """Add one step to the outcome of a run. pt = (distance, time) of an action in the replayed world (world_point): the point of
    the likeness measure. Without it the reading of the plane the policy used is kept (closed loop: the points are not used there)."""
    out["min_rng"] = min(out["min_rng"], s["rng"])
    # The counting rule of every method (baselines/runner.py, stages/scene.py): a change counts as a command when it moves the course
    # by TURN_MIN deg or the speed ratio by DU_MIN from the last counted command. The command is executed either way; a smaller step
    # (e.g. a short turn of the network's plane check) is not booked as a command.
    lc, lu = out.get("last_c", 0.0), out.get("last_u", 1.0)
    counted = ev is not None and (abs(cmd[0] - lc) >= TURN_MIN - 1e-9 or abs(cmd[1] - lu) >= DU_MIN - 1e-9)
    if counted:
        out["last_c"], out["last_u"] = float(cmd[0]), float(cmd[1])
    if counted and ev["type"] == "step":
        sd = (1 if ev["stbd"] else -1) if ev["size"] >= 0.5 else 0
        if not out["acted"]:
            out.update(acted=1, k_first=k, side_first=sd, step_first=ev["size"], pS_first=ev["pS"], role_first=ev["role"],
                       tm_first=s["tm"], mn_first=s["mn"])
        if not out["turn_first"]:
            out["turn_first"] = sd                          # the first change of course (a step may change the speed alone)
        out["n_steps"] += 1
        out["guard"] += "guard" in ev                       # steps set by the plane check
        out["near_edge"] += int(not ev.get("ok", True) and BAND - 0.05 <= ev.get("best_ok", -1.0) < BAND)      # not compliant, though a compliant command came within 0.05 n mile of the band edge
        mn, tm = (s["mn"], s["tm"]) if pt is None else pt
        out["evs"].append([int(k), round(cmd[0], 1), round(float(tm), 2), round(float(mn), 3), int(s["dev"]), round(cmd[1], 3)])   # step: new course offset, time and distance in the replayed world, follow-up, new speed ratio
        if "ok" in ev:                                      # how the command was taken: type of encounter, reading of the plane, compliant?, at the last moment?
            out["taken"].append([ev["role"], ev["how"], int(ev["ok"]), int(ev.get("guard") == "late")])     # last entry: 1 = at the last moment (emergency check)
    elif counted:
        out["back"] += 1
    out["max_dev"] = max(out["max_dev"], abs(cmd[0]))
    out["min_u"] = min(out.get("min_u", 1.0), cmd[1])


def around(D, e, K, X, Y):
    """How the own ship went past the conflict ships of the encounter on one track (its positions X, Y at the steps K).
    wind = {mmsi: [winding angle (deg), closest distance (n mile)]}. The winding angle is the summed change of the bearing of the
    other ship seen from the own ship; its sign is the passing class (which way the two ships went around each other).
    path = length of the track (n mile)."""
    wind = {}
    for m in (e.get("conflict") if isinstance(e.get("conflict"), str) else "").split(","):
        if not m.strip():
            continue
        d = np.array([[o[0][0] - x, o[0][1] - y] for o, x, y in ((D.own(int(float(m)), k), x, y) for k, x, y in zip(K, X, Y)) if o is not None])
        if len(d) >= 2:
            th = np.diff(np.arctan2(d[:, 0], d[:, 1]))
            wind[str(int(float(m)))] = [round(float(np.degrees(((th + np.pi) % (2 * np.pi) - np.pi).sum())), 1),
                                        round(float(np.hypot(d[:, 0], d[:, 1]).min() / NM), 3)]
    return dict(wind=json.dumps(wind), path=float(np.hypot(np.diff(X), np.diff(Y)).sum() / NM) if len(X) > 1 else 0.0)


def run(D, e, pol, rng, detail=False, clock=None):
    """One replay of one encounter: the own ship is steered by the policy, the other ships follow their recorded tracks.
    Returns the outcome (and, with detail, the step-by-step log). clock = a list: the seconds every decision took are added to it."""
    ego, L, psi, U = int(e["ego"]), float(e["L_own"]), np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
    k0, k1 = int(e["k_start"]), int(e["k_end"])
    o = D.own(ego, k0)
    if o is None:
        return None
    (x, y), v = o
    hd, sp = float(np.arctan2(v[0], v[1])), float(np.hypot(*v))
    cmd, out, steps = (0.0, 1.0), new_out(), []
    rel, plant = relations(D, ego, k0), Plant()
    K, X, Y, rot = [], [], [], 0.0                              # the track and the summed turn of the commands (deg)
    for k in range(k0, k1 + 1, STEP):
        K.append(k), X.append(x), Y.append(y)
        own = (np.array([x, y]), np.array([sp * np.sin(hd), sp * np.cos(hd)]))
        ex = cmd                                                    # the order of this step takes effect 30 s later
        t0 = time.perf_counter()
        cmd, s, p_act, p_back, ev = decide(pol, rng, ex, lambda c: ap.cpa(D, ego, k, L, psi, U, ex, c, own=own), own[1], psi,
                                           lambda m: str(D.typ.get(m) or "ship"), rel)
        if clock is not None:
            clock.append(time.perf_counter() - t0)
        book(out, k, cmd, s, ev, world_point(D, ego, k, L, psi, U, ex, own) if ev is not None and ev["type"] == "step" else None)
        rot += abs(cmd[0] - ex[0])
        if detail:
            steps.append(dict(k=k, x=x, y=y, hd=hd, sp=sp, cmd=list(cmd), mn=s["mn"], tm=s["tm"], mp=s["mp"], passed=s["passed"],
                              p_act=p_act, p_back=p_back, ev=ev, n_ships=s["n_ships"], n05=s["n05"], role=s["role"],
                              plane=plane(D, ego, k, L, psi, U, ex, own=own) if detail is True else None))       # detail='light': without the planes
        x, y, hd, sp = plant(x, y, hd, sp, psi, ex, U, L)
    out.update(rot=rot, **around(D, e, K, X, Y))
    return (out, steps) if detail else out


def crew_outcome(D, e, C):
    """The crew's own record on the same encounter (same measures as the agent)."""
    ego, k0, k1 = int(e["ego"]), int(e["k_start"]), int(e["k_end"])
    c = C[(C["date"] == e["date"]) & (C["enc"] == e["enc"]) & (C["k_d"] <= k1)].sort_values("i")
    tn = c[(c["turn"].abs() >= 5) & (c["dpsi"].abs() > c["dp0"].abs() + 1)]            # steps away from the plan
    mr, K, X, Y = np.inf, [], [], []
    for k in range(k0, k1 + 1, STEP):
        o = D.own(ego, k)
        if o is not None:
            K.append(k), X.append(o[0][0]), Y.append(o[0][1])
            tg = D.targets(ego, k, o[0])
            if tg:
                mr = min(mr, min(np.hypot(*x[2]) for x in tg))
    Kp, Xp, Yp, o = [], [], [], D.own(ego, k0)                 # the track if the plan is kept: the passing class the plan leads to
    if o is not None:
        (x, y), v = o
        hd, sp, psi, U, plant = float(np.arctan2(v[0], v[1])), float(np.hypot(*v)), np.radians(e["psi_plan"]), e["U_plan_kn"] * KN, Plant()
        for k in range(k0, k1 + 1, STEP):
            Kp.append(k), Xp.append(x), Yp.append(y)
            x, y, hd, sp = plant(x, y, hd, sp, psi, (0.0, 1.0), U, float(e["L_own"]))
    wind_plan = around(D, e, Kp, Xp, Yp)["wind"]
    # commands and turning effort as every method's are counted (baselines/runner.py, book(), stages/scene.py): inside the run window, a
    # set-point change that moves the course by TURN_MIN deg or the speed ratio by DU_MIN and moves further from the plan is a command;
    # the turning effort sums every change of the set course. (acted, k_first ... keep the opening turns: they define the groups.)
    w = c[(c["k_d"] >= k0) & (c["k_d"] <= k1)]
    size = (w["turn"].abs() >= TURN_MIN - 1e-9) | (w["du"].abs() >= DU_MIN - 1e-9)
    away = (w["dpsi"].abs() > w["dp0"].abs() + 1) | ((w["u"] - 1).abs() > (w["u0"] - 1).abs() + 0.02)
    return dict(acted=int(len(tn) > 0), k_first=(int(tn["k_d"].iloc[0]) if len(tn) else -1), side_first=(int(np.sign(tn["turn"].iloc[0])) if len(tn) else 0),
                step_first=(float(abs(tn["turn"].iloc[0])) if len(tn) else np.nan), n_steps=int((size & away).sum()),
                max_dev=(float(c["dpsi"].abs().max()) if len(c) else 0.0), back=int((c["dpsi"].abs() < c["dp0"].abs() - 1).sum()), min_rng=mr,
                rot=float(w["turn"].abs().sum()), wind_plan=wind_plan, turn_first=(int(np.sign(tn["turn"].iloc[0])) if len(tn) else 0),
                roles=e["roles_json"] if isinstance(e.get("roles_json"), str) else "{}", **around(D, e, K, X, Y))


# ------------------------------------------------------------------ the test set
def groups(W, C, S):
    """The three groups of the test set, each defined inside the window of the run. W = one row per encounter (date, enc, k_start,
    k_end); C = the changes of command of the crews (date, enc, i, k_d, turn, m_old, gain_j); S = the steps (date, enc, k, seg, acted, m,
    tau). Returns three tables (date, enc): A, Nin and the whole of Nout (test_set draws its sample from it).
        left out   an encounter whose command was changed before k_start: its run would not start from the plan
        A          the first change of command inside the window is an opening turn made in the band
        Nin        no change of command up to the end of the window; the plan lies in the predicted band at some step of the window
        Nout       no change of command up to the end of the window; the plan never lies in the band
    An encounter whose first change inside the window is of another kind is in none of the groups."""
    key = ["date", "enc"]
    Cw = C.merge(W, on=key)
    early = Cw.loc[Cw["k_d"] < Cw["k_start"], key].drop_duplicates().assign(early=1)
    first = Cw[(Cw["k_d"] >= Cw["k_start"]) & (Cw["k_d"] <= Cw["k_end"])].sort_values(key + ["i"]).groupby(key).first().reset_index()
    A = first[(first["turn"].abs() >= 5) & (first["m_old"] < TEST_BAND) & (first["gain_j"] > TEST_GAIN)][key]
    S = S.merge(W, on=key)
    S = S[(S["k"] >= S["k_start"]) & (S["k"] <= S["k_end"])].copy()
    S["inb"] = (S["seg"] == 0) & (S["m"] < TEST_BAND * NM) & (S["tau"] > 0)
    g = S.groupby(key).agg(acts=("acted", "sum"), n_in=("inb", "sum")).reset_index()
    g = g.merge(first[key].assign(changed=1), on=key, how="left")                            # a change inside the window, read from the table of changes
    quiet = (g["acts"] == 0) & g["changed"].isna()                                           # (a change dated at k_start has no step of its own)
    Nin, Nout = g[quiet & (g["n_in"] > 0)][key], g[quiet & (g["n_in"] == 0)][key]            # in the band and the crew changed nothing; never in the band
    return [x.merge(early, on=key, how="left").query("early != 1").drop(columns="early") for x in (A, Nin, Nout)]


def test_set(n_none=config.N_NONE, seed=0):
    """The validation encounters of the tests, in the three groups of groups(): A, Nin and n_none encounters of Nout drawn at random.
    The records are analysed in a wider window than the run (from 5 min before the start to 20 min after the end): a change of command
    made after the end of the run does not count here. test_set.kind of configs/method.json takes other encounters for the additional tests:
    'random' (group R: drawn from all validation encounters whose command was not changed before the run) and 'tune' (A and Nin of the fit
    days). EXTEND: steps added to the end of every run once the encounters are drawn, not beyond the day."""
    days = config.days("fit" if TEST_KIND == "tune" else "val")
    E = pd.concat([pd.read_parquet(ROOT / d / "encounters.parquet") for d in days])
    E["date"] = E["date"].astype(str)
    C = pd.read_parquet(OUT / "changes.parquet")           # only the encounters kept by stage 1 are in the tables merged below
    C = C[C["date"].isin(days)]
    S = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "k", "seg", "acted", "m", "tau"])
    A, Nin, Nout = groups(E[["date", "enc", "k_start", "k_end"]], C, S[S["date"].isin(days)])
    G = pd.concat([A.assign(group="A"), Nin.assign(group="Nin"), Nout.sample(n=min(n_none, len(Nout)), random_state=seed).assign(group="Nout")])
    if TEST_KIND == "random":
        key = ["date", "enc"]
        Q = S.loc[S["date"].isin(days), key].drop_duplicates()
        early = C.merge(E[key + ["k_start"]], on=key).query("k_d < k_start")[key].drop_duplicates().assign(early=1)
        Q = Q.merge(early, on=key, how="left").query("early != 1")[key].sort_values(key)
        G = Q.sample(n=min(TEST_N, len(Q)), random_state=seed).assign(group="R")
    elif TEST_KIND == "tune":
        G = G[G["group"] != "Nout"].sort_values(["date", "enc"])
        G = G.sample(n=min(TEST_N, len(G)), random_state=seed)
    E = E.merge(G, on=["date", "enc"])
    if EXTEND:
        E["k_end"] = np.maximum(E["k_end"], np.minimum(E["k_end"] + EXTEND, int(24 * 3600 / DT) - 1))
    return E, C


def replay_day(args):
    day, recs, n_draws, kinds = args
    t0 = time.time()
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    C = pd.read_parquet(OUT / "changes.parquet")
    C = C[C["date"] == day]
    D = ap.Day(day)
    rows = []
    for e in recs:
        base = dict(date=day, enc=int(e["enc"]), group=e["group"], k_start=int(e["k_start"]))
        rows.append(dict(base, who="crew", draw=0, evs="[]", taken="[]", **crew_outcome(D, e, C)))
        for kind in kinds:
            pol = Policy(M, kind)
            for n in range(n_draws):
                r = run(D, e, pol, np.random.default_rng([int(day.replace("-", "")), int(e["enc"]), n]))
                if r is not None:
                    rows.append(dict(base, who=kind, draw=n, **dict(r, evs=json.dumps(r["evs"]), taken=json.dumps(r["taken"]))))
    return day, rows, time.time() - t0


# ------------------------------------------------------------------ one encounter in detail (case figures)
def case_one(args):
    """Crew record, ship tracks and the draws of the given agent versions on one encounter, step by step with the planes."""
    e, c, n_draws, kinds = args
    t0 = time.time()
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    D = ap.Day(e["date"])
    ego, L, psi, U = int(e["ego"]), float(e["L_own"]), np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
    k0, k1 = int(e["k_start"]), int(e["k_end"])
    res = {kind: [run(D, e, Policy(M, kind), np.random.default_rng([int(e["date"].replace("-", "")), int(e["enc"]), n]), detail=True)
                  for n in range(n_draws)] for kind in kinds}             # the same draws as in the replay test
    x0, y0 = D.own(ego, k0)[0]
    ships, crew, rel = {}, [], relations(D, ego, k0)
    for k in range(k0, k1 + 1, STEP):
        o = D.own(ego, k)
        if o is None:
            crew.append(None)
            continue
        cc = c[c["k_d"] <= k]
        cmd = (float(cc["dpsi"].iloc[-1]), float(cc["u"].iloc[-1])) if len(cc) else (0.0, 1.0)
        tg, sim = ap.cpa(D, ego, k, L, psi, U, cmd, [cmd, (0.0, 1.0)])
        s = origin_state(tg, sim, o[1], rel)
        crew.append(dict(k=k, x=round(float(o[0][0] - x0)), y=round(float(o[0][1] - y0)), cmd=[round(cmd[0], 1), round(cmd[1], 2)],
                         mn=round(s["mn"], 3), tm=round(s["tm"], 1), role=s["role"], plane=_b64(plane(D, ego, k, L, psi, U, cmd))))
        for m, src, p, v, _ in tg:
            ships.setdefault(m, dict(mmsi=m, src=src, type=str(D.typ.get(m) or "unknown"), L=_num(D.L.get(m)), pts=[]))
            ships[m]["pts"].append([(k - k0) // STEP, round(float(o[0][0] - x0 + p[0])), round(float(o[0][1] - y0 + p[1])),
                                    round(float(np.degrees(np.arctan2(v[0], v[1]))) % 360), round(float(np.hypot(*v) / KN), 1)])
    item = dict(id=f"{e['date']}#{int(e['enc'])}", group=e["group"], role=_str(e.get("role")), n_band=_num(e.get("n_band")), L=L,
                U_kn=float(e["U_plan_kn"]), psi_deg=float(e["psi_plan"]), own_type=e["own_type"], k0=k0, crew=crew, ships=list(ships.values()),
                crew_changes=[dict(k=int(r.k_d), turn=round(float(r.turn), 1), du=round(float(r.du), 2), m_old=_num(r.m_old), gain=_num(r.gain_j))
                              for r in c.itertuples()])
    for kind, draws in res.items():
        item[kind] = [dict(out={a: _num(b) for a, b in o.items()},
                           steps=[dict(k=s["k"], x=round(s["x"] - x0), y=round(s["y"] - y0), hd=round(float(np.degrees(s["hd"])) % 360, 1),
                                       cmd=[round(s["cmd"][0], 1), s["cmd"][1]], mn=round(s["mn"], 3), tm=round(s["tm"], 1), mp=round(s["mp"], 3),
                                       passed=s["passed"], p_act=round(s["p_act"], 4), p_back=round(s["p_back"], 4), ev=_ev(s["ev"]),
                                       role=s["role"], plane=_b64(s["plane"])) for s in steps]) for o, steps in draws]
    return item, time.time() - t0


def _b64(a):
    """DCPA field as four classes (< 0.1, 0.1-0.3, 0.3-0.5, >= 0.5 n mile), two bits per command."""
    import base64
    c = np.digitize(np.asarray(a, float) / 255.0, [0.1, 0.3, 0.5]).astype(np.uint8)
    c = np.r_[c, np.zeros(-len(c) % 4, np.uint8)].reshape(-1, 4)
    return base64.b64encode((c[:, 0] | c[:, 1] << 2 | c[:, 2] << 4 | c[:, 3] << 6).astype(np.uint8).tobytes()).decode()


def _num(v):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    return round(float(v), 3) if isinstance(v, (float, np.floating)) else int(v) if isinstance(v, (int, np.integer)) else v


def _str(v):
    return None if v is None or v != v else str(v)


def _ev(ev):
    return None if ev is None else {a: (_num(b) if not isinstance(b, (bool, str)) else b) for a, b in ev.items()}
