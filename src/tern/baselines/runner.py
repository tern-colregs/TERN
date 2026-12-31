"""
Other methods on the same test (stage 6): the same encounters, the same ship dynamics, the same ships, the same two worlds.

    kvo        Kuwata, Wolf, Zarzhitsky, Huntsberger (2014). Safe maritime autonomous navigation with COLREGS, using velocity
               obstacles. IEEE J. Oceanic Eng. 39(1), 110-119. The classical geometric method, written here (class KuwataVO).
    zvo        Zhang, Zhao, Wang, Wang (2025), velocity-obstacle primitives              }
    ism        Krasowski, Schaerdinger, Arcak, Althoff (2025), rule predicates           } written in baselines_lit.py
    hbpvo      Yuan et al. (2026), HB-PVO; its response curve fitted on the fit days here }
    hbpvo_pub  the same with the curve its paper gives
    sbmpc      Johansen, Perez, Cristofaro (2016), simulation-based MPC; written in published.py
    keep       never leaves the plan

kvo, from the paper: velocity obstacle of every ship (disc B + (-A)); rule selector: a COLREGS rule applies to a ship when
0 <= t_CPA <= t_max and d_CPA <= d_min under the present velocities; for overtaking, head-on and crossing from the right the
velocities that leave the other ship on the starboard side (set V1) are forbidden; the admissible velocity of least cost
||v_ref - v|| is ordered; a stand-on ship has no rule constraint, only the velocity obstacle. Set here (the paper gives no
values, its boats are 10 m long): disc radius = the safe distance of the pair (d_safe) and d_min = d_conf; t_max_min, also
the horizon of the velocity obstacle (all three in configs/baselines.json); candidates = the grid of the action plane (course +-90 deg by 3 deg, speed 0.2 to 1.2 of the plan speed);
a rule stays in force until its ship has passed (t_CPA < 0); decision every 10 s (the paper: 1 s); v_ref = the plan.

Simulation: all ships move together in steps of 5 s. A controlled ship decides every dec_s seconds from the scene it sees
(the other ships straight on at their observed velocity); its orders take effect through the order delay and the response
model of method.json. A ship that is not controlled follows its recorded track.
Observation (observe()): the same as TERN and the network. Background ships: plane.Day.targets around the ship's own
simulated position at the last track step; other controlled ships: their displacement over the last 120 s. (Before: the ships
collected along the own ship's recorded track, and the true velocity of the other controlled ships.)
"""
import json
import os
import time
from dataclasses import replace
from itertools import combinations

import numpy as np
from scipy.optimize import minimize

from tern import agent
from tern import core as T
from tern.core import plane as ap
from tern import closed_loop as multi
from tern.baselines.published import HBPVO, ISM, SBMPC, TYPE, ZhangVO, r_aug, tcr_of
from tern.config import DT, FIT_END, KN, NM, OBS, OUT, R_SCENE, SIM_DT, STEP, TURN_MIN, USET, DU_MIN, B
from tern.core import DEG, Ship, colregs_role, wrap

# ------------------------------------------------------------------ ships, and what one ship sees
class SimShip:
    """State of one ship. ctrl = None: not controlled (straight on, or replayed from AIS)."""

    def __init__(self, name, x, y, psi, U, L, plan_psi=None, plan_U=None, special=False, replay=None):
        self.name, self.special = str(name), bool(special)
        self.L = None if L is None else float(L)
        self.x, self.y, self.psi, self.U = float(x), float(y), float(psi), float(U)
        self.x0, self.y0 = self.x, self.y                       # start of the own plan line (each ship's line runs through its own start)
        self.plan_psi = float(psi if plan_psi is None else plan_psi)
        self.plan_U = float(U if plan_U is None else plan_U)
        self.orders = [(-1e9, self.plan_psi, self.plan_U)]      # (order time, course, speed)
        self.replay = replay                                    # dict(t, x, y, vx, vy): replay of the AIS track
        self.ctrl = None
        self.roles = {}                                         # other ship -> own role towards it (fixed at first sight)

    @property
    def v(self):
        return np.array([self.U * np.sin(self.psi), self.U * np.cos(self.psi)])

    def order(self, t, psi, U):
        last = self.orders[-1]
        if abs(wrap(psi - last[1])) > 0.2 * DEG or abs(U - last[2]) > 0.01:
            self.orders.append((float(t), float(psi), float(U)))
            return True
        return False

    def command(self, t, delay):
        """Command in force (the old order is executed during the order delay)."""
        cur = self.orders[0]
        for o in self.orders:
            if o[0] + delay <= t + 1e-9:
                cur = o
        return cur[1], cur[2]

    def last_order(self):
        return self.orders[-1][1], self.orders[-1][2]

    def obs_v(self, t, window_s):
        """Velocity as other ships observe it. A replayed ship: the mean of its AIS velocities over (t - window_s, t]
        (the same backward mean as the analysis, analyze.json target_vel_window_s); otherwise the true velocity."""
        r = self.replay
        if r is None or window_s <= 0:
            return self.v
        tt = np.asarray(r["t"], float)
        sel = (tt > t - window_s - 1e-6) & (tt <= t + 1e-6)
        if not sel.any():
            return self.v
        return np.array([float(np.mean(np.asarray(r["vx"])[sel])), float(np.mean(np.asarray(r["vy"])[sel]))])


def simulated(P):
    """The response the simulated ship really has (configs/method.json, plant), from the response P the planners predict with."""
    q = agent.PLANT
    return replace(P, Tn=P.Tn * q["lag"], tau=P.tau * q["lag"], kR=P.kR / q["rate"], delay=float(q["delay_s"]))


def step_ship(s, t, dt, P):
    """One integration step of the response model (the same as core.simulate); a replayed ship moves along its record."""
    if s.replay is not None:
        r = s.replay
        s.x, s.y = float(np.interp(t + dt, r["t"], r["x"])), float(np.interp(t + dt, r["t"], r["y"]))
        vx, vy = float(np.interp(t + dt, r["t"], r["vx"])), float(np.interp(t + dt, r["t"], r["vy"]))
        s.U, s.psi = float(np.hypot(vx, vy)), float(np.arctan2(vx, vy))
        return
    pc, uc = s.command(t, P.delay)
    vx, vy = s.U * np.sin(s.psi), s.U * np.cos(s.psi)
    Uu = max(s.U, 0.3)
    Tp = max(P.Tn * P.L / Uu, 1.0)
    rmax = Uu / (P.kR * P.L)
    e = float(wrap(pc - s.psi))
    st = np.sign(e) * min(abs(e) * (1 - np.exp(-dt / Tp)), rmax * dt)
    cx, cy = agent.DRIFT if s.ctrl is not None else (0.0, 0.0)      # a recorded velocity is over the ground: it holds the current already
    s.x += dt * (vx + cx)
    s.y += dt * (vy + cy)
    s.psi = float(wrap(s.psi + st))
    s.U = max(0.0, s.U + (uc - s.U) * (1 - np.exp(-dt / (P.tau * P.L))))


def _course_speed(v):
    return float(np.arctan2(v[0], v[1])), float(np.hypot(*v))


def safe_spec(name):
    """The rule of the safe distance of one planner: its own (configs/baselines.json, d_safe in its block), else the shared one."""
    return (B.get({"hbpvo_pub": "hbpvo"}.get(name, name)) or {}).get("d_safe") or B["d_safe"]


class Ctx:
    """What one ship sees at one decision instant: sc = the scene (plan, and every other ship within the radius with its relative
    position, observed velocity, length, role, safe distance, relevance distance), init = the own state, P = the response model.
    A ship gets its role when it first comes within the scene radius; the role is kept (Rule 13(d) in spirit)."""

    def __init__(self, own, others, t, P, radius):
        self.own, self.t, self.P = own, t, P
        window = OBS * DT
        me = Ship("own", np.array([own.x, own.y]), *_course_speed(own.obs_v(t, window)))
        for o in others:
            if t < getattr(o, "t0", 0.0) - 1e-6:
                continue                                     # not in the scene yet (its record starts later)
            if o.name not in own.roles and np.hypot(o.x - own.x, o.y - own.y) < radius:
                own.roles[o.name] = colregs_role(me, Ship(o.name, np.array([o.x, o.y]), *_course_speed(o.obs_v(t, window))))
        tg = []
        for o in others:
            p, v = np.array([o.x, o.y]), o.obs_v(t, window)
            if t < getattr(o, "t0", 0.0) - 1e-6 or np.hypot(*(p - [own.x, own.y])) >= radius or o.name not in own.roles:
                continue
            tg.append(T.Target(o.name, p - np.array([own.x, own.y]), v, o.L or 0.0, own.roles[o.name], o.special,
                               T.d_safe_m(safe_spec(getattr(own.ctrl, "name", "")), P.L, o.L or 0.0), B["d_conf_nm"] * NM))
        self.sc = T.Scene(own.plan_U, own.plan_psi, tg, own.special)
        psiA, UA = own.command(t, P.delay)
        self.init = T.Init(0.0, 0.0, 0.0, own.psi, own.U, psiA, UA)


class Seen:
    """Another ship as a controlled ship observes it: the same observation as TERN and the network (agent.run, worlds.run)."""

    def __init__(self, name, x, y, v, L):
        self.name, self.x, self.y, self.special, self.t0 = str(name), float(x), float(y), False, 0.0
        self.L = None if L is None or L != L else float(L)
        self._v = np.asarray(v, float)

    def obs_v(self, t, window_s):
        return self._v


def observe(D, s, ctrl, ids, i, t, k0, x0, y0, cache):
    """What the controlled ship s sees at the simulation step i (time t), with the observation of TERN and the network:
    background ships  D.targets around the ship's own simulated position at the last track step k <= t (positions and velocities of
                      plane.Day: the same as agent.run and worlds.run read; in TERN_OBS=causal mode the causal velocities);
    controlled ships  their simulated position, and as velocity their displacement over the last OBS steps (120 s), the first 120 s
                      completed by the plan velocity before the start (worlds.start: the history of a ship holds its plan before the start).
    cache: {(mmsi, k): background ships at step k} for the run (several decisions of 5 s fall on one track step of 10 s)."""
    k = k0 + int(np.floor(t / DT + 1e-9))
    key = (s.mmsi, k)
    if key not in cache:
        op = np.array([x0 + s.x, y0 + s.y])
        cache[key] = [(m, op + p, v) for m, _, p, v, _ in D.targets(s.mmsi, k, op) if int(m) not in ids]
    out = [Seen(m, pa[0] - x0, pa[1] - y0, v, D.L.get(m)) for m, pa, v in cache[key]]
    n = int(round(OBS * DT / SIM_DT))
    for q in ctrl:
        if q is s:
            continue
        j = i - n
        p_old = np.array(q.hist[j]) if j >= 0 else np.array([q.x0, q.y0]) + q.v_plan * (j * SIM_DT)
        out.append(Seen(q.name, q.x, q.y, (np.array([q.x, q.y]) - p_old) / (OBS * DT), q.L))
    return out


# ------------------------------------------------------------------ methods
GIVE = ("HEADON", "CROSS_GIVEWAY", "OVERTAKING")


class KuwataVO:
    """COLREGS velocity obstacles (Kuwata et al. 2014); see the head of this file for what is from the paper."""
    name, dec_s = "kvo", 10.0

    def __init__(self):
        self.t_max, self.active = float(B["kvo"]["t_max_min"]) * 60, set()

    def decide(self, ctx):
        o, tg = ctx.own, ctx.sc.tg
        if not tg:
            return dict(cmd=(o.plan_psi, o.plan_U))
        P0, V, r = np.array([t.p0 for t in tg]), np.array([t.v for t in tg]), np.array([t.d for t in tg])

        def cpa(v):                                          # v: (n, 2) own velocities -> t_CPA, d_CPA, side; each (ships, n)
            wx, wy = V[:, None, 0] - v[None, :, 0], V[:, None, 1] - v[None, :, 1]
            ww = wx * wx + wy * wy
            tc = np.where(ww > 1e-9, -(P0[:, None, 0] * wx + P0[:, None, 1] * wy) / np.maximum(ww, 1e-9), 0.0)
            return tc, np.hypot(P0[:, None, 0] + wx * tc, P0[:, None, 1] + wy * tc), P0[:, None, 0] * wy - P0[:, None, 1] * wx
        tc, dc, _ = cpa(o.v[None])
        for k, t in enumerate(tg):                           # rule selector (pre-collision check), kept until the ship has passed
            if 0 <= tc[k, 0] <= self.t_max and dc[k, 0] <= t.dc and t.role in GIVE:
                self.active.add(t.name)
            elif tc[k, 0] < 0:
                self.active.discard(t.name)
        psi = o.plan_psi + np.radians(np.repeat(agent.PS, len(agent.US)))
        U = np.tile(agent.US, len(agent.PS)) * o.plan_U
        cand = np.c_[U * np.sin(psi), U * np.cos(psi)]
        tc, dc, side = cpa(cand)
        ahead = (tc > 0) & (tc <= self.t_max)
        vo = (ahead & (dc < r[:, None])) | (np.hypot(*P0.T) < r)[:, None]
        act = np.array([t.name in self.active for t in tg])
        bad = vo.any(axis=0) | ((tc > 0) & (side < 0) & act[:, None]).any(axis=0)       # V1: the other ship left on the starboard side
        if bad.all():
            return dict(cmd=None)                            # no admissible velocity: the present order stays
        vref = np.array([o.plan_U * np.sin(o.plan_psi), o.plan_U * np.cos(o.plan_psi)])
        i = int(np.argmin(np.where(bad, np.inf, np.hypot(*(cand - vref).T))))
        return dict(cmd=(float(psi[i]), float(U[i])))


class Keep:
    name, dec_s = "keep", 10.0

    def decide(self, ctx):
        return dict(cmd=None)


def hb_settings():
    return dict(B["hbpvo"], speeds=USET.tolist())


def hb_curve(cache={}):
    """The response curve of HB-PVO fitted on the fit days (stage compare, step curve): {type: (alpha, beta)}."""
    if "curve" not in cache:
        f = OUT / "hbpvo_curve.json"
        if not f.exists():
            raise SystemExit("hbpvo needs its response curve: run  tern evaluate --only curve  first (or list hbpvo_pub, which uses the published curve)")
        cache["curve"] = json.loads(f.read_text(encoding="utf-8"))["curve"]
    return cache["curve"]


DEC_S = os.environ.get("TERN_DEC_S")                     # sensitivity check: every published planner decides every DEC_S
                                                            # seconds instead of its own period (TERN's 30 s: no order is waiting in the delay)


def policy(name):
    """A new controller: every controlled ship has its own. With TERN_DEC_S set, its decision period is that value; dec_s is read
    by the planners at run time (scheduling; ISM: distance sailed per decision; ZVO: sea-state term, zero here), so it stays consistent."""
    if name == "zvo":
        c = ZhangVO(B["zvo"], B["min_len_m"], R_SCENE)
    elif name == "ism":
        c = ISM(B["ism"], B["min_len_m"])
    elif name in ("hbpvo", "hbpvo_pub"):
        c = HBPVO(hb_settings(), curve=hb_curve() if name == "hbpvo" else None)
    elif name == "sbmpc":
        c = SBMPC(B["sbmpc"])
    else:
        c = {"kvo": KuwataVO, "keep": Keep}[name]()
    if DEC_S:
        c.dec_s = float(DEC_S)
    return c


def settings(name):
    """Everything the runs of one method depend on (stage compare keeps the runs of a method whose settings have not changed)."""
    own = {"hbpvo_pub": "hbpvo"}.get(name, name)
    s = dict(shared={k: B[k] for k in ("d_conf_nm", "d_safe", "min_len_m")}, own=B.get(own))
    if DEC_S:
        s["dec_s_override"] = float(DEC_S)
    if name == "hbpvo":
        s["curve"] = hb_curve()
    return json.loads(json.dumps(s))


# ------------------------------------------------------------------ HB-PVO: the response curve of the crews of this study
def hb_samples_day(args):
    """Risk TCR at the first action of every encounter of one fit day (the 'critical risk' of the HB-PVO paper, its Eq. 4).
    First action = the first change of course of TURN_MIN or more; it is read at its decision instant with the command in force
    before it. The paper reads pairs of ships; here the other ship of the pair is the limiting ship of the change (the approaching
    ship that comes closest if the command is kept), and the type of encounter is the role of the own ship towards it at this
    instant. Returns one row per encounter whose first action has such a ship in the scene."""
    day, rows = args
    t0, D, c, out = time.time(), ap.Day(day), hb_settings(), []
    E = ap.encounters(day).set_index("enc")
    for r in rows:
        if r["enc"] not in E.index or r["mmsi"] != r["mmsi"]:
            continue
        e, o = E.loc[r["enc"]], D.own(int(r["ego"]), int(r["k_d"]))
        if o is None:
            continue
        op, ov = o
        me = Ship("own", np.zeros(2), float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov)))
        for m, _, p, v, _ in D.targets(int(r["ego"]), int(r["k_d"]), op):
            if m != int(r["mmsi"]):
                continue
            role = colregs_role(me, Ship(str(m), np.asarray(p, float), float(np.arctan2(v[0], v[1])), float(np.hypot(*v))))
            L_t = D.L.get(m)
            R = r_aug(T.d_safe_m(safe_spec("hbpvo"), float(e["L_own"]), 0.0 if L_t is None or L_t != L_t else float(L_t)), c)
            x = tcr_of(p, v, R, TYPE[role], np.radians(e["psi_plan"]), r["u0"] * e["U_plan_kn"] * KN, c)
            out.append(dict(date=day, enc=int(r["enc"]), tcr=x, role=role, kind=TYPE[role]))
    return day, out, time.time() - t0


def hb_curves(S, min_n):
    """The response curve of every type of encounter from the samples S of hb_samples_day (columns role, kind, tcr). Only the
    encounters with the own ship giving way are read (the paper fits the curve to the give-way ship). A type with fewer than min_n
    first actions takes the curve of all types. Returns (curve by type, curve of all types, number of first actions by type)."""
    S = S[S["role"].isin(GIVE)]
    every = hb_fit(S["tcr"])
    n = {k: int((S["kind"] == k).sum()) for k in ("head-on", "crossing", "overtaking")}
    return {k: hb_fit(S.loc[S["kind"] == k, "tcr"]) if n[k] >= min_n else every for k in n}, every, n


def first_actions(C):
    """The first change of course of TURN_MIN or more of every encounter of the fit days."""
    C = C[(C["date"] <= FIT_END) & (C["turn"].abs() >= TURN_MIN)].sort_values(["date", "enc", "i"])
    return C.groupby(["date", "enc"], as_index=False).first()[["date", "enc", "ego", "k_d", "u0", "mmsi"]]


def hb_fit(x):
    """(alpha, beta) of Eq. 6 by maximum likelihood: the values x are taken as draws of a logistic distribution with location beta
    and scale 1 / alpha. The scale is not taken below 0.005 (alpha at most 200)."""
    x = np.asarray(x, float)
    nll = lambda q: float(np.sum((x - q[0]) / q[1] + np.log(q[1]) + 2 * np.logaddexp(0.0, -(x - q[0]) / q[1])))
    r = minimize(nll, [float(np.median(x)), max(float(np.std(x)) * np.sqrt(3) / np.pi, 0.02)], method="L-BFGS-B", bounds=[(-1.0, 2.0), (0.005, 2.0)])
    return [round(1.0 / float(r.x[1]), 3), round(float(r.x[0]), 4)]


def recorded(D, e):
    """Recorded tracks of the ships of the encounter, from 120 s before its start: {mmsi: dict(t, x, y, vx, vy)}, relative to the start."""
    ego, k0, k1 = int(e["ego"]), int(e["k_start"]), int(e["k_end"])
    x0, y0 = D.own(ego, k0)[0]
    T = {}
    for k in range(k0 - ap.OBS, k1 + 1):
        o = D.own(ego, k)
        if o is None:
            continue
        for m, src, p, v, _ in D.targets(ego, k, o[0]):
            r = T.setdefault(m, dict(t=[], x=[], y=[], vx=[], vy=[]))
            r["t"].append((k - k0) * DT), r["x"].append(o[0][0] + p[0] - x0), r["y"].append(o[0][1] + p[1] - y0), r["vx"].append(v[0]), r["vy"].append(v[1])
    return {m: {c: np.asarray(v, float) for c, v in r.items()} for m, r in T.items() if len(r["t"]) >= 2 and r["t"][-1] > 0}, (x0, y0)


def ship(name, x, y, v, L, plan_v=None, replay=None, ctrl=None):
    pv = v if plan_v is None else plan_v
    L = float(L) if L is not None and L == L else None      # length unknown
    s = SimShip(str(name), x, y, float(np.arctan2(v[0], v[1])), float(np.hypot(*v)), L, float(np.arctan2(pv[0], pv[1])), float(np.hypot(*pv)), False, replay)
    s.ctrl, s.P, s.P_sim = ctrl, ap.params(L or 0.0), simulated(ap.params(L or 0.0))                 # the response model of method.json; unknown length: the smallest
    s.t0 = max(0.0, float(replay["t"][0])) if replay is not None else 0.0
    s.every = max(1, int(round(float(ctrl.dec_s) / SIM_DT))) if ctrl is not None else 1
    return s


def run(D, e, method, world, detail=False, clock=None):
    """One run of one encounter with one method. Returns the own ship's outcome (agent.py format) and, in the world 'multi',
    the closest distance of every pair of controlled ships. clock = a list: the seconds every decision of the own ship took are added to it."""
    ego, k0, k1 = int(e["ego"]), int(e["k_start"]), int(e["k_end"])
    T, (x0, y0) = recorded(D, e)
    v0 = D.own(ego, k0)[1]
    psi_p, U_p = np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
    own = ship("own", 0.0, 0.0, v0, float(e["L_own"]), np.array([U_p * np.sin(psi_p), U_p * np.cos(psi_p)]), None, policy(method))
    own.mmsi = ego
    ships, ctrl = [own], [own]
    A = multi.start(D, e) if world == "multi" else []
    for a in A[1:]:                                          # the other ships that run the method too (same choice and order as multi.py)
        s = ship(a["mmsi"], a["x"] - x0, a["y"] - y0, np.array([a["sp"] * np.sin(a["hd"]), a["sp"] * np.cos(a["hd"])]), a["L"],
                 np.array([a["U"] * np.sin(a["psi"]), a["U"] * np.cos(a["psi"])]), None, policy(method))
        s.mmsi = int(a["mmsi"])
        ships.append(s), ctrl.append(s)
        T.pop(a["mmsi"], None)
    for m, r in T.items():
        i = int(np.searchsorted(r["t"], 0.0))
        i = min(i, len(r["t"]) - 1)
        ships.append(ship(m, r["x"][i], r["y"][i], np.array([r["vx"][i], r["vy"][i]]), D.L.get(m), None, r))
    dt, radius = SIM_DT, R_SCENE
    ids, seen_cache = {int(s.mmsi) for s in ctrl}, {}
    for s in ctrl:                                           # what the others observe of a controlled ship: its positions (observe())
        s.hist, s.v_plan = [], np.array([s.plan_U * np.sin(s.plan_psi), s.plan_U * np.cos(s.plan_psi)])
    n30 = int(round(STEP * DT / dt))
    pair = {(i, j): np.inf for i, j in combinations(range(len(ctrl)), 2)}
    out, last = agent.new_out(), (0.0, 1.0)
    K, X, Y, rot, prev_c = [], [], [], 0.0, 0.0             # the own track every 30 s and the summed turn of the ordered course (deg)
    out.pop("guard")                                         # the plane check belongs to the agent
    for i in range(int(round((k1 - k0) * DT / dt)) + 1):
        t = i * dt
        for s in ctrl:
            s.hist.append((s.x, s.y))                        # position at step i, before anybody moves
        for s in ctrl:
            if i % s.every == 0:
                t0 = time.perf_counter()
                o = s.ctrl.decide(Ctx(s, observe(D, s, ctrl, ids, i, t, k0, x0, y0, seen_cache), t, s.P, radius))
                if clock is not None and s is own:
                    clock.append(time.perf_counter() - t0)
                if o.get("cmd") is not None:
                    s.order(t, *o["cmd"])
        seen = [q for q in ships[1:] if t >= q.t0]
        if seen:
            out["min_rng"] = min(out["min_rng"], min(float(np.hypot(q.x - own.x, q.y - own.y)) for q in seen))
        for (a, b) in pair:
            pair[(a, b)] = min(pair[(a, b)], float(np.hypot(ctrl[a].x - ctrl[b].x, ctrl[a].y - ctrl[b].y)))
        if i % n30 == 0:                                     # every 30 s: has the own ship's order changed by a step?
            K.append(k0 + int(round(t / DT))), X.append(x0 + own.x), Y.append(y0 + own.y)
            if detail:                                       # the own track, for the case figures
                out.setdefault("track", []).append([round(own.x), round(own.y), round(float(np.degrees(own.psi)) % 360, 1)])
            pc, uc = own.last_order()
            cmd = (float(np.degrees(wrap(pc - own.plan_psi))), float(uc / max(own.plan_U, 1e-6)))
            rot += abs(cmd[0] - prev_c)                      # turning effort: every change of the ordered course at the 30 s steps (as agent.run)
            prev_c = cmd[0]
            if abs(cmd[0] - last[0]) >= 5 - 1e-9 or abs(cmd[1] - last[1]) >= DU_MIN - 1e-9:      # tolerance: 1.0 - 0.9 is 0.0999... in floating point
                k = k0 + int(round(t / DT))
                if not out["turn_first"] and abs(cmd[0] - last[0]) >= 5 and abs(cmd[0]) > abs(last[0]) + 1:
                    out["turn_first"] = int(np.sign(cmd[0] - last[0]))     # first change of course away from the plan
                away = abs(cmd[0]) > abs(last[0]) + 1 or abs(cmd[1] - 1) > abs(last[1] - 1) + 0.02
                if away:
                    tm = mn = np.nan
                    if world == "replay":                    # where the action lies in the replayed world: read as for the crews and the agent
                        mn, tm = agent.world_point(D, ego, k, own.L, own.plan_psi, own.plan_U, last, (np.array([x0 + own.x, y0 + own.y]), own.v))
                    if not out["acted"]:
                        out.update(acted=1, k_first=k, side_first=int(np.sign(cmd[0] - last[0])) or 0, step_first=abs(cmd[0] - last[0]), tm_first=tm, mn_first=mn)
                    out["n_steps"] += 1
                    out["evs"].append([k, round(cmd[0], 1), round(float(tm), 2), round(float(mn), 3), int(abs(last[0]) >= 5 - 1e-9 or abs(last[1] - 1) >= DU_MIN - 1e-9), round(cmd[1], 3)])
                else:
                    out["back"] += 1
                last = cmd
            out["max_dev"] = max(out["max_dev"], abs(cmd[0]))
            out["min_u"] = min(out.get("min_u", 1.0), cmd[1])
        for s in ships:
            if s.replay is not None and t + dt > s.replay["t"][-1]:
                s.replay, s.plan_psi, s.plan_U, s.orders = None, s.psi, s.U, [(-1e9, s.psi, s.U)]      # end of its record: straight on
            step_ship(s, t, dt, s.P_sim)
    if world == "replay":
        out.update(rot=rot, **agent.around(D, e, K, X, Y))
    return out, pair, ctrl


def day_runs(args):
    day, recs, methods, world = args
    t0 = time.time()
    D = ap.Day(day)
    rows, prow = [], []
    for e in recs:
        base = dict(date=day, enc=int(e["enc"]), group=e["group"])
        for m in methods:
            try:
                out, pair, ctrl = run(D, e, m, world)
            except Exception as x:                           # a method that fails on one encounter is reported, not hidden
                rows.append(dict(base, who=m, draw=0, world=world, error=repr(x)[:200]))
                continue
            oth = [any(abs(np.degrees(wrap(o[1] - s.plan_psi))) >= 5 - 1e-9 or abs(o[2] / max(s.plan_U, 1e-6) - 1) >= DU_MIN - 1e-9 for o in s.orders[1:]) for s in ctrl[1:]]
            rows.append(dict(base, who=m, draw=0, world=world, n_agents=len(ctrl), n_other_acted=int(sum(oth)), error="",
                             **dict(out, evs=json.dumps(out["evs"]), taken=json.dumps(out["taken"]))))
            for (i, j), d in pair.items():
                prow.append(dict(base, who=m, draw=0, world="M", n_agents=len(ctrl), i=i, j=j, own_pair=(i == 0), d=d,
                                 acted_i=int(out["acted"]) if i == 0 else int(oth[i - 1]), acted_j=int(oth[j - 1])))
    return day, rows, prow, time.time() - t0
