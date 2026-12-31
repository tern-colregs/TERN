"""Replay the scenes ranked by tern.stages.cases (step candidates), keep the first ones that pass the checks below, and write
everything the appendix figures need: tracks, commands, distances, the step-by-step record of every decision, and the action
plane at every command.

    The stage figures runs it (step cases) on the six encounters of the appendix of the paper (tern.stages.cases.CASES); the scenes
    are first ranked by tern.stages.cases (step candidates).

What is replayed, per scene: TERN and the network five runs each (the seeds of the test), COLREGs-VO, VO primitives, Rule
predicates and HB-PVO one run each, the kept plan, and the recorded tracks of the crews. Kind 'multi': the closed loop, every
controlled ship steered by the same method (world M of the test). Kinds 'own' (several ships) and 'two' (two ships): the own
ship steered, the other ships on their records (the replay test). The models and the seeds are those of the test; the closest distances and the commands of every run
are compared with the result tables, and every difference is written to the log.

TERN and the network are replayed by a copy of the loop of the test (worlds.run, agent.run) that also notes, for EVERY
controlled ship and every 30 s step: the state read from the plane, the two probabilities, the random numbers drawn, the
command before and after, and what was done. At every command and every return the whole plane is kept: the smallest closest
distance over all ships and the compliance of every command (course offset -90..90 deg by 1 deg, speed 0.2..1.2 by 0.05; the
course row and the speed column the agent reads are cells of this grid).

What the tables cannot show is read from the replays.
  First every scene of the list is replayed with the kept plan only (quick). A scene is dropped if
    conflict  the kept plan does not bring the conflict pair inside the band when it is measured as below, or
    alone     (two) a third ship comes within NEAR n mile of the track of the kept plan, or
    several   (own) no second ship comes within NEAR n mile of the track of the kept plan.
  after = minutes of the window that are left after the closest approach of the kept plan. The window of most encounters ends
  at that closest approach; a scene with END_MIN min or more left shows the ships passing and, often, the return to the plan.
  Then the scenes are replayed in full, in this order of preference, until N_PICK of the kind are kept:
    1. after >= END_MIN, in the order of the rank, at most QUOTA per family of encounter (head-on; crossing, give-way;
       crossing, stand-on; overtaking and being overtaken, at most TWIN of one of the two)
    2. the other scenes, in the order of the rank, same quota       3. and 4. the same two without the quota
  A scene replayed in full is skipped if
    clear     in one of the five runs of TERN a controlled ship comes inside the band of any ship, measured between the 30 s
              steps as well, unless the same two ships are inside the band on the record too
    contrast  fewer than MIN_OTHERS other methods show a defect when every method is measured in this same way
    same      one of its runs is not the run of the result tables (COLREGs-VO picks the admissible velocity of least cost; where
              two of them cost the same, the choice can differ from one computer to the next)

Writes results/<run>/showcase/ :
  package/data/scenes.csv               one row per scene                                   } the folder package/ is what is
  package/data/<case>/                  meta.json, ships.csv, tracks.csv, distances.csv,    } sent to others: it names the
                                        summary.csv, trace.csv, decisions.csv, planes.npz   } ships S1, S2, ... (steered) and
                                                                                            } R1, R2, ... (on their record)
                                                                                            } and holds no MMSI
  picks.json                            the scenes picked and why the others were skipped
  mmsi_key.csv                          which ship is which (kept out of the package)
  export.log
"""
import json
import pickle
import sys
import time
import traceback
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "2026-11-24d"


class ARGS:                                                   # settings of a call of main() (filled in by the stage figures)
    run, n, limit, only, ids, picks = None, 12, 200, None, [], None


import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402

from tern import agent
from tern.baselines import runner as bl
from tern.core import plane as ap
from tern import closed_loop as worlds      # noqa: E402
from tern.agent import Policy, advance, book, decide, new_out      # noqa: E402
from tern.config import BAND, DT, DU_MIN, KN, MAIN, NM, OUT, R_SCENE, STEP, USET      # noqa: E402
from tern.core import wrap                                # noqa: E402

BASE = Path(OUT) / "showcase"
PACK = BASE / "package"
END_MIN, NEAR, MIN_OTHERS = 3.0, 1.0, 2
BIG_OFF, MANY_CMD, LOW_U = 45.0, 4, 0.5                      # the defects of tern.stages.cases
QUOTA, TWIN = 3, 2
T30 = STEP * DT                                              # s between two decisions
PSI, US = np.arange(-90.0, 91.0, 1.0), np.asarray(USET, float)      # the grid of the planes that are kept
GRID = [(float(p), float(u)) for u in US for p in PSI]
RUNS = [("agent", n) for n in range(5)] + [("net", n) for n in range(5)] + [("crew", 0), ("kvo", 0), ("sbmpc", 0), ("zvo", 0), ("ism", 0), ("hbpvo", 0), ("keep", 0)]
NAME = dict(agent="TERN", net="Network", crew="Crews (recorded)", kvo="COLREGs-VO", zvo="VO primitives", ism="Rule predicates", hbpvo="HB-PVO", sbmpc="SB-MPC", keep="Plan kept")
FAMILY = dict(HEADON="head-on", CROSS_GIVEWAY="give-way", CROSS_STANDON="stand-on", OVERTAKING="overtaking", OVERTAKEN="overtaking")
KINDS = dict(multi="M", own="O", two="T")                    # kind of scene -> first letter of the case
TYPE = dict(HEADON="head-on", CROSS_GIVEWAY="crossing, give-way", CROSS_STANDON="crossing, stand-on", OVERTAKING="overtaking",
            OVERTAKEN="being overtaken")
LEAD = dict(HEADON="Head-on encounter", CROSS_GIVEWAY="Crossing encounter in which the own ship gives way",
            CROSS_STANDON="Crossing encounter in which the own ship stands on", OVERTAKING="Overtaking encounter in which the own ship overtakes",
            OVERTAKEN="Overtaking encounter in which the own ship is overtaken")
LEVELS = {"level, compliant": 1, "band, compliant": 2, "speed, level, compliant": 3, "speed, band, compliant": 4, "level": 5, "band": 6, "speed, level": 7, "speed, band": 8}

_step = bl.step_ship


def _rec(s, t, dt, P):
    """The other methods return no tracks: note state and order of every controlled ship every 30 s (nothing else changes)."""
    if s.ctrl is not None and abs(t / T30 - round(t / T30)) < 1e-6:
        s.__dict__.setdefault("trk", []).append((s.x, s.y, s.psi, s.U) + s.last_order())
    return _step(s, t, dt, P)


bl.step_ship = _rec


class Tape:
    """A random generator that notes the numbers it hands out: the draws of the agent are part of its record."""

    def __init__(self, g):
        self.g, self.log = g, []

    def random(self, *a, **k):
        v = self.g.random(*a, **k)
        self.log.append(float(v))
        return v

    def __getattr__(self, name):
        return getattr(self.g, name)


# ---------------------------------------------------------------- the runs
def plane_at(look, ex, s, role):
    """The whole plane as the ship reads it at this step: clearance of every command (n mile) and its compliance."""
    tg, sim = look(GRID)
    if sim is None:
        return None
    f = (ap.field(sim).min(axis=0) / NM).reshape(len(US), len(PSI))
    d = np.tile(PSI, len(US)) - ex[0]
    ok = ap.comply_cmd(role, sim["lab"][s["j"]], d) if s["j"] >= 0 else np.ones(len(GRID), bool)
    return f.astype(np.float32), np.asarray(ok, bool).reshape(len(US), len(PSI))


def note(a, n, ex, s, p_act, p_back, ev, draws, look, planes):
    """One step of one controlled ship: the row of the record, and the event if the command changed or a draw came up."""
    cmd, has = a["cmd"], s["j"] >= 0
    ua, ub = s.get("r_H", np.nan), s.get("r_B", np.nan)      # the two draws of the step, as decide made them (nan: not drawn)
    a["rec"].append((a["x"], a["y"], np.degrees(a["hd"]) % 360, a["sp"] / KN, ex[0], ex[1], cmd[0], cmd[1], s["mn"], s["tm"], s["mp"], s["passed"], p_act, ua, p_back, ub,
                     s.get("mmsi", -1) if has else -1, s["role"], s["n_ships"]))
    kind, branch = None, s.get("branch", 4)                  # which test of the step held: 1 ordinary avoidance, 2 emergency check, 3 return request
    if ev is not None:
        kind = "command" if ev["type"] == "step" else "return"
    elif branch in (1, 2):
        kind = "held"                                        # the test said act, the plane offered nothing better than the command in force
    elif branch == 3:
        kind = "refused"                                     # the draw said return, the return would end inside the band
    if kind is None:
        return
    e = dict(n=n, kind=kind, branch=int(branch), role=s["role"], lim=s.get("mmsi", -1) if has else -1, mn=s["mn"], tm=s["tm"], mp=s["mp"], passed=int(s["passed"]), p_act=p_act, u_act=ua, p_back=p_back, u_back=ub,
             c0=ex[0], u0=ex[1], c1=cmd[0], u1=cmd[1], plane=-1)
    if ev is not None and ev["type"] == "step":
        how = ev["how"].replace("check, ", "")                # 'net': the network has no levels
        e.update(role=ev["role"], how=ev["how"], level=LEVELS.get(how, 9 if "largest" in how else np.nan), D=ev.get("D", np.nan), ok=bool(ev.get("ok", True)),
                 urgent=ev.get("guard") == "late", S_band=ev.get("S_band", np.nan), P_band=ev.get("P_band", np.nan), t_cpa=ev.get("t_cpa", np.nan))
    if planes and kind in ("command", "return"):
        p = plane_at(look, ex, s, e["role"])
        if p is not None:
            e["plane"], e["reach"] = len(a["planes"]), float(p[0][int(np.argmin(np.abs(US - cmd[1]))), int(np.argmin(np.abs(PSI - cmd[0])))])
            a["planes"].append(p)
    a["evs"].append(e)


def run_multi(D, e, pol, seed, world="M", planes=True):
    """worlds.run with the record of every controlled ship. world '0': nobody decides (the kept plan)."""
    A = worlds.start(D, e)
    k0, k1, day = int(e["k_start"]), int(e["k_end"]), int(e["date"].replace("-", ""))
    ids = {a["mmsi"] for a in A}
    for a in A:
        a["rng"] = Tape(np.random.default_rng([day, int(e["enc"]), seed] + ([] if a["own"] else [a["mmsi"]])))
        a.update(rec=[], evs=[], planes=[])
    pair = {(i, j): np.inf for i, j in combinations(range(len(A)), 2)}
    typ, H = (lambda m: str(D.typ.get(m) or "ship")), worlds.HIST
    for k in range(k0, k1 + 1, STEP):
        n = (k - k0) // STEP
        P = [np.array([a["x"], a["y"]]) for a in A]
        V = [(P[i] - a["hist"][-H]) / (H * STEP * DT) for i, a in enumerate(A)]
        for (i, j) in pair:
            pair[(i, j)] = min(pair[(i, j)], float(np.hypot(*(P[i] - P[j]))))
        for i, a in enumerate(A):
            own = (P[i], np.array([a["sp"] * np.sin(a["hd"]), a["sp"] * np.cos(a["hd"])]))
            tg = [t for t in D.targets(a["mmsi"], k, P[i]) if t[0] not in ids]
            tg += [(b["mmsi"], "agent", P[j] - P[i], V[j], "") for j, b in enumerate(A) if j != i and np.hypot(*(P[j] - P[i])) < R_SCENE]
            ex = a["ex"] = a["cmd"]
            look = lambda c, a=a, own=own, tg=tg, ex=ex: ap.cpa(D, a["mmsi"], k, a["L"], a["psi"], a["U"], ex, c, own=own, tg=tg)
            if world == "M":
                m0 = len(a["rng"].log)
                a["cmd"], s, p_act, p_back, ev = decide(pol, a["rng"], ex, look, own[1], a["psi"], typ, a["rel"])
                draws = a["rng"].log[m0:]
            else:
                s, p_act, p_back, ev, draws = agent.origin_state(*look([ex, (0.0, 1.0)]), own[1], a["rel"]), 0.0, 0.0, None, []
                s["dev"] = abs(ex[0]) >= 5
            book(a["out"], k, a["cmd"], s, ev)
            note(a, n, ex, s, p_act, p_back, ev, draws, look, planes)
        for a in A:
            a["hist"].append(np.array([a["x"], a["y"]]))
            a["x"], a["y"], a["hd"], a["sp"] = a["plant"](a["x"], a["y"], a["hd"], a["sp"], a["psi"], a["ex"], a["U"], a["L"])
    return A, pair


def run_single(D, e, pol, seed, planes=True):
    """agent.run with the record of the own ship. pol = None: the plan is kept."""
    ego, L, psi, U = int(e["ego"]), float(e["L_own"]), np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
    k0, k1, day = int(e["k_start"]), int(e["k_end"]), int(e["date"].replace("-", ""))
    (x, y), v = D.own(ego, k0)
    a = dict(mmsi=ego, own=True, x=float(x), y=float(y), hd=float(np.arctan2(v[0], v[1])), sp=float(np.hypot(*v)), L=L, psi=psi, U=U, cmd=(0.0, 1.0), out=new_out(), rec=[], evs=[], planes=[], rel=agent.relations(D, ego, k0), plant=agent.Plant())
    rng, typ = Tape(np.random.default_rng([day, int(e["enc"]), seed])), (lambda m: str(D.typ.get(m) or "ship"))
    for k in range(k0, k1 + 1, STEP):
        own = (np.array([a["x"], a["y"]]), np.array([a["sp"] * np.sin(a["hd"]), a["sp"] * np.cos(a["hd"])]))
        ex = a["cmd"]
        look = lambda c: ap.cpa(D, ego, k, L, psi, U, ex, c, own=own, real=False)
        if pol is not None:
            m0 = len(rng.log)
            a["cmd"], s, p_act, p_back, ev = decide(pol, rng, ex, look, own[1], psi, typ, a["rel"])
            draws = rng.log[m0:]
            book(a["out"], k, a["cmd"], s, ev, agent.world_point(D, ego, k, L, psi, U, ex, own) if ev is not None and ev["type"] == "step" else None)
        else:
            s, p_act, p_back, ev, draws = agent.origin_state(*look([ex, (0.0, 1.0)]), own[1], a["rel"]), 0.0, 0.0, None, []
            book(a["out"], k, a["cmd"], s, ev)
        note(a, (k - k0) // STEP, ex, s, p_act, p_back, ev, draws, look, planes)
        a["x"], a["y"], a["hd"], a["sp"] = a["plant"](a["x"], a["y"], a["hd"], a["sp"], psi, ex, U, L)
    return [a], {}


def pack(A, x0, y0, N):
    """The record of the controlled ships of one run of TERN or of the network as arrays (ships, steps, ...)."""
    R = np.array([[r[:16] for r in a["rec"]] for a in A], float)
    R[:, :, 0] -= x0
    R[:, :, 1] -= y0
    assert R.shape[1] == N + 1
    return dict(trk=R[:, :, :4], cmd=R[:, :, 6:8], before=R[:, :, 4:6], state=R[:, :, 8:16], lim=[[r[16] for r in a["rec"]] for a in A], role=[[r[17] for r in a["rec"]] for a in A],
                evs=[dict(ev, ship=i) for i, a in enumerate(A) for ev in a["evs"]], planes=[a["planes"] for a in A], out=[a["out"] for a in A])


def run_base(D, e, who, world, N):
    out, pair, ctrl = bl.run(D, e, who, world)
    T = np.array([s.trk[:N + 1] for s in ctrl], float)       # x, y, heading, speed, ordered course, ordered speed
    trk = np.dstack([T[:, :, 0], T[:, :, 1], np.degrees(T[:, :, 2]) % 360, T[:, :, 3] / KN])
    cmd = np.dstack([np.degrees(wrap(T[:, :, 4] - np.array([s.plan_psi for s in ctrl])[:, None])), T[:, :, 5] / np.array([max(s.plan_U, 1e-6) for s in ctrl])[:, None]])
    return dict(trk=trk, cmd=cmd, out=[out], pair=pair)


def on_grid(r, N):
    """A recorded track at the 30 s steps of the scene (nan where the ship has no record at that step)."""
    P = np.full((N + 1, 2), np.nan)
    n = np.round(r["t"] / T30).astype(int)
    ok = (np.abs(r["t"] - n * T30) < 1e-6) & (n >= 0) & (n <= N)
    P[n[ok]] = np.c_[r["x"], r["y"]][ok]
    return P


def approach(P, Q):
    """Closest approach of the track P (N, 2) to each track of Q (m, N, 2), both ships straight from one step to the next.
    Returns (smallest distance, its time in steps); inf where the two tracks share no step."""
    if not len(Q):
        return np.zeros(0), np.zeros(0)
    r = Q - P[None]
    d = np.hypot(r[..., 0], r[..., 1])
    r0, dr = r[:, :-1], r[:, 1:] - r[:, :-1]
    den = (dr ** 2).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.clip(-(r0 * dr).sum(-1) / np.where(den > 0, den, 1.0), 0.0, 1.0)
    q = r0 + s[..., None] * dr
    db = np.hypot(q[..., 0], q[..., 1])
    d, db = np.where(np.isnan(d), np.inf, d), np.where(np.isnan(db), np.inf, db)
    i, j = d.argmin(1), db.argmin(1)
    a, b = d[np.arange(len(Q)), i], db[np.arange(len(Q)), j]
    return np.minimum(a, b), np.where(b < a, j + s[np.arange(len(Q)), j], i).astype(float)


def count(c):
    """Commands of one ship, counted as the tables count them for the other methods: at the 30 s steps, a change of 5 deg or of DU_MIN
    of the plan speed; away from the plan = a command, towards it = a return. Returns (commands, returns, largest offset, lowest speed)."""
    if not np.isfinite(c).any():
        return np.nan, np.nan, np.nan, np.nan
    last, n, b = (0.0, 1.0), 0, 0
    for o, u in c:
        if abs(o - last[0]) >= 5 - 1e-9 or abs(u - last[1]) >= DU_MIN - 1e-9:
            away = abs(o) > abs(last[0]) + 1 or abs(u - 1) > abs(last[1] - 1) + 0.02
            n, b, last = n + away, b + (not away), (o, u)
    return int(n), int(b), float(np.abs(c[:, 0]).max()), float(c[:, 1].min())


# ---------------------------------------------------------------- one scene
def scene(D, M, pols, c, tables, quick=False, runs=None, planes=True, raw=False):
    """One scene with all its runs. runs: the runs to make (default: RUNS); a name of pols is a version of the agent. planes: keep the planes of
    TERN. raw: return the scene without the measures of the showcase (the step scene reads the tracks itself)."""
    e, kind = c["e"], c["kind"]
    k0, k1 = int(e["k_start"]), int(e["k_end"])
    N = (k1 - k0) // STEP
    T, (x0, y0) = bl.recorded(D, e)
    A0 = worlds.start(D, e) if kind == "multi" else [dict(mmsi=int(e["ego"]), L=float(e["L_own"]), psi=np.radians(e["psi_plan"]), U=e["U_plan_kn"] * KN, x=x0, y=y0)]
    ids = [int(a["mmsi"]) for a in A0]
    S = dict(id=c["id"], kind=kind, type=c.get("type", ""), rank=int(c.get("rank", 0)), N=N, minutes=N * T30 / 60, psi=float(e["psi_plan"]), k0=k0, date=e["date"], enc=int(e["enc"]), runs={}, check=[], ids=ids)
    S["ships"] = [dict(mmsi=m, label=f"S{i + 1}", steered=True, type=str(D.typ.get(m) or "ship"), L=float(a["L"]), plan_course=float(np.degrees(a["psi"]) % 360), plan_speed=float(a["U"] / KN))
                  for i, (m, a) in enumerate(zip(ids, A0))]
    rec = {int(m): on_grid(r, N) for m, r in T.items() if int(m) not in ids}
    rec = {m: p for m, p in rec.items() if np.isfinite(p[:, 0]).sum() >= 2}
    own_rec = np.array([[p[0][0] - x0, p[0][1] - y0] if p is not None else [np.nan, np.nan] for p in (D.own(ids[0], k) for k in range(k0, k1 + 1, STEP))])
    near = {m: float(np.nanmin(np.hypot(*(p - own_rec).T))) if np.isfinite(np.hypot(*(p - own_rec).T)).any() else np.inf for m, p in rec.items()}
    first = [int(c["other"])] if kind != "multi" and c.get("other") is not None else []
    order = first + sorted((m for m in rec if m not in first), key=lambda m: near[m])
    S["ships"] += [dict(mmsi=m, label=f"R{i + 1}", steered=False, type=str(D.typ.get(m) or "ship"), L=float(D.L.get(m)) if D.L.get(m) == D.L.get(m) and D.L.get(m) is not None else None)
                   for i, m in enumerate(order) if m in rec]
    S["rec"] = np.array([rec[m] for m in order if m in rec]).reshape(-1, N + 1, 2)
    S["label"] = {s["mmsi"]: s["label"] for s in S["ships"]}
    S["pair"] = (int(c["pair_i"]), int(c["pair_j"])) if kind == "multi" and "pair_i" in c else (0, "R1")
    # the crews
    ct = np.full((len(ids), N + 1, 4), np.nan)
    for i, m in enumerate(ids):
        for n, k in enumerate(range(k0, k1 + 1, STEP)):
            o = D.own(m, k)
            if o is not None:
                ct[i, n] = [o[0][0] - x0, o[0][1] - y0, np.degrees(np.arctan2(o[1][0], o[1][1])) % 360, np.hypot(*o[1]) / KN]
    S["runs"][("crew", 0)] = dict(trk=ct, cmd=np.full((len(ids), N + 1, 2), np.nan))
    # the kept plan, TERN, the network
    todo = list(runs) if runs else list(RUNS)
    for who, n in ([("keep", 0)] if quick else todo):
        try:
            if who == "keep" or who in pols:
                pol, keep_p = pols.get(who), planes and who == "agent"
                A, pair = (run_multi(D, e, pol or next(iter(pols.values())), n, "M" if pol else "0", planes=keep_p) if kind == "multi" else run_single(D, e, pol, n, planes=keep_p))
                r = S["runs"][(who, n)] = dict(pack(A, x0, y0, N), pair=pair)
            elif who != "crew":
                r = S["runs"][(who, n)] = run_base(D, e, who, "multi" if kind == "multi" else "replay", N)
        except Exception:
            if not raw:
                raise
            S.setdefault("errors", {})[(who, n)] = traceback.format_exc().strip().splitlines()[-1][:200]      # the other runs of the scene are still measured
            continue
        if who in ("crew", "keep") or (who, n) not in tables:
            continue
        t, o = tables[(who, n)], r["out"][0]                    # the same run as in the result tables?
        S.setdefault("same", {})[(who, n)] = bool(abs(float(o["min_rng"]) - t["min_rng"]) < 1e-6 and json.dumps(o["evs"]) == t["evs"])
        S["check"] += [abs(float(o["min_rng"]) - t["min_rng"]), 0.0 if json.dumps(o["evs"]) == t["evs"] else np.inf]
        if kind == "multi":
            S["check"] += [abs(r["pair"][k] - t["pairs"][k]) for k in r["pair"] if k in t["pairs"]]      # a table without the pairs of this run (none kept for it) checks the own ship alone
    S["runs"] = {k: S["runs"][k] for k in dict.fromkeys(list(RUNS) + todo) if k in S["runs"]}
    assert kind == "multi" or c.get("other") is None or S["ships"][1]["mmsi"] == int(c["other"]), "the other ship has no record on the steps of the scene"
    return S if raw else measure(S)


def measure(S):
    """Closest approaches of every run, the same way for every method: from the 30 s tracks, straight between two steps."""
    rec, (pi, pj), N = S["rec"], S["pair"], S["N"]
    names = [s["label"] for s in S["ships"]]
    n_s = len(S["ids"])
    for key, r in S["runs"].items():
        P = r["trk"][:, :, :2]
        best, series = [], np.full(N + 1, np.inf)
        for i in range(n_s):
            Q = np.concatenate([P[i + 1:], rec]) if len(rec) else P[i + 1:]
            lab = names[i + 1:n_s] + names[n_s:]
            d, t = approach(P[i], Q)
            best += [(float(d[q]), float(t[q]), names[i], lab[q]) for q in range(len(Q))]
            if len(Q):
                dd = np.hypot(*(Q - P[i][None]).transpose(2, 0, 1))
                series = np.fmin(series, np.where(np.isnan(dd), np.inf, dd).min(0))
        r["all"] = {(a, b): (d, t) for d, t, a, b in best}
        a, b = names[pi], names[pj] if isinstance(pj, int) else pj
        r["d_pair"], r["t_pair"] = r["all"].get((a, b), (np.inf, np.nan))
        Pb = P[pj] if isinstance(pj, int) else rec[names[n_s:].index(pj)]
        r["s_pair"] = np.hypot(*(P[pi] - Pb).T)
        r["s_scene"] = np.where(np.isfinite(series), series, np.nan)
        steered = [v[0] for k, v in r["all"].items() if k[1].startswith("S")]
        r["d_ctrl"] = min(steered) if steered else np.inf
        r["n_cmd"], r["n_back"], r["off"], r["u_min"] = zip(*[count(c) for c in r["cmd"]])
    if ("keep", 0) in S["runs"]:                             # how close every ship on its record comes to a steered ship that keeps its plan
        for s in S["ships"][n_s:]:
            s["closest_to_plan_nm"] = round(min([v[0] for k, v in S["runs"][("keep", 0)]["all"].items() if k[1] == s["label"]], default=np.inf) / NM, 3)
        S["near"] = sum(s["closest_to_plan_nm"] < NEAR for s in S["ships"][n_s:])
    crew = S["runs"][("crew", 0)]["all"]
    for key, r in S["runs"].items():                         # the closest pair of the whole scene; 'new' = not as close on the record
        new = {k: v for k, v in r["all"].items() if not (v[0] < BAND * NM and crew.get(k, (np.inf,))[0] < BAND * NM)}
        k = min(new, key=lambda q: new[q][0]) if new else None
        r["d_scene"], r["t_scene"], r["who_scene"] = (new[k][0], new[k][1], k) if k else (np.inf, np.nan, ("", ""))
        r["known"] = sorted(f"{a}-{b}" for (a, b), v in r["all"].items() if v[0] < BAND * NM and (a, b) not in new)
        ka = min(r["all"], key=lambda q: r["all"][q][0]) if r["all"] else None      # the closest pair of the whole scene, no pair left out:
        r["d_any"], r["t_any"], r["who_any"] = (r["all"][ka][0], r["all"][ka][1], ka) if ka else (np.inf, np.nan, ("", ""))   # the measure of Table 11 (d_scene above is for picking scenes)
    return S


def defects(S):
    """Which other methods show a defect on this scene, measured the same way for every method (own ship: commands, offset, speed)."""
    out = {}
    for who in ("net", "kvo", "sbmpc", "zvo", "ism", "hbpvo"):
        rr = [r for (w, n), r in S["runs"].items() if w == who]
        close = min(r["d_scene"] for r in rr) < BAND * NM
        off, cmd, u = max(r["off"][0] for r in rr), max(r["n_cmd"][0] for r in rr), min(r["u_min"][0] for r in rr)        # the own ship
        out[who] = [w for w, on in (("inside the band", close), (f"offset {off:.0f} deg", off >= BIG_OFF), (f"{cmd} commands", cmd >= MANY_CMD), (f"speed {u:.2f}", u <= LOW_U)) if on]
    return out


def first_look(S):
    """From the kept plan alone: (why the scene is dropped, or '', minutes of the window after the closest approach)."""
    keep = S["runs"][("keep", 0)]
    after = S["minutes"] - keep["t_pair"] * T30 / 60
    if not keep["d_pair"] < BAND * NM:
        return f"conflict: the kept plan passes at {keep['d_pair'] / NM:.3f} n mile", after
    if S["kind"] != "multi":
        third = min([v[0] for k, v in keep["all"].items() if k != ("S1", "R1")], default=np.inf)
        if S["kind"] == "two" and third < NEAR * NM:
            return f"alone: a third ship at {third / NM:.2f} n mile of the kept plan", after
        if S["kind"] == "own" and not third < NEAR * NM:
            return f"several: the second ship stays {third / NM:.2f} n mile from the kept plan", after
    return "", after


def accept(S):
    """The checks on a scene replayed in full. Returns the list of the checks that fail (empty: the scene is kept)."""
    bad, W = [], [S["runs"][("agent", n)] for n in range(5)]
    if min(r["d_scene"] for r in W) < BAND * NM:
        bad.append(f"clear: TERN at {min(r['d_scene'] for r in W) / NM:.3f} n mile")
    S["defects"] = defects(S)
    if sum(bool(v) for v in S["defects"].values()) < MIN_OTHERS:
        bad.append("contrast: " + str({k: v for k, v in S["defects"].items() if v}))
    if max(S["check"], default=0.0) > 1.0:
        bad.append(f"same: differs from the result tables by {max(S['check']):.3g} m")
    return bad


# ---------------------------------------------------------------- what is written
def summary(S):
    """One row per run: the numbers of the figures and the sentences."""
    rows = []
    for (who, n), r in S["runs"].items():
        rows.append(dict(method=who, run=n, closest_pair_nm=r["d_pair"] / NM, t_pair_min=r["t_pair"] * T30 / 60, closest_steered_nm=r["d_ctrl"] / NM, closest_scene_nm=r["d_scene"] / NM,
                         t_scene_min=r["t_scene"] * T30 / 60, scene_pair="-".join(r["who_scene"]),
                         closest_any_nm=r["d_any"] / NM, t_any_min=r["t_any"] * T30 / 60, any_pair="-".join(r["who_any"]), close_on_record_too=" ".join(r["known"]), own_max_offset_deg=r["off"][0], own_commands=r["n_cmd"][0],
                         own_returns=r["n_back"][0], all_max_offset_deg=np.max(r["off"]), all_commands=np.sum(r["n_cmd"]), all_returns=np.sum(r["n_back"]), min_speed_ratio=np.min(r["u_min"]),
                         ships_that_acted=np.sum([x > 0 for x in r["n_cmd"]]) if who != "crew" else np.nan))
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


def events(S):
    rows, lab = [], S["label"]
    for (who, n), r in S["runs"].items():
        for ev in r.get("evs", []):
            rows.append(dict(method=who, run=n, ship=f"S{ev['ship'] + 1}", step=ev["n"], t_min=ev["n"] * T30 / 60, kind=ev["kind"], encounter=ev["role"], limiting_ship=lab.get(ev["lim"], "" if ev["lim"] < 0 else "R?"),
                             clearance_nm=ev["mn"], tcpa_min=ev["tm"], clearance_plan_nm=ev["mp"], passed=ev["passed"], p_act=ev["p_act"], u_act=ev["u_act"], p_back=ev["p_back"], u_back=ev["u_back"], test=ev.get("branch", ""),
                             D_nm=ev.get("D", np.nan), level=ev.get("level", np.nan), how=ev.get("how", ""), compliant=ev.get("ok", ""), urgent=ev.get("urgent", ""), offset_before_deg=ev["c0"],
                             speed_before=ev["u0"], offset_after_deg=ev["c1"], speed_after=ev["u1"], clearance_after_nm=ev.get("reach", np.nan), plane=ev["plane"]))
    return pd.DataFrame(rows)


def number_planes(S):
    """One list of planes per scene; every event points to its plane."""
    F, K, n = [], [], 0
    for (who, run), r in S["runs"].items():
        for ev in r.get("evs", []):
            if ev["plane"] >= 0:
                f, ok = r["planes"][ev["ship"]][ev["plane"]]
                F.append(f), K.append(ok)
                ev["plane"], n = n, n + 1
    return (np.array(F, np.float32).reshape(-1, len(US), len(PSI)), np.array(K, bool).reshape(-1, len(US), len(PSI)))


def sentences(S, Z):
    """Three sentences per scene (English), written from the numbers of the summary: the scene, TERN, the other methods."""
    kind, ty = S["kind"], LEAD[S["type"]]
    g = lambda who, col, f: f(Z.loc[Z["method"] == who, col])
    n_s, keep, crew = len(S["ids"]), g("keep", "closest_pair_nm", min), g("crew", "closest_pair_nm", min)
    p0, p1, lo, off = g("agent", "closest_pair_nm", min), g("agent", "closest_pair_nm", max), g("agent", "closest_any_nm", min), g("agent", "all_max_offset_deg", max)
    cm = Z.loc[Z["method"] == "agent", "all_commands"].astype(int)
    ev = [[e for e in S["runs"][("agent", n)]["evs"]] for n in range(5)]
    lv = sorted({int(e["level"]) for r in ev for e in r if e["kind"] == "command"})
    who = sorted({f"S{e['ship'] + 1}" for r in ev for e in r if e["kind"] == "command"})
    back = sum(any(e["kind"] == "return" for e in r) for r in ev)
    same = cm.min() == cm.max()
    n_en = ("one command" if cm.max() == 1 else f"{cm.max()} commands") if same else f"{cm.min()} to {cm.max()} commands"
    by_en = " or ".join(who) + ", " if kind == "multi" and who else ""
    lv_en = f", level{'s' * (len(lv) > 1)} {' and '.join(map(str, lv))}" if lv else ""
    bk_en = "; all five runs return to the plan" if back == 5 else f"; {back} of the five runs return to the plan" if back else ""
    en = (f"{ty}, " + (f"closed loop with {n_s} steered ships; if every ship keeps its plan the conflict pair passes" if kind == "multi" else
                            f"{S['near']} ships within {NEAR:g} n mile and only the own ship steered; if it keeps its plan the nearest of them passes" if kind == "own" else
                            "two ships with the own ship steered; if it keeps its plan the two ships pass") + f" at {keep:.2f} n mile (crews: {crew:.2f}). "
          f"In all five runs TERN opens this to {p0:.2f}-{p1:.2f} n mile with {n_en} per run ({by_en}at most {off:.0f} deg off the plan{lv_en})"
          + (f"; no steered ship comes closer than {lo:.2f} n mile to any ship" if kind == "multi" else f"; the own ship stays {lo:.2f} n mile or more from every ship" if kind == "own" else "")
          + bk_en + ".")
    de = []
    for w, v in S["defects"].items():
        if not v:
            continue
        d, o, c, u = g(w, "closest_any_nm", min), g(w, "own_max_offset_deg", max), g(w, "own_commands", max), g(w, "min_speed_ratio", min)
        pe = [f"{d:.2f} n mile"] * (d < BAND) + [f"{o:.0f} deg off the plan"] * (o >= BIG_OFF) + [f"{int(c)} commands"] * (c >= MANY_CMD) + [f"speed down to {u:.2f}"] * (u <= LOW_U)
        de.append(f"{NAME[w]}: {', '.join(pe)}")
    return en + " On the same scene: " + "; ".join(de) + "."


def write(S, case, dst):
    lab, N, n_s = S["label"], S["N"], len(S["ids"])
    t = np.arange(N + 1) * T30 / 60
    F, K = number_planes(S)
    Z = summary(S)
    S["en"] = sentences(S, Z)
    d = dst / "data" / case
    d.mkdir(parents=True, exist_ok=True)
    pair = [S["ships"][S["pair"][0]]["label"], S["ships"][S["pair"][1]]["label"] if isinstance(S["pair"][1], int) else S["pair"][1]]
    meta = dict(case=case, id=S["id"], kind=S["kind"], encounter=S["type"], encounter_en=TYPE[S["type"]], rank=S["rank"], minutes=S["minutes"], minutes_after_closest_approach=round(S["after"], 1), steps=N + 1, step_s=T30,
                band_nm=BAND, near_nm=NEAR, recorded_ships_near_plan=S["near"], own_plan_course_deg=S["psi"], pair=pair, runs=[dict(method=w, run=n, name=NAME[w]) for w, n in S["runs"]], defects=S["defects"], text_en=S["en"],
                plane=dict(course_offset_deg=[float(PSI[0]), float(PSI[-1]), 1.0], speed_ratio=US.round(2).tolist()),
                checked_against_tables=dict(numbers=len(S["check"]), largest_difference_m=float(max(S["check"], default=0.0))))
    json.dump(meta, open(d / "meta.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    pd.DataFrame([{k: v for k, v in s.items() if k != "mmsi"} for s in S["ships"]]).to_csv(d / "ships.csv", index=False)
    rows = []
    for (who, n), r in S["runs"].items():
        for i in range(n_s):
            rows.append(pd.DataFrame(dict(method=who, run=n, ship=f"S{i + 1}", step=np.arange(N + 1), t_min=t, x_m=r["trk"][i, :, 0].round(1), y_m=r["trk"][i, :, 1].round(1), heading_deg=r["trk"][i, :, 2].round(1),
                                          speed_kn=r["trk"][i, :, 3].round(2), course_offset_deg=r["cmd"][i, :, 0].round(1), speed_ratio=r["cmd"][i, :, 1].round(3))))
    for i, s in enumerate(S["ships"][n_s:]):
        rows.append(pd.DataFrame(dict(method="record", run=0, ship=s["label"], step=np.arange(N + 1), t_min=t, x_m=S["rec"][i, :, 0].round(1), y_m=S["rec"][i, :, 1].round(1))).dropna(subset=["x_m"]))
    pd.concat(rows).to_csv(d / "tracks.csv", index=False)
    pd.concat([pd.DataFrame(dict(method=w, run=n, step=np.arange(N + 1), t_min=t, pair_nm=(r["s_pair"] / NM).round(4), scene_nm=(r["s_scene"] / NM).round(4))) for (w, n), r in S["runs"].items()]).to_csv(
        d / "distances.csv", index=False)
    Z.round(4).to_csv(d / "summary.csv", index=False)
    rows = []
    for (who, n), r in S["runs"].items():
        if "state" in r and who != "keep":
            for i in range(n_s):
                s = r["state"][i]
                rows.append(pd.DataFrame(dict(method=who, run=n, ship=f"S{i + 1}", step=np.arange(N + 1), t_min=t, encounter=r["role"][i], limiting_ship=[lab.get(m, "" if m < 0 else "R?") for m in r["lim"][i]],
                                              clearance_nm=s[:, 0].round(4), tcpa_min=s[:, 1].round(2), clearance_plan_nm=s[:, 2].round(4), passed=s[:, 3].astype(int), p_act=s[:, 4].round(5),
                                              u_act=s[:, 5].round(5), p_back=s[:, 6].round(5), u_back=s[:, 7].round(5), offset_before_deg=r["before"][i, :, 0].round(1), speed_before=r["before"][i, :, 1].round(3),
                                              offset_after_deg=r["cmd"][i, :, 0].round(1), speed_after=r["cmd"][i, :, 1].round(3))))
    pd.concat(rows).to_csv(d / "trace.csv", index=False)
    E = events(S)
    E.round(5).to_csv(d / "decisions.csv", index=False)
    np.savez_compressed(d / "planes.npz", clearance_nm=F, compliant=K, course_offset_deg=PSI, speed_ratio=US)
    g = lambda who, col, f: float(f(Z.loc[Z["method"] == who, col]))
    return dict(case=case, id=S["id"], kind=S["kind"], encounter=S["type"], encounter_en=TYPE[S["type"]], rank=S["rank"], steered_ships=n_s,
                recorded_ships=len(S["rec"]), recorded_ships_near_plan=S["near"], minutes=S["minutes"], minutes_after=round(S["after"], 1), plan_kept_nm=g("keep", "closest_pair_nm", min), crews_nm=g("crew", "closest_pair_nm", min),
                tern_scene_min_nm=g("agent", "closest_scene_nm", min), tern_scene_max_nm=g("agent", "closest_scene_nm", max), tern_max_offset_deg=g("agent", "all_max_offset_deg", max),
                **{f"{w}_scene_min_nm": g(w, "closest_scene_nm", min) for w in ("net", "kvo", "sbmpc", "zvo", "ism", "hbpvo")}, planes=len(F), text_en=S["en"])


# ---------------------------------------------------------------- all scenes
def table_rows(out):
    """What the result tables say about every run of every scene: {(kind, id): {(method, run): numbers}}."""
    rd = lambda n: pd.read_parquet(out / f"{n}.parquet")
    ids = lambda t: t["date"] + "#" + t["enc"].astype(int).astype(str)
    X = {}
    for kind, a, b, pa, pb in (("multi", "multi", "base_multi", "multi_pairs", "base_pairs"), ("own", "replay", "base_replay", None, None), ("two", "replay", "base_replay", None, None)):
        A, B = rd(a), rd(b)
        if kind == "multi":
            A = A[A["world"] == "M"]
        for T in (A, B):
            for i, w, n, m, ev in zip(ids(T), T["who"], T["draw"], T["min_rng"], T["evs"]):
                X.setdefault((kind, i), {})[(w, int(n))] = dict(min_rng=float(m), evs=ev, pairs={})
        if pa:
            PA, PB = rd(pa), rd(pb)
            for T in (PA[PA["world"] == "M"], PB):
                for i, w, n, p, q, d in zip(ids(T), T["who"], T["draw"], T["i"], T["j"], T["d"]):
                    X[(kind, i)][(w, int(n))]["pairs"][(int(p), int(q))] = float(d)
    return X


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    log = open(BASE / "export.log", "w", encoding="utf-8")

    def say(s, show=True):
        log.write(s + "\n"), log.flush()
        if show:
            sys.stdout.write("\r" + " " * 110 + "\r" + s + "\n"), sys.stdout.flush()
    t0 = time.time()
    say(f"export.py {VERSION}   run folder {Path(OUT).resolve()}")
    M = pickle.load(open(Path(OUT) / "models.pkl", "rb"))
    pols = dict(agent=Policy(M, MAIN), net=Policy(M, "net"))
    X = table_rows(Path(OUT))
    picks, index, keys, skipped, days = [], [], [], [], {}
    given = {(q["kind"], q["id"]) for q in json.load(open(ARGS.picks, encoding="utf-8"))["picks"]} if ARGS.picks else None
    force = bool(ARGS.ids or given)                          # the scenes are named: no check drops one of them
    if given:
        say(f"the {len(given)} scenes of {ARGS.picks} are replayed, whatever the checks say")

    def day(d):                                              # the days stay in memory: several scenes share one
        if d not in days:
            if len(days) >= 6:
                days.pop(next(iter(days)))
            days[d] = ap.Day(d)
        return days[d]

    def replay(c, kind, quick):
        try:
            if "e" not in c:
                E = pd.read_parquet(ap.ROOT / c["date"] / "encounters.parquet")
                c["e"] = dict(E[E["enc"] == c["enc"]].iloc[0].to_dict(), date=c["date"])
            return scene(day(c["date"]), M, pols, c, X[(kind, c["id"])], quick), ""
        except Exception:
            return None, "error: " + traceback.format_exc().strip().splitlines()[-1][:200]

    for kind in ([ARGS.only] if ARGS.only else list(KINDS)):
        C = pd.read_csv(BASE / f"candidates_{kind}.csv")
        C = C[C["candidate"]].sort_values("rank")
        if force:
            C = C[[(kind, i) in given if given else i in ARGS.ids for i in C["id"]]]
        todo = sorted(C.to_dict("records")[:ARGS.limit], key=lambda c: (c["date"], c["rank"]))
        for n, c in enumerate(todo):                         # 1. the kept plan of every scene
            sys.stdout.write(f"\r  {kind}: the kept plan of scene {n + 1} of {len(todo)}  ({time.time() - t0:.0f} s)   "), sys.stdout.flush()
            S, err = replay(c, kind, True)
            c["drop"], c["after"] = (err, np.nan) if S is None else first_look(S)
            if c["drop"] and not force:
                skipped.append(dict(kind=kind, id=c["id"], rank=int(c["rank"]), why=[c["drop"]]))
                say(f"{kind} rank {int(c['rank']):3d} {c['id']:15s} dropped: {c['drop']}", show=False)
        todo = sorted((c for c in todo if force or not c["drop"]), key=lambda c: c["rank"])
        say(f"{kind}: {len(todo)} scenes left; {sum(c['after'] >= END_MIN for c in todo)} of them with {END_MIN:.0f} min or more after the closest approach of the kept plan")
        fam, typ, kept, tried = {}, {}, [], set()
        for late, quota in ((True, True), (False, True), (True, False), (False, False)):      # 2. in full, in the order of preference
            for c in todo:
                if len(kept) >= ARGS.n and not force:
                    break
                f = FAMILY[c["type"]]
                if c["id"] in tried or ((c["after"] >= END_MIN) != late and not force) or (quota and not force and (fam.get(f, 0) >= QUOTA or (f == "overtaking" and typ.get(c["type"], 0) >= TWIN))):
                    continue
                tried.add(c["id"])
                sys.stdout.write(f"\r  {kind}: kept {len(kept)} of {ARGS.n}; replaying rank {int(c['rank'])}  {c['id']}  ({time.time() - t0:.0f} s)   "), sys.stdout.flush()
                t1 = time.time()
                S, err = replay(c, kind, False)
                bad = [err] if S is None else accept(S)
                if bad and (S is None or not force):
                    skipped.append(dict(kind=kind, id=c["id"], rank=int(c["rank"]), why=bad))
                    say(f"{kind} rank {int(c['rank']):3d} {c['id']:15s} skipped: " + "; ".join(bad), show=False)
                    continue
                S["after"] = float(c["after"])
                fam[f], typ[c["type"]] = fam.get(f, 0) + 1, typ.get(c["type"], 0) + 1
                kept.append((c, S))
                say(f"{kind} rank {int(c['rank']):3d} {c['id']:15s} kept ({TYPE[c['type']]}, {len(S['ids'])} steered, {S['minutes']:.0f} min, {c['after']:.1f} min after the closest approach, "
                    f"{time.time() - t1:.0f} s); checked {len(S['check'])} numbers against the tables, largest difference {max(S['check'], default=0):.2g} m" + (f"; note: {'; '.join(bad)}" if bad else ""), show=False)
        if len(kept) < ARGS.n and not force:
            say(f"{kind}: only {len(kept)} scenes pass")
        kept.sort(key=lambda q: (["head-on", "give-way", "stand-on", "overtaking"].index(FAMILY[q[0]["type"]]), q[0]["rank"]))
        for n, (c, S) in enumerate(kept):
            case = f"{KINDS[kind]}{n + 1:02d}"
            index.append(write(S, case, PACK))
            keys += [dict(case=case, id=S["id"], label=s["label"], mmsi=s["mmsi"]) for s in S["ships"]]
            picks.append(dict(case=case, kind=kind, id=S["id"], rank=S["rank"], type=S["type"]))
        say(f"{kind}: {len(kept)} scenes written; by family {fam}; {sum(c['after'] >= END_MIN for c, _ in kept)} with {END_MIN:.0f} min or more after the closest approach; "
            f"dropped or skipped {sum(s['kind'] == kind for s in skipped)}")
    pd.DataFrame(index).round(4).to_csv(PACK / "data" / "scenes.csv", index=False)
    pd.DataFrame(keys).to_csv(BASE / "mmsi_key.csv", index=False)
    json.dump(dict(version=VERSION, picks=picks, skipped=skipped), open(BASE / "picks.json", "w", encoding="utf-8"), indent=1)
    say(f"done: {len(index)} scenes, {time.time() - t0:.0f} s; {PACK}")

