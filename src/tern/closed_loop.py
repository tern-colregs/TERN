"""
Multi-ship closed loop: every ship of the studied population in the scene runs the same agent.

Scene = one validation encounter at its start: the own ship and the ships within 6 n mile. A ship is an AGENT if it is a
cargo ship or tanker of 100 m or more with a track; its plan is the course and speed it holds at the start. The other ships
replay their recorded tracks. Every agent reads the predicted plane: it sees the other ships go straight on, agents and recorded
ships alike. Worlds on the same scenes:   0  nobody decides   M  every agent decides
"""
import json
import pickle
import time
from itertools import combinations

import numpy as np

from tern.config import DT, KN, MAIN, NM, OBS, OUT, R_SCENE, STEP
from tern import agent
from tern.core import plane as ap
from tern.agent import Plant, Policy, book, decide, new_out, plane

HIST = int(OBS * DT / (STEP * DT))                      # steps of 30 s in the 120 s over which a ship's velocity is observed


def start(D, e):
    """Agents of the scene at the start of the encounter: the own ship first."""
    ego, k0 = int(e["ego"]), int(e["k_start"])
    o = D.own(ego, k0)
    if o is None:
        return None
    (x, y), v = o
    A = [dict(mmsi=ego, own=True, x=float(x), y=float(y), hd=float(np.arctan2(v[0], v[1])), sp=float(np.hypot(*v)), L=float(e["L_own"]),
              psi=float(np.radians(e["psi_plan"])), U=float(e["U_plan_kn"] * KN))]
    for m, src, p, vs, _ in D.targets(ego, k0, o[0]):
        Lm = D.L.get(m)
        if src != "track" or D.typ.get(m) not in ("cargo", "tanker") or Lm is None or not Lm >= 100:
            continue
        oj = D.own(m, k0)
        vj = oj[1] if oj is not None else vs
        A.append(dict(mmsi=int(m), own=False, x=float(x + p[0]), y=float(y + p[1]), hd=float(np.arctan2(vj[0], vj[1])), sp=float(np.hypot(*vj)),
                      L=float(Lm), psi=float(np.arctan2(vs[0], vs[1])), U=float(np.hypot(*vs))))
    for a in A:
        v0 = np.array([a["U"] * np.sin(a["psi"]), a["U"] * np.cos(a["psi"])])
        a.update(cmd=(0.0, 1.0), out=new_out(), hist=[np.array([a["x"], a["y"]]) - v0 * STEP * DT * n for n in range(HIST, 0, -1)], steps=[], pts=[], ev=[], rel=agent.relations(D, a["mmsi"], k0), plant=Plant())
    return A


def run(D, e, pol, seed, world, detail=False):
    """One run of one scene in one world. Returns the agents (with their outcomes) and the closest distance of every pair of agents."""
    A = start(D, e)
    if A is None:
        return None
    k0, k1, day = int(e["k_start"]), int(e["k_end"]), int(e["date"].replace("-", ""))
    ids = {a["mmsi"] for a in A}
    for a in A:                                              # the own ship draws the same numbers as in the replay test
        a["rng"] = np.random.default_rng([day, int(e["enc"]), seed] + ([] if a["own"] else [a["mmsi"]]))
    pair = {(i, j): np.inf for i, j in combinations(range(len(A)), 2)}
    typ = lambda m: str(D.typ.get(m) or "ship")
    for k in range(k0, k1 + 1, STEP):
        P = [np.array([a["x"], a["y"]]) for a in A]
        V = [(P[i] - a["hist"][-HIST]) / (HIST * STEP * DT) for i, a in enumerate(A)]        # velocity as the others observe it
        for (i, j) in pair:
            pair[(i, j)] = min(pair[(i, j)], float(np.hypot(*(P[i] - P[j]))))
        for i, a in enumerate(A):
            own = (P[i], np.array([a["sp"] * np.sin(a["hd"]), a["sp"] * np.cos(a["hd"])]))
            tg = [t for t in D.targets(a["mmsi"], k, P[i]) if t[0] not in ids]
            tg += [(b["mmsi"], "agent", P[j] - P[i], V[j], "") for j, b in enumerate(A) if j != i and np.hypot(*(P[j] - P[i])) < R_SCENE]
            ex = a["cmd"]
            a["ex"] = ex
            if world == "M":
                look = lambda c, a=a, own=own, tg=tg, ex=ex: ap.cpa(D, a["mmsi"], k, a["L"], a["psi"], a["U"], ex, c, own=own, tg=tg)
                a["cmd"], s, p_act, p_back, ev = decide(pol, a["rng"], ex, look, own[1], a["psi"], typ, a["rel"])
            else:                                            # holds its plan: only the state is read
                s, p_act, p_back, ev = agent.origin_state(*ap.cpa(D, a["mmsi"], k, a["L"], a["psi"], a["U"], ex, [ex, (0.0, 1.0)], own=own, tg=tg), own[1], a["rel"]), 0.0, 0.0, None
                s["dev"] = abs(ex[0]) >= 5
            book(a["out"], k, a["cmd"], s, ev)
            if detail:
                n = (k - k0) // STEP
                a["pts"].append([n, a["x"], a["y"], float(np.degrees(a["hd"])) % 360, a["sp"] / KN])
                if ev is not None:
                    a["ev"].append(dict(ev, n=n))
                if a["own"]:
                    a["steps"].append(dict(k=k, x=a["x"], y=a["y"], hd=a["hd"], sp=a["sp"], cmd=list(a["cmd"]), mn=s["mn"], tm=s["tm"], mp=s["mp"],
                                           passed=s["passed"], p_act=p_act, p_back=p_back, ev=ev, role=s["role"],
                                           plane=plane(D, a["mmsi"], k, a["L"], a["psi"], a["U"], ex, own=own, tg=tg)))
        for a in A:                                          # everybody moves after everybody has decided
            a["hist"].append(np.array([a["x"], a["y"]]))
            a["x"], a["y"], a["hd"], a["sp"] = a["plant"](a["x"], a["y"], a["hd"], a["sp"], a["psi"], a["ex"], a["U"], a["L"])
    return A, pair


def record_pairs(D, A, e):
    """Closest recorded distance of every pair of agents during the encounter (the crews)."""
    k0, k1 = int(e["k_start"]), int(e["k_end"])
    out = {}
    for i, j in combinations(range(len(A)), 2):
        d = np.inf
        for k in range(k0, k1 + 1, STEP):
            a, b = D.own(A[i]["mmsi"], k), D.own(A[j]["mmsi"], k)
            if a is not None and b is not None:
                d = min(d, float(np.hypot(*(a[0] - b[0]))))
        out[(i, j)] = d
    return out


def day_runs(args):
    day, recs, n_draws, kinds = args
    t0 = time.time()
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    D = ap.Day(day)
    rows, prow = [], []
    for e in recs:
        base = dict(date=day, enc=int(e["enc"]), group=e["group"])
        jobs = [("0", "none", 0)] + [("M", kind, n) for kind in kinds for n in range(n_draws)]
        rec, A0 = None, start(D, e)
        if A0 is None:
            continue
        for world, kind, n in jobs:                          # a scene with one agent is run in world M too: every encounter has its runs of every version
            A, pair = run(D, e, Policy(M, kind if kind != "none" else MAIN), n, world)        # world 0: nobody decides, the version does not matter
            if rec is None:
                rec = record_pairs(D, A, e)
            own, oth = A[0]["out"], [a["out"] for a in A[1:]]
            rows.append(dict(base, world=world, who=kind, draw=n, n_agents=len(A), n_other_acted=sum(o["acted"] for o in oth),
                             min_pair=min(pair.values()) if pair else np.nan, **dict(own, evs=json.dumps(own["evs"]), taken=json.dumps(own["taken"]))))
            for (i, j), d in pair.items():
                a, b = A[i]["out"], A[j]["out"]
                prow.append(dict(base, world=world, who=kind, draw=n, n_agents=len(A), i=i, j=j, own_pair=(i == 0), d=d, d_rec=rec[(i, j)],
                                 acted_i=a["acted"], acted_j=b["acted"], side_i=a["side_first"], side_j=b["side_first"],
                                 role_i=a["role_first"], role_j=b["role_first"]))
    return day, rows, prow, time.time() - t0


def case_one(args):
    """World M of one encounter, main agent: the own ship's steps and planes, the tracks and actions of all agents."""
    e, n_draws = args
    t0 = time.time()
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    D = ap.Day(e["date"])
    x0, y0 = D.own(int(e["ego"]), int(e["k_start"]))[0]
    draws = []
    for n in range(n_draws):
        A, pair = run(D, e, Policy(M, MAIN), n, "M", detail=True)
        own = A[0]
        draws.append(dict(
            out={a: agent._num(b) for a, b in own["out"].items()},
            steps=[dict(k=s["k"], x=round(s["x"] - x0), y=round(s["y"] - y0), hd=round(float(np.degrees(s["hd"])) % 360, 1),
                        cmd=[round(s["cmd"][0], 1), s["cmd"][1]], mn=round(s["mn"], 3), tm=round(s["tm"], 1), mp=round(s["mp"], 3), passed=s["passed"],
                        p_act=round(s["p_act"], 4), p_back=round(s["p_back"], 4), ev=agent._ev(s["ev"]), role=s["role"], plane=agent._b64(s["plane"]))
                   for s in own["steps"]],
            agents=[dict(mmsi=a["mmsi"], type=str(D.typ.get(a["mmsi"]) or "ship"), L=a["L"], acted=a["out"]["acted"],
                         pts=[[p[0], round(p[1] - x0), round(p[2] - y0), round(p[3]), round(p[4], 1)] for p in a["pts"]],
                         ev=[dict(n=v["n"], type=v["type"], stbd=v.get("stbd"), size=agent._num(v.get("size")), role=v.get("role"),
                                  pS=agent._num(v.get("pS")), mmsi=v.get("mmsi")) for v in a["ev"]]) for a in A[1:]],
            min_pair=agent._num(min(pair.values()) / NM) if pair else None))
    return f"{e['date']}#{int(e['enc'])}", draws, time.time() - t0
