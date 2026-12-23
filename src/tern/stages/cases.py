"""Rank the scenes that show what TERN does well, by one fixed rule, from the result tables of a run. Nothing is replayed.

    tern figures --only candidates cases        reads results/<run>/*.parquet, writes results/<run>/showcase/

Three kinds of scene
  multi   closed loop: MIN_SHIPS or more controlled ships (cargo ships and tankers of 100 m or more), all steered by the same
          method; one pair of them comes inside the band if every ship keeps its plan (a conflict pair).
          Tables: multi, multi_pairs (TERN and the network, five runs each; the kept plan; the crews), base_multi, base_pairs.
  own     replay, several ships: only the own ship is steered, every other ship follows its record. Encounters in which the crew
          acted (group A), one ship comes inside the band if the plan is kept, and two or more ships of the encounter come within
          NEAR n mile of the kept plan.                    Tables: replay, base_replay.
  two     replay, two ships: as 'own', but no second ship of the encounter comes within NEAR n mile of the kept plan.

The rule (every threshold is a constant below), the same for the three kinds
  safe      in all five runs of TERN the own ship stays SAFE n mile from every ship, and (multi) every pair of controlled
            ships stays SAFE apart. SAFE = the band plus EDGE: the tables hold the distances of TERN and of the network at the
            30 s steps, and a passage can be about 0.03 n mile closer between two steps
  resolved  (multi) in all five runs a command was given and every conflict pair stays SAFE apart
  moderate  in all five runs the own ship gives at most MAX_CMD commands, none of them urgent, never more than MAX_OFF deg off its
            plan, at its plan speed; (multi) the own ship gives a command in at least one run
  contrast  at least MIN_OTHERS of the five other methods show a defect on the same scene: two controlled ships inside the band,
            the own ship inside the band of any ship, a course offset of BIG_OFF deg or more, MANY_CMD commands or more, or a
            speed of LOW_U of the plan speed or less. A method with five runs (the network) has the defect if one run has it.
Order: more methods that end inside the band first, then more methods with any defect, then the larger closest distance of
TERN in its worst run.

Writes  candidates_<kind>.csv                      one row per scene of the kind: every number the rule reads, the conditions it
                                                   meets, and its rank among the scenes that meet all of them
        select.log                                 what was read and how many scenes pass each condition
The scenes that are drawn are taken from these lists in the order of their rank by tern.scenes (step cases), which replays each
of them and checks what the tables cannot show (the whole passage lies inside the window, no third ship, distances between steps).
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from tern.config import OUT

VERSION = "2026-11-24c"
NM = 1852.0
BAND = 0.3                       # n mile: width of the band (configs/method.json, band_nm)
EDGE = 0.03                      # n mile: room for what the 30 s steps of the tables can miss
SAFE = BAND + EDGE
MIN_SHIPS = 3                    # multi: controlled ships in the scene
NEAR = 1.0                       # own: two or more ships of the encounter this close to the kept plan (n mile); two: one at most
MAX_CMD, MAX_OFF = 2, 30.0       # TERN, own ship: commands per run, largest course offset (deg)
BIG_OFF, MANY_CMD, LOW_U = 45.0, 4, 0.5      # defects of another method: course offset (deg), commands, speed ratio
MIN_OTHERS = 2                   # other methods with a defect
OTHERS = ("net", "kvo", "zvo", "ism", "hbpvo")


def med_draw(v):
    """Index of the run with the median value (the lower index of two equal ones)."""
    return int(sorted(range(len(v)), key=lambda i: (v[i], i))[(len(v) - 1) // 2])


def tick(n, N, what):
    if n % 25 == 0 or n == N - 1:
        sys.stdout.write(f"\r  {what} {n + 1} of {N}   "), sys.stdout.flush()
    if n == N - 1:
        sys.stdout.write("\r" + " " * 50 + "\r")


def with_id(t):
    t["id"] = t["date"] + "#" + t["enc"].astype(int).astype(str)
    return t


def multi(out, say):
    M, P, BM, BP = (with_id(pd.read_parquet(out / f"{n}.parquet")) for n in ("multi", "multi_pairs", "base_multi", "base_pairs"))
    say(f"multi: read multi {len(M)} rows, multi_pairs {len(P)}, base_multi {len(BM)}, base_pairs {len(BP)}; days {M['date'].min()} to {M['date'].max()} ({M['date'].nunique()})")
    p0 = P[P["world"] == "0"]
    conf = p0[p0["d"] < BAND * NM]
    say(f"multi: scenes with two or more controlled ships {p0['id'].nunique()}; conflict pairs {len(conf)} in {conf['id'].nunique()} scenes")
    Mm, Pm = M[M["world"] == "M"], P[P["world"] == "M"]
    gm = {k: g.sort_values("draw") for k, g in Mm[Mm["who"].isin(["agent", "net"])].groupby(["id", "who"])}
    gp = {k: g for k, g in Pm[Pm["who"].isin(["agent", "net"])].groupby(["id", "who"])}
    bm, bp = {k: g.iloc[0] for k, g in BM.groupby(["id", "who"])}, {k: g for k, g in BP.groupby(["id", "who"])}
    rows, ids = [], sorted(conf["id"].unique(), key=lambda s: (s[:10], int(s[11:])))
    for n, i in enumerate(ids):
        tick(n, len(ids), "multi-ship scene")
        c = conf[conf["id"] == i].sort_values("d")
        keys = set(zip(c["i"], c["j"]))
        r = dict(kind="multi", id=i, date=i[:10], enc=int(i[11:]), ships=int(c["n_agents"].iloc[0]), conflict_pairs=len(c), pair_i=int(c["i"].iloc[0]), pair_j=int(c["j"].iloc[0]),
                 keep_d=float(c["d"].min() / NM), crew_d=float(c["d_rec"].min() / NM))
        for who in ("agent", "net"):
            m, p = gm[(i, who)], gp[(i, who)]
            d = (p.groupby("draw")["d"].min() / NM).tolist()                      # closest two controlled ships, per run
            dc = (p[[k in keys for k in zip(p["i"], p["j"])]].groupby("draw")["d"].min() / NM).tolist()      # the conflict pairs only
            r.update({f"{who}_d": d, f"{who}_conf": dc, f"{who}_rng": (m["min_rng"] / NM).tolist(), f"{who}_off": m["max_dev"].tolist(), f"{who}_cmd": m["n_steps"].tolist(),
                      f"{who}_u": m["min_u"].tolist(), f"{who}_urgent": m["guard"].tolist(), f"{who}_others": m["n_other_acted"].tolist()})
            if who == "agent":
                role = [x for x in m["role_first"] if x] or [x for x in p.loc[p["i"] == 0, "role_i"] if x]
                r["type"] = max(set(role), key=role.count) if role else ""
                r["any_acted"] = [int(a or b) for a, b in zip(m["acted"], (m["n_other_acted"] > 0))]
        for who in OTHERS[1:]:
            if (i, who) in bm and (i, who) in bp:
                m = bm[(i, who)]
                r.update({f"{who}_d": float(bp[(i, who)]["d"].min() / NM), f"{who}_rng": float(m["min_rng"] / NM), f"{who}_off": float(m["max_dev"]), f"{who}_cmd": int(m["n_steps"]),
                          f"{who}_u": float(m["min_u"])})
        a = r
        r["scene"] = bool(r["ships"] >= MIN_SHIPS)
        r["safe"] = bool(min(a["agent_d"]) >= SAFE and min(a["agent_rng"]) >= SAFE)
        r["resolved"] = bool(min(a["agent_conf"]) >= SAFE and all(a["any_acted"]))
        r["moderate"] = bool(max(a["agent_cmd"]) <= MAX_CMD and max(a["agent_off"]) <= MAX_OFF and max(a["agent_urgent"]) == 0 and min(a["agent_u"]) >= 0.999 and max(a["agent_cmd"]) >= 1)
        rows.append(r)
    return rows


def replay(out, say, kind):
    """The scenes of the replay test: kind 'own' (two or more ships near the kept plan) or 'two' (one)."""
    R, B = with_id(pd.read_parquet(out / "replay.parquet")), with_id(pd.read_parquet(out / "base_replay.parquet"))
    say(f"{kind}: read replay {len(R)} rows, base_replay {len(B)}")
    crew = R[(R["who"] == "crew") & (R["group"] == "A")]
    gr = {k: g.sort_values("draw") for k, g in R[R["who"].isin(["agent", "net"])].groupby(["id", "who"])}
    gb = {k: g.iloc[0] for k, g in B.groupby(["id", "who"])}
    rows = []
    for n, c in enumerate(crew.to_dict("records")):
        tick(n, len(crew), "encounter")
        wp = json.loads(c["wind_plan"]) if isinstance(c["wind_plan"], str) else {}
        if not wp:
            continue
        lim, near = min(wp, key=lambda m: wp[m][1]), sum(v[1] < NEAR for v in wp.values())
        if not (wp[lim][1] < BAND and (near >= 2 if kind == "own" else near <= 1)):
            continue                                         # no conflict if the plan is kept, or not the number of ships of this kind
        i, roles = c["id"], json.loads(c["roles"]) if isinstance(c["roles"], str) else {}
        r = dict(kind=kind, id=i, date=i[:10], enc=int(c["enc"]), ships=1, near=near, other=int(float(lim)), type=roles.get(lim, ""), keep_d=float(wp[lim][1]), crew_d=float(c["min_rng"] / NM),
                 crew_off=float(c["max_dev"]), crew_cmd=int(c["n_steps"]))
        for who in ("agent", "net"):
            m = gr[(i, who)]
            r.update({f"{who}_d": (m["min_rng"] / NM).tolist(), f"{who}_rng": (m["min_rng"] / NM).tolist(), f"{who}_off": m["max_dev"].tolist(), f"{who}_cmd": m["n_steps"].tolist(),
                      f"{who}_u": m["min_u"].tolist(), f"{who}_urgent": m["guard"].tolist()})
        for who in OTHERS[1:] + ("keep",):
            if (i, who) in gb:
                m = gb[(i, who)]
                r.update({f"{who}_d": float(m["min_rng"] / NM), f"{who}_rng": float(m["min_rng"] / NM), f"{who}_off": float(m["max_dev"]), f"{who}_cmd": int(m["n_steps"]), f"{who}_u": float(m["min_u"])})
        a = r
        r["scene"] = bool(r.get("keep_rng", 9.0) < BAND)       # the kept plan is inside the band of the other ship in the simulator of the other methods too
        r["safe"] = bool(min(a["agent_rng"]) >= SAFE)
        r["resolved"] = True
        r["moderate"] = bool(max(a["agent_cmd"]) <= MAX_CMD and max(a["agent_off"]) <= MAX_OFF and max(a["agent_urgent"]) == 0 and min(a["agent_u"]) >= 0.999)
        rows.append(r)
    say(f"{kind}: encounters of group A {len(crew)}; with a ship inside the band of the kept plan and {'two or more ships' if kind == 'own' else 'no second ship'} within {NEAR} n mile of it: {len(rows)}")
    return rows


def judge(r):
    """The defects of every other method on one scene, and whether the scene meets the whole rule."""
    inside, defect = [], []
    for who in OTHERS:
        if f"{who}_d" not in r:
            continue
        v = lambda k: np.atleast_1d(r[f"{who}_{k}"]).astype(float)
        close = [w for w, on in (("pair inside the band", r["kind"] == "multi" and v("d").min() < BAND), ("own ship inside the band", v("rng").min() < BAND)) if on]
        much = [w for w, on in ((f"offset {v('off').max():.0f} deg", v("off").max() >= BIG_OFF), (f"{int(v('cmd').max())} commands", v("cmd").max() >= MANY_CMD),
                                (f"speed {v('u').min():.2f}", v("u").min() <= LOW_U)) if on]
        r[f"{who}_defect"] = ", ".join(close + much)
        inside += [who] * bool(close)
        defect += [who] * bool(close or much)
    r["n_inside"], r["n_defect"], r["contrast"] = len(inside), len(defect), len(defect) >= MIN_OTHERS
    r["candidate"] = bool(r["scene"] and r["safe"] and r["resolved"] and r["moderate"] and r["contrast"] and r["type"])
    return r


def rank(rows):
    c = sorted((r for r in rows if r["candidate"]), key=lambda r: (-r["n_inside"], -r["n_defect"], -min(r["agent_d"]), r["id"]))
    for n, r in enumerate(c):
        r["rank"] = n + 1
    return c


def candidates(workers):
    out = OUT
    dst = out / "showcase"
    dst.mkdir(parents=True, exist_ok=True)
    log = open(dst / "select.log", "w", encoding="utf-8")

    def say(s):
        print(s), log.write(s + "\n"), log.flush()
    t0 = time.time()
    say(f"candidates {VERSION}   run folder {out.resolve()}")
    say(f"rule: band {BAND}, safe {SAFE:.2f}, multi: {MIN_SHIPS}+ controlled ships; TERN: at most {MAX_CMD} commands and {MAX_OFF:.0f} deg; defects: offset {BIG_OFF:.0f} deg, {MANY_CMD} commands, "
        f"speed {LOW_U}; at least {MIN_OTHERS} other methods with a defect")
    flat = lambda v: json.dumps([round(x, 3) if isinstance(x, float) else x for x in v]) if isinstance(v, list) else v
    for kind in ("multi", "own", "two"):
        rows = [judge(r) for r in (multi(out, say) if kind == "multi" else replay(out, say, kind))]
        c = rank(rows)
        say(f"{kind}: of {len(rows)} scenes: scene {sum(r['scene'] for r in rows)}, safe {sum(r['safe'] for r in rows)}, resolved {sum(r['resolved'] for r in rows)}, "
            f"moderate {sum(r['moderate'] for r in rows)}, contrast {sum(r['contrast'] for r in rows)}, all of them {len(c)}")
        say(f"{kind}: candidates by type of encounter: " + ", ".join(f"{t} {sum(r['type'] == t for r in c)}" for t in sorted({r['type'] for r in c})))
        T = pd.DataFrame([{k: flat(v) for k, v in r.items()} for r in rows])
        if T.empty:
            T = pd.DataFrame(columns=["id", "candidate", "rank"])
        T = T if "rank" in T else T.assign(rank=np.nan)        # no scene of the kind passes (a small test run)
        T.sort_values(["candidate", "rank"], ascending=[False, True]).to_csv(dst / f"candidates_{kind}.csv", index=False)
        say(f"{kind}: written {dst / f'candidates_{kind}.csv'} ({len(T)} rows)")
    say(f"{time.time() - t0:.1f} s")



CASES = [("two", "2026-08-25#362"), ("two", "2026-08-29#252"), ("own", "2026-09-01#406"), ("own", "2026-08-03#53"),
         ("multi", "2026-08-25#354"), ("multi", "2026-09-20#152")]      # the six scenes of the appendix of the paper, Cases 01-06


def cases(workers):
    """Replay the six scenes of the appendix and write their packages (results/<run>/showcase/package/data/<case>/)."""
    from tern import scenes
    for kind, i in CASES:
        if not (OUT / "showcase" / f"candidates_{kind}.csv").exists():
            raise SystemExit("run the step candidates first")
    have = {i for kind, i in CASES if i in set(pd.read_csv(OUT / "showcase" / f"candidates_{kind}.csv")["id"].astype(str))}
    if len(have) < len(CASES):
        log = [i for _, i in CASES if i not in have]
        raise SystemExit(f"the encounters {', '.join(log)} of the appendix are not among the scenes of this run (the run does not hold their days)")
    scenes.ARGS.ids = [i for _, i in CASES]
    scenes.ARGS.picks = None
    scenes.main()


STEPS = [("candidates", candidates, ["showcase/candidates_two.csv"], "rank the scenes of the test that can be shown"),
         ("cases", cases, ["showcase/picks.json"], "replay the six scenes of the appendix and write their tracks, records and planes")]
