"""Whole-scene measures of every run of the test: closest distance of the whole scene, side of passing, distance to the crews'
track, progress along the plan. Three settings are kept apart: two-ship replay, multi-ship replay, multi-ship closed loop.

    tern evaluate --only scene               play every encounter again, measure, write tables and summary (a day already
                                             measured is read; --force plays them again)

What it does
  1. Every encounter of the test set is played again with the models and the seeds of the test:
        replay   the own ship is steered by the method, every other ship follows its record        (all encounters)
        closed   every cargo ship and tanker of 100 m or more is steered by the method (world M)   (groups A and Nin)
     for the crews' record, 'no action' (every controlled ship keeps its plan), every draw of the versions of the agent that are asked for
     (default: the agent, the network, and the ablations of the paper: act_now, return_now, agent_like) and the methods of the literature.
     The tracks are read every 30 s, the same way for every method. Where a result table of the stages has the same run, the tool says
     whether it is the same run (closest distance of the own ship and the list of commands).
  2. For every run (tern/scene_metrics.py):
        contact      do the hulls overlap (size and antenna place of the AIS static data)? pairs with a pilot boat or a tug apart
        safety       closest distance of every pair with a controlled ship, between the 30 s steps as well; the smallest = whole scene
        passing      pairs within 1 n mile in the keep run, valid on the crews' record: same side as the crews? completed?
        track        discrete Frechet distance of every controlled ship to its recorded track
        navigation   progress along the plan course; largest offset from the plan line
        commands     read from the command in force at every step: changes of the command, returns to the plan, ships that act,
                     ships that leave the plan a second time after they have come back to it (the crews' record holds no commands)
  3. Summary per setting and method: encounters weigh the same, the runs of a random method share the weight of their encounter.
     Intervals: the test days drawn again with replacement (2000 times, the same draws for every method), 2.5 % and 97.5 %.
     Differences TERN - method are made on the same draws of the days.

Sets of pairs (not to be mixed): safety = every pair with a controlled ship; passing = the relevant pairs above; the fixed conflict pairs of
stage compare (compare.json) are another set and are not computed here.

Writes results/<run>/scene_metrics/ :
  runs.parquet     one row per run            ships.parquet    one row per controlled ship and run
  pairs.parquet    one row per pair and run (the pairs that come within 1 n mile in the keep run or in the run itself)
  summary.json     every number with its interval and its counts          summary.md    the tables, to read
  summary.csv      the same numbers, one line per setting, method and measure
  days/            the measurements, one file per day (a second run reads them; --redo plays the encounters again)

Settings: ARGS below (methods: environment variable TERN_SCENE_METHODS, comma-separated; default every method).
"""
import json
import os
import pickle
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "2026-12-30a"                                     # printed first, so the log shows which copy of the code ran


class ARGS:                                                   # settings of the step (tern evaluate --only scene; tern experiments for the causal and dec30 runs)
    methods, modes, days, limit, ids, boot, redo, stats, workers, package = [], ["replay", "closed"], [], 0, [], 2000, False, False, 0, None


import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402

from tern import scene_metrics as sm                       # noqa: E402
from tern.util import forced                                   # noqa: E402

ABL = ("act_now", "return_now", "agent_like", "agent_global")                # the ablations of the paper: probability 1 in place of table H (acts at once inside the band), probability 1
SERVICE = ("pilot", "tug", "towing")                         # ships that come alongside on purpose: their contacts are counted apart
ORDER = ["crew", "agent", "net", "kvo", "zvo", "ism", "hbpvo", "hbpvo_pub", "sbmpc", "keep", *ABL]          # in place of table B (returns as soon as the return check allows), edge of the band in place of D
NAME = dict(crew="Crews (recorded)", agent="TERN", net="Network", kvo="COLREGs-VO", zvo="VO primitives", ism="Rule predicates", hbpvo="HB-PVO", keep="No action",
            act_now="Acts at once (no table H)", return_now="Returns at once (no table B)", agent_like="Band edge as distance", agent_global="One D for all types", no_table="w/o table H", no_rules="w/o compliance",
            hbpvo_pub="HB-PVO (published curve)", sbmpc="SB-MPC")
GROUPS = dict(two="two-ship replay", multi_replay="multi-ship replay", replay="replay, all encounters", closed="multi-ship closed loop",
              closed2="closed loop, two or more controlled ships", replay_A="replay, group A (paper Table 8)")
CMD = ("commands_per_ship", "avoid_per_ship", "returns_per_ship", "acting_share", "repeat_share", "returned_share", "off_end_share", "updates_per_ship", "effort_deg_per_nm")          # the commands of a run (commands() below)
MEAN = ["contact", "contact_service", "below_0.1", "below_0.2", "below_0.3", "observed_signature_agreement", "passage_completion", "completed_same_side_rate", "clear_and_same_side",
        "progress_ratio", "progress_plan_ratio", "cross_track_nm", "frechet_nm", *CMD]                # read as the mean over the encounters
AGAIN = "repeat_per_returned"                                # repeat_share / returned_share
QUANT = dict(system_min_median=("system_min_nm", "q", 0.5), system_min_q10=("system_min_nm", "q", 0.1), system_min_tail10=("system_min_nm", "tail", 0.1),
             frechet_median=("frechet_nm", "q", 0.5))                         # read on the weighted distribution of the runs


# ---------------------------------------------------------------- one showcase package (a check of the measures)
_T = {}


def tables():
    """The runs of the result tables, to say whether a run made here is the same run: {(kind, id): {(who, draw): ...}}."""
    if "t" not in _T:
        from tern import scenes as X
        from tern.config import OUT
        try:
            T = X.table_rows(OUT)
        except Exception:
            T = {}
        for name, kinds in (("abl_replay", ("own", "two")), ("abl_multi", ("multi",))):
            if (OUT / f"{name}.parquet").exists():
                A = pd.read_parquet(OUT / f"{name}.parquet", columns=None)
                A = A[A["world"] == "M"] if "world" in A else A
                for i, w, n, m, ev in zip(A["date"] + "#" + A["enc"].astype(int).astype(str), A["who"], A["draw"], A["min_rng"], A["evs"]):
                    for k in kinds:
                        T.setdefault((k, i), {}).setdefault((w, int(n)), dict(min_rng=float(m), evs=ev, pairs={}))
        if (OUT / "abl_pairs.parquet").exists():             # the pairs of the closed loop of the ablation versions (those of stage validate and compare are in T already)
            P = pd.read_parquet(OUT / "abl_pairs.parquet")
            P = P[P["world"] == "M"] if "world" in P else P
            for i, w, n, a, b, d in zip(P["date"] + "#" + P["enc"].astype(int).astype(str), P["who"], P["draw"], P["i"], P["j"], P["d"]):
                row = T.get(("multi", i), {}).get((w, int(n)))
                if row is not None:
                    row["pairs"].setdefault((int(a), int(b)), float(d))
        _T["t"] = T
    return _T["t"]


def commands(cmd):
    """The commands of one run, read from the command in force of every controlled ship at every 30 s step (course offset from the plan in
    deg, speed as a share of the plan speed), the same way for every method. Mean over the controlled ships:
        commands_per_ship   steps at which the command in force changes (for TERN: avoidance commands and returns)
        returns_per_ship    changes that end on the plan
        acting_share        ships with one command or more
        repeat_share        ships that leave the plan a second time: they had come back to it and turn away again
        returned_share      ships that came back to the plan at least once
        off_end_share       ships that are off the plan at the end of the run
    A run without a record of the commands (the crews) has no value."""
    c = None if cmd is None else np.asarray(cmd, float)
    if c is None or c.ndim != 3 or c.shape[0] == 0 or c.shape[1] < 2 or not np.isfinite(c).all():
        return dict.fromkeys(CMD[:-1], np.nan)               # effort() fills the last one
    # Counting rule of the replay tables (baselines.py, export.count, experiments/outcomes_by_role.py): at the 30 s steps, a change counts when
    # the course moves by TURN_MIN deg or the speed ratio by DU_MIN from the last counted command; smaller changes are not commands.
    # A counted change away from the plan is an avoidance command, one towards it a return. The first draft counted every change of
    # more than 0.25 deg or 0.01, which charged methods that re-plan often with their small corrections.
    from tern.config import DU_MIN, TURN_MIN
    n, back, leave, home, off_end = (np.zeros(len(c)) for _ in range(5))
    for s_, ship in enumerate(c):
        last, was_off = (0.0, 1.0), False
        for o, u in ship:
            if abs(o - last[0]) >= TURN_MIN - 1e-9 or abs(u - last[1]) >= DU_MIN - 1e-9:
                away = abs(o) > abs(last[0]) + 1 or abs(u - 1) > abs(last[1] - 1) + 0.02
                n[s_] += 1
                back[s_] += not away
                last = (o, u)
                off = abs(last[0]) >= TURN_MIN - 1e-9 or abs(last[1] - 1) >= DU_MIN - 1e-9
                leave[s_] += off and not was_off
                home[s_] += was_off and not off
                was_off = off
        off_end[s_] = was_off
    # Every change of the command in force between two 30 s steps (more than 0.25 deg or 0.01), counted apart from the commands above:
    # the small corrections of a method that re-plans often, which a crew on the bridge would not give.
    upd = ((np.abs(np.diff(c[:, :, 0], axis=1)) > 0.25) | (np.abs(np.diff(c[:, :, 1], axis=1)) > 0.01)).sum(axis=1) \
        + ((np.abs(c[:, 0, 0]) > 0.25) | (np.abs(c[:, 0, 1] - 1.0) > 0.01))
    return dict(commands_per_ship=float(n.mean()), avoid_per_ship=float((n - back).mean()), returns_per_ship=float(back.mean()),
                acting_share=float((n > 0).mean()), repeat_share=float((leave >= 2).mean()),
                returned_share=float((home > 0).mean()), off_end_share=float(off_end.mean()), updates_per_ship=float(upd.mean()))


def effort(cmd, trk):
    """Turning effort of every controlled ship as the paper defines it: the summed change of the commanded course over all 30 s steps,
    small corrections included (deg), per nautical mile of its own track; mean over the controlled ships."""
    c = None if cmd is None else np.asarray(cmd, float)
    if c is None or c.ndim != 3 or not np.isfinite(c).all():
        return np.nan
    first = np.abs(c[:, 0, 0])                                # a course order given at the first step, from the plan
    turn = np.abs(np.diff(c[:, :, 0], axis=1)).sum(axis=1) + first
    P = np.asarray(trk, float)[:, :, :2]
    seg = np.hypot(*np.moveaxis(np.diff(P, axis=1), -1, 0))
    path = np.nansum(seg, axis=1) / sm.NM
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(path > 0, turn / path, np.nan)
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def one(D, M, pols, e, mode, opt):
    """Every run of one encounter in one setting. Returns (rows of the runs, of the ships, of the pairs)."""
    from tern import scenes as X
    kind = "multi" if mode == "closed" else "own"
    i = f"{e['date']}#{int(e['enc'])}"
    todo = [("keep", 0)] + [(v, n) for v in opt["kinds"] for n in range(opt["draws"])] + [(b, 0) for b in opt["bases"]]
    S = X.scene(D, M, pols, dict(e=e, kind=kind, id=i), tables().get((kind, i), {}), runs=todo, planes=False, raw=True)
    ctrl = [s for s in S["ships"] if s["steered"]]
    ids = [int(s["mmsi"]) for s in S["ships"]]
    psi, U = np.radians([s["plan_course"] for s in ctrl]), np.array([s["plan_speed"] for s in ctrl]) * sm.NM / 3600
    crew, keep, rec = S["runs"][("crew", 0)]["trk"][:, :, :2], S["runs"][("keep", 0)]["trk"][:, :, :2], S["rec"]
    ref = sm.reference(crew, keep, rec)
    own0 = [D.own(int(q["mmsi"]), int(e["k_start"])) for q in ctrl]          # recorded state at the start: speed of every controlled ship (kn)
    start_kn = [float(np.hypot(*o[1]) * 3600 / sm.NM) if o is not None else np.nan for o in own0]
    near = sum(p["relevant"] for p in ref["pairs"] if not p["ctrl"])
    head = dict(date=e["date"], enc=int(e["enc"]), group=e["group"], mode=mode, sub=("closed" if mode == "closed" else "two" if near <= 1 else "multi_replay"),
                n_other=len(rec), n_near=int(near), steps=int(S["N"]))
    R, H, P = [], [], []
    size = [sm.hull(*D.dim[m]) if m in D.dim else None for m in ids]
    size = [sm.hull(s["L"], None, None, None, None, None) if z is None and s["L"] else z for s, z in zip(S["ships"], size)]
    service, h_rec, nc = [s["type"] in SERVICE for s in S["ships"]], [sm.courses(q) for q in rec], len(ctrl)
    for (who, n), r in S["runs"].items():
        if who not in opt["methods"]:
            continue
        p, s, row = sm.measure(r["trk"][:, :, :2], ref, crew, rec, psi, U, dt=X.T30)
        xy, hd = r["trk"][:, :, :2], np.radians(r["trk"][:, :, 2])
        for q in p:
            i_, j_ = q["i"], q["j"]
            other, h_other = (xy[j_], hd[j_]) if j_ < nc else (rec[j_ - nc], h_rec[j_ - nc])
            q["contact"] = bool(np.isfinite(q["d_m"]) and q["d_m"] < 1000 and sm.contact(xy[i_], hd[i_], other, h_other, size[i_], size[j_]))
            q["service"], q["size_known"] = service[i_] or service[j_], size[i_] is not None and size[j_] is not None
        row.update(contact=float(any(q["contact"] and not q["service"] for q in p)), contact_service=float(any(q["contact"] and q["service"] for q in p)),
                   near_size_unknown=int(sum(q["d_m"] < 0.1 * sm.NM and not q["size_known"] for q in p)))
        key = dict(head, who=who, draw=int(n))
        R.append(dict(key, **row, **commands(r.get("cmd")), effort_deg_per_nm=effort(r.get("cmd"), r["trk"]),
                      same=S.get("same", {}).get((who, n), np.nan), error=""))
        H += [dict(key, ship=ids[q["i"]], plan_kn=float(ctrl[q["i"]]["plan_speed"]), start_kn=start_kn[q["i"]], **{k: v for k, v in q.items() if k != "i"}) for q in s]
        P += [dict(key, a=ids[q["i"]], b=ids[q["j"]], **{k: v for k, v in q.items() if k not in ("i", "j")}) for q in p
              if min(q["keep_m"], q["d_m"]) < sm.NEAR * sm.NM]
    R += [dict(head, who=who, draw=int(n), error=err) for (who, n), err in S.get("errors", {}).items() if who in opt["methods"]]
    return R, H, P


def day_task(a):
    """Every encounter of one day (or what an earlier run measured)."""
    day, recs, opt = a
    t0 = time.time()
    from tern.core import plane as ap
    from tern.agent import Policy
    from tern.config import CLOSED, OUT
    f = OUT / "scene_metrics" / "days" / f"{day}.pkl"
    spec = dict(version=VERSION, methods=opt["methods"], modes=opt["modes"], draws=opt["draws"], ids=[int(e["enc"]) for e in recs])
    if f.exists() and not opt["redo"]:
        try:
            with open(f, "rb") as h:
                res = pickle.load(h)
            if res["spec"] == spec or opt["stats"]:
                return day, res["runs"], res["ships"], res["pairs"], res["failed"], 0, time.time() - t0
        except Exception:
            pass
    if opt["stats"]:
        return day, None, None, None, [], 0, time.time() - t0
    D = ap.Day(day)
    with open(OUT / "models.pkl", "rb") as h:
        M = pickle.load(h)
    pols = {k: Policy(M, k) for k in opt["kinds"] or ["agent"]}
    R, H, P, failed = [], [], [], []
    for e in recs:
        for mode in opt["modes"]:
            if mode == "closed" and e["group"] not in CLOSED:
                continue
            try:
                r, h, p = one(D, M, pols, e, mode, opt)
            except Exception:
                failed.append((f"{day}#{int(e['enc'])} {mode}", traceback.format_exc().strip().splitlines()[-1][:300]))
                continue
            R, H, P = R + r, H + h, P + p
    res = dict(spec=spec, runs=pd.DataFrame(R), ships=pd.DataFrame(H), pairs=pd.DataFrame(P), failed=failed)
    tmp = f.with_suffix(".tmp")
    with open(tmp, "wb") as h:
        pickle.dump(res, h)
    os.replace(tmp, f)                                       # a run stopped half-way leaves no broken file
    return day, res["runs"], res["ships"], res["pairs"], failed, len(recs), time.time() - t0


# ---------------------------------------------------------------- summary
def summary(R, methods, n_boot, expect):
    """{setting: {method: {measure: dict(v, lo, hi), n_enc, n_runs, ...}}, plus the differences TERN - method on the same draws of the days."""
    days = sorted(R["date"].unique())
    rng = np.random.default_rng(0)
    W = np.vstack([np.ones(len(days)), rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=n_boot)]).astype(np.float32)
    dix = {d: i for i, d in enumerate(days)}
    ci = lambda b: dict(v=float(b[0]), lo=float(np.nanpercentile(b[1:], 2.5)), hi=float(np.nanpercentile(b[1:], 97.5))) if len(b) > 1 else dict(v=float(b[0]), lo=np.nan, hi=np.nan)
    J = {}
    sets = dict(two=R["sub"] == "two", multi_replay=R["sub"] == "multi_replay", replay=R["mode"] == "replay", closed=R["mode"] == "closed",
                closed2=(R["mode"] == "closed") & (R["n_ctrl"].fillna(0) >= 2), replay_A=(R["mode"] == "replay") & (R["group"] == "A"))
    for g, mask in sets.items():
        G, B = R[mask], {}
        if not len(G):
            continue
        J[g] = dict(title=GROUPS[g], encounters=int(G.groupby(["date", "enc"]).ngroups), methods={}, diff={})
        for m in methods:
            A = G[G["who"] == m]
            Q = A[A["error"] == ""]
            if not len(Q):
                continue
            out = dict(n_enc=int(Q.groupby(["date", "enc"]).ngroups), n_runs=int(len(Q)), failed_runs=int((A["error"] != "").sum()),
                       expected=int(expect.get((g, m), 0)), same_as_table=(float(Q["same"].mean()) if Q["same"].notna().any() else None),
                       n_passing=int(Q.groupby(["date", "enc"])["n_ref_pairs"].first().gt(0).sum()), n_completed=int(Q.groupby(["date", "enc"])["n_ref_completed"].first().gt(0).sum()),
                       ref_cover=float(Q["n_frechet"].gt(0).mean()))
            day = Q["date"].map(dix).to_numpy()
            for k in MEAN:                                   # mean over the encounters: first the runs of an encounter, then the encounters
                if k not in Q:                               # measurements made by an earlier copy of the code (--stats)
                    continue
                E = Q.groupby(["date", "enc"])[k].mean().dropna().reset_index()
                if not len(E):
                    continue
                d = E["date"].map(dix).to_numpy()
                s, n = np.bincount(d, E[k], len(days)), np.bincount(d, minlength=len(days))
                with np.errstate(invalid="ignore", divide="ignore"):
                    B[(m, k)] = (W @ s) / (W @ n)
                out[k] = dict(ci(B[(m, k)]), n=int(len(E)))
            if (m, "repeat_share") in B and (m, "returned_share") in B:      # of the ships that came back to the plan: left it again (both means over the encounters)
                with np.errstate(invalid="ignore", divide="ignore"):
                    B[(m, AGAIN)] = B[(m, "repeat_share")] / B[(m, "returned_share")]
                out[AGAIN] = ci(B[(m, AGAIN)])
            for k, (col, how, q) in QUANT.items():           # on the weighted runs: a run weighs 1 / (runs of its encounter)
                v = Q[col].to_numpy(float)
                ok = np.isfinite(v)
                if not ok.any():
                    continue
                u = (1.0 / Q[ok].groupby(["date", "enc"])[col].transform("count")).to_numpy(np.float32)
                o = np.argsort(v[ok], kind="stable")
                v, u, d = v[ok][o], u[o], day[ok][o]
                b = np.empty(len(W))
                for a in range(0, len(W), 250):              # in blocks: draws x runs
                    w = W[a:a + 250][:, d] * u
                    w = w / w.sum(axis=1, keepdims=True)
                    c = np.cumsum(w, axis=1)
                    if how == "q":
                        b[a:a + 250] = v[np.minimum((c >= q - 1e-6).argmax(axis=1), len(v) - 1)]
                    else:
                        b[a:a + 250] = (np.clip(q - (c - w), 0.0, w) * v).sum(axis=1) / q
                B[(m, k)] = b
                out[k] = dict(ci(b), n=int(ok.sum()))
            J[g]["methods"][m] = out
        for m in methods:                                    # TERN minus the method, on the same draws of the days
            if m != "agent" and m in J[g]["methods"] and "agent" in J[g]["methods"]:
                J[g]["diff"][m] = {k: ci(B[("agent", k)] - B[(m, k)]) for k in list(MEAN) + [AGAIN] + list(QUANT) if ("agent", k) in B and (m, k) in B}
    return J


def text(J, methods, note):
    f = lambda r, k, s=1.0, nd=3: "" if k not in r else f"{s * r[k]['v']:.{nd}f} [{s * r[k]['lo']:.{nd}f}, {s * r[k]['hi']:.{nd}f}]"
    L = ["# Whole-scene measures", "", note, "",
         "Value [2.5 %, 97.5 %] of the days drawn again. Distances in n mile. 'below x': share of the encounters (%), a random method counts with the share of its runs.",
         "Whole scene = the smallest closest distance over every pair with a controlled ship, between the 30 s steps as well.",
         "Same side = pairs within 1 n mile in the keep run that pass on the side the crews took; completed = ... and the passage is completed in the window.", ""]
    for g, S in J.items():
        L += [f"## {S['title']} ({S['encounters']} encounters)", "", "### Safety", "",
              "| method | encounters | runs | below 0.1 (%) | below 0.2 (%) | below 0.3 (%) | median | lowest 10 %: mean |", "|---|---|---|---|---|---|---|---|"]
        M = [m for m in methods if m in S["methods"]]
        for m in M:
            r = S["methods"][m]
            L.append(f"| {NAME.get(m, m)} | {r['n_enc']} | {r['n_runs']} | {f(r, 'below_0.1', 100, 1)} | {f(r, 'below_0.2', 100, 1)} | {f(r, 'below_0.3', 100, 1)} | {f(r, 'system_min_median')} | {f(r, 'system_min_tail10')} |")
        L += ["", "| method | hulls overlap (%) | the same with a pilot boat or tug (%) |", "|---|---|---|"]
        for m in M:
            r = S["methods"][m]
            L.append(f"| {NAME.get(m, m)} | {f(r, 'contact', 100, 2)} | {f(r, 'contact_service', 100, 2)} |")
        L += ["", "### Likeness to the crews and cost", "",
              "| method | same side (%) | encounters with such pairs | completed, same side (%) | Frechet, median | progress | offset from the plan line |", "|---|---|---|---|---|---|---|"]
        for m in M:
            r = S["methods"][m]
            L.append(f"| {NAME.get(m, m)} | {f(r, 'observed_signature_agreement', 100, 1)} | {r['n_passing']} | {f(r, 'completed_same_side_rate', 100, 1)} | {f(r, 'frechet_median')} | {f(r, 'progress_ratio')} | {f(r, 'cross_track_nm')} |")
        L += ["", "### Commands (per controlled ship; read from the command in force at every step)", "",
              "| method | ships with a command (%) | commands per ship | returns to the plan per ship | ships that leave the plan again after a return (%) | ships that returned (%) | of these: left again (%) | off the plan at the end (%) |", "|---|---|---|---|---|---|---|---|"]
        for m in M:
            r = S["methods"][m]
            if "commands_per_ship" in r:
                L.append(f"| {NAME.get(m, m)} | {f(r, 'acting_share', 100, 1)} | {f(r, 'commands_per_ship')} | {f(r, 'returns_per_ship')} | {f(r, 'repeat_share', 100, 2)} | "
                         f"{f(r, 'returned_share', 100, 1)} | {f(r, AGAIN, 100, 2)} | {f(r, 'off_end_share', 100, 1)} |")
        if S["diff"]:
            L += ["", "### TERN minus the method (same draws of the days)", "",
                  "| method | below 0.2 (points) | below 0.3 (points) | lowest 10 %: mean | same side (points) | Frechet, median | progress | offset | commands per ship | leave the plan again (points) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for m in M:
                if m in S["diff"]:
                    r = S["diff"][m]
                    L.append(f"| {NAME.get(m, m)} | {f(r, 'below_0.2', 100, 1)} | {f(r, 'below_0.3', 100, 1)} | {f(r, 'system_min_tail10')} | {f(r, 'observed_signature_agreement', 100, 1)} | {f(r, 'frechet_median')} | "
                             f"{f(r, 'progress_ratio')} | {f(r, 'cross_track_nm')} | {f(r, 'commands_per_ship')} | {f(r, 'repeat_share', 100, 1)} |")
        L.append("")
    return "\n".join(L)


def main():
    from tern import agent
    from tern import config
    from tern import util
    from tern.config import BASELINES, N_DRAWS, OUT, VERSIONS
    from tern.util import log, parallel
    base = OUT / "scene_metrics"
    (base / "days").mkdir(parents=True, exist_ok=True)
    log.info(f"scene_metrics code {VERSION} in {HERE}")
    have = ["crew", "keep"] + list(VERSIONS) + [b for b in BASELINES if b != "keep"]
    methods = [m for m in (ARGS.methods or ORDER + [k for k in config.ABLATION if k not in ORDER]) if m in have]
    left = [m for m in (ARGS.methods or []) if m not in have]
    if left:
        log.info(f"   not a method of this run: {left}")
    methods = [m for m in ORDER if m in methods] + [m for m in methods if m not in ORDER]
    kinds, bases = [m for m in methods if m in VERSIONS], [m for m in methods if m in BASELINES and m != "keep"]
    try:
        E, _ = agent.test_set()
    except FileNotFoundError as err:                         # a folder that holds the result tables but not the tables of the stages before them
        from tern.core import plane as ap
        log.info(f"   the test set cannot be made here ({Path(str(err.filename)).name} is missing): the encounters of replay.parquet are taken, with their groups")
        T = pd.read_parquet(OUT / "replay.parquet", columns=["date", "enc", "group"]).drop_duplicates()
        E = pd.concat([pd.read_parquet(ap.ROOT / d / "encounters.parquet").drop(columns=["group"], errors="ignore").assign(date=d).merge(g[["enc", "group"]], on="enc")
                       for d, g in T.groupby("date")], ignore_index=True)
    if ARGS.ids:
        E = E[(E["date"] + "#" + E["enc"].astype(int).astype(str)).isin(set(ARGS.ids))]
    days = sorted(E["date"].unique())
    if ARGS.days:
        days = [d for d in days if d in set(ARGS.days)]
    opt = dict(methods=methods, kinds=kinds, bases=bases, draws=N_DRAWS, modes=ARGS.modes, redo=ARGS.redo, stats=ARGS.stats)
    tasks = [(d, E[E["date"] == d].to_dict("records")[:ARGS.limit or None], opt) for d in days]
    tasks.sort(key=lambda t: -len(t[1]))
    n_enc = sum(len(t[1]) for t in tasks)
    log.info(f"[scene_metrics 1/3] {n_enc} encounters on {len(tasks)} days; settings: {', '.join(ARGS.modes)}; methods: {', '.join(methods)}; {N_DRAWS} draws of every version of "
             f"the agent; {ARGS.workers or config.WORKERS} workers (a day already measured is read)")
    t0, R, H, P, failed, made = time.time(), [], [], [], [], 0
    for day, r, h, p, f, m, sec in parallel(day_task, tasks, ARGS.workers or config.WORKERS, "days"):
        if r is not None and len(r):
            R, H, P = R + [r], H + [h], P + [p]
        failed, made = failed + f, made + m
        log.debug(f"   {day}: {0 if r is None else len(r)} runs, {sec:.0f} s")
    if not R:
        raise SystemExit("nothing was measured")
    R, H, P = (pd.concat(x, ignore_index=True) for x in (R, H, P))
    for c in ("error",):
        R[c] = R[c].fillna("")
    R.to_parquet(base / "runs.parquet", index=False)
    H.to_parquet(base / "ships.parquet", index=False)
    P.to_parquet(base / "pairs.parquet", index=False)
    log.info(f"   {R.groupby(['date', 'enc', 'mode']).ngroups} encounter-settings ({made} encounters played now), {len(R)} runs, {len(H)} ship rows, {len(P)} pair rows, {time.time() - t0:.0f} s")
    log.info("[scene_metrics 2/3] the same runs as the result tables?")
    ok = R[R["error"] == ""]
    S = ok[ok["same"].notna()].groupby(["mode", "who"])["same"].agg(["mean", "size"])
    for (mode, who), s in S.iterrows():
        log.info(f"   {mode:<7}{NAME.get(who, who):<26}{int(round(s['mean'] * s['size'])):>7} of {int(s['size']):>6} runs are the runs of the result tables" + ("" if s["mean"] == 1 else "   <-- not all"))
    off = [who for (mode, who), v in S["mean"].items() if v < 1]
    if [w for w in off if w in kinds]:
        log.info("   WARNING  runs of a version of the agent differ from the result tables: the tables were made by another version of the code (or another order of the "
                 "tests). Run the stages validate, compare and ablation again with this code before the numbers are put side by side.")
    if [w for w in off if w not in kinds]:
        log.info("   note: single runs of a method of the literature can differ between computers (COLREGs-VO chooses among commands of equal cost); the measures here "
                 "are those of the runs made now.")
    if not len(S):
        log.info("   no result table holds these runs: nothing to compare")
    bad = R[R["error"] != ""]
    log.info("[scene_metrics 3/3] summary")
    exp = {}
    for g, grp in (("replay", None), ("closed", config.CLOSED)):
        n = len(E if grp is None else E[E["group"].isin(grp)]) if not (ARGS.days or ARGS.limit or ARGS.ids) else 0
        exp.update({(g, m): n for m in methods})
    J = summary(R, methods, ARGS.boot, exp)
    note = (f"Run {config.RUN}, code {VERSION}, made {time.strftime('%Y-%m-%d %H:%M')}. {len(days)} days, {n_enc} encounters. "
            f"{len(failed)} encounter-settings could not be played, {len(bad)} runs of a method failed (left out of its rows; counted in summary.json).")
    (base / "summary.json").write_text(json.dumps(util.clean(dict(run=config.RUN, version=VERSION, methods=methods, failed=failed, boot=ARGS.boot, sets=J)), separators=(",", ":")), encoding="utf-8")
    (base / "summary.md").write_text(text(J, methods, note), encoding="utf-8")
    QA = R[(R["mode"] == "replay") & (R["group"] == "A") & (R["error"] == "")]          # Figure 13a: closest distance of every replay run of group A
    (base / "replay_A_closest.json").write_text(json.dumps({m: np.sort(g["system_min_nm"].dropna().to_numpy()).round(5).tolist() for m, g in QA.groupby("who")}), encoding="utf-8")
    pd.DataFrame([dict(setting=g, method=m, measure=k, **v) for g, S_ in J.items() for m, r in S_["methods"].items() for k, v in r.items() if isinstance(v, dict)]
                 + [dict(setting=g, method=f"agent - {m}", measure=k, **v) for g, S_ in J.items() for m, r in S_["diff"].items() for k, v in r.items()]).to_csv(base / "summary.csv", index=False)
    L = ["whole-scene measures (shares in %; commands = changes of the command per controlled ship; again = ships that leave the plan a second time after a return)"]
    for g, S_ in J.items():
        L.append(f"   {S_['title']}: {S_['encounters']} encounters")
        L.append(f"      {'method':<30}{'enc':>6}{'runs':>7}{'< 0.1':>8}{'< 0.2':>8}{'< 0.3':>8}{'median':>8}{'low 10%':>9}{'same side':>11}{'Frechet':>9}{'progress':>10}{'offset':>8}{'commands':>10}{'again %':>9}")
        for m in methods:
            r = S_["methods"].get(m)
            if r:
                v = lambda k, s=1.0: f"{s * r[k]['v']:.3f}" if k in r else "-"
                L.append(f"      {NAME.get(m, m):<30}{r['n_enc']:>6}{r['n_runs']:>7}{v('below_0.1', 100):>8}{v('below_0.2', 100):>8}{v('below_0.3', 100):>8}{v('system_min_median'):>8}{v('system_min_tail10'):>9}"
                         f"{v('observed_signature_agreement', 100):>11}{v('frechet_median'):>9}{v('progress_ratio'):>10}{v('cross_track_nm'):>8}{v('commands_per_ship'):>10}{v('repeat_share', 100):>9}")
    if failed:
        L.append(f"   WARNING  {len(failed)} encounter-settings could not be played: " + ", ".join(f"{i} ({x})" for i, x in failed[:6]))
    if len(bad):
        L.append(f"   WARNING  {len(bad)} runs of a method failed (left out of its rows): " + ", ".join(f"{w} {n}" for w, n in bad["who"].value_counts().items()))
    L.append(f"   tables: {base / 'summary.md'}")
    log.info("\n          ".join(L))



def step(workers):
    ARGS.workers = workers
    ARGS.methods = [m for m in os.environ.get("TERN_SCENE_METHODS", "").split(",") if m]     # set by the causal and dec30 runs
    ARGS.redo = forced()
    main()


STEPS = [("scene", step, ["scene_metrics/summary.json"], "whole-scene measures of every run of the test")]
