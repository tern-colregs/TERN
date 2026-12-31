"""
Stage 6 - other methods on the same test, and single encounters in full.

Steps:
    curve     HB-PVO: its response curve fitted on the fit days (the risk at which the crews first act)  -> hbpvo_curve.json
    replay    the other methods (tern.baselines) on the same encounters                    -> base_replay.parquet
    multi     the same methods in the multi-ship world                                    -> base_multi.parquet, base_pairs.parquet
    compare   every method and agent version against the crews: safe passage, compliance with the rules that say
              something countable, number and size of the manoeuvres, distance of the action distribution to the
              crews'; each with a 95 % interval from drawing the validation days again     -> compare.json
    timing    seconds per decision of every method, measured in one process               -> timing.json
    cases     a sample by type of encounter (first of each role, by date) and the agent's closest passages, in full detail: tracks of all
              ships, the crew's commands and planes, 5 draws of the agent with planes, the tracks of the other
              methods, and the multi-ship world                                           -> cases.json

    tern evaluate [--workers 2] [--only curve compare:replay compare:multi compare timing cases] [--force]

replay and multi keep the runs of a method that are in their files already, as long as its settings are the same (they are noted
in base_methods.json): a method added to 'baselines' in configs/run.json is run alone. --force runs every method again.
"""
import json
import os
import pickle
import platform
import time

import numpy as np
import pandas as pd

from tern.config import BASELINES, CASES_PER_KIND, CLOSED, FIT_END, KINDS, KN, MAIN, N_DRAWS, N_TIMING, NM, OUT, PS, US, B
from tern import agent
from tern.baselines import runner as baselines
from tern import metrics
from tern import closed_loop as worlds
from tern.core import plane as ap
from tern.util import forced, log, parallel, progress, read, read_json, repairing, write, write_json

KEY = ["date", "enc"]


def curve(workers):
    """HB-PVO fits its response factor to the risk at which the crew of the give-way ship first acts (its Eq. 4-6). Here: the same
    on the fit days of this study, with the risk TCR as the method computes it (baselines.hb_samples_day). One curve per type of
    encounter (head-on, crossing with the own ship giving way, overtaking another ship); a type with fewer than fit_min_n first
    actions takes the curve of all types."""
    if "hbpvo" not in BASELINES:
        write_json(dict(note="hbpvo is not listed in baselines (configs/run.json)"), "hbpvo_curve")
        return log.info("   hbpvo is not listed in baselines: nothing to fit")
    F = baselines.first_actions(read("changes"))
    rows = []
    for _, r, _ in parallel(baselines.hb_samples_day, [(d, g.to_dict("records")) for d, g in F.groupby("date")], workers, "curve"):
        rows += r
    S = pd.DataFrame(rows)
    write(S, "hbpvo_samples")
    c = B["hbpvo"]
    fitted, every, n = baselines.hb_curves(S, c["fit_min_n"])
    n_all, S = len(S), S[S["role"].isin(baselines.GIVE)]      # the paper fits the curve to the give-way ship
    log.info(f"   {len(F)} encounters of the fit days with a first action; {n_all} with its limiting ship in the scene; {len(S)} of them with the own ship giving way")
    out = dict(fit_end=FIT_END, first_actions=len(F), samples=n_all, give_way=len(S), all=every, published=c["curve"], curve=fitted, n=n, quartiles={}, own_curve={})
    for k in fitted:
        x = S.loc[S["kind"] == k, "tcr"].to_numpy()
        out["own_curve"][k] = n[k] >= c["fit_min_n"]
        out["quartiles"][k] = [round(float(q), 3) for q in np.quantile(x, [.25, .5, .75])] if len(x) else None
        a, b = fitted[k]
        log.info(f"   {k:<10} {len(x):5d} first actions   risk at the action, quartiles {out['quartiles'][k]}   alpha {a:7.2f}  beta {b:6.3f}"
                 f"{'' if out['own_curve'][k] else '  (curve of all types)'}   published: alpha {c['curve'][k][0]}, beta {c['curve'][k][1]}")
    write_json(out, "hbpvo_curve")


def _kept(name, methods, quiet=False):
    """Runs already in <name>.parquet whose method is still listed and has the same settings. Returns (methods to run, rows kept)."""
    f, made = OUT / f"{name}.parquet", (read_json("base_methods").get(name) if (OUT / "base_methods.json").exists() else None)
    if forced() or not f.exists():
        return list(methods), None
    old = pd.read_parquet(f, columns=["who"]) if quiet else pd.read_parquet(f)
    have = set(old["who"])
    if "hbpvo" in methods and "hbpvo" not in have and not (OUT / "hbpvo_curve.json").exists():
        return [m for m in methods if m not in have], None      # asked before the curve is fitted: only what is missing can be said
    same = [m for m in methods if m in have and (made is None or made.get(m) == baselines.settings(m))]
    if not quiet and made is None:
        log.info(f"   {name}.parquet: the settings its methods were run with are not on record; they are taken as unchanged")
    if same and (not quiet or repairing()):                   # kept runs and new runs must be of the same encounters (--repair: those that are not are run again)
        ok = metrics.keep_fit(agent.test_set()[0], [name], set(same), f"{name}.parquet, methods that would be kept", None if quiet else log)
        same = [m for m in same if m in ok]
    if not quiet:
        log.info(f"   {name}.parquet holds {sorted(have)}; kept as they are: {same}; to run: {[m for m in methods if m not in same]}")
    return [m for m in methods if m not in same], old[old["who"].isin(same)]


def _stale(name, methods):
    """For run_steps: the reason why the step has to run although its files exist ('' if there is none)."""
    def why():
        todo = _kept(name, methods(), quiet=True)[0]
        return f"not yet run with the present settings{' on the present test set' if repairing() else ''}: {todo}" if todo else ""
    return why


def _note(name, methods):
    made = read_json("base_methods") if (OUT / "base_methods.json").exists() else {}
    made[name] = {m: baselines.settings(m) for m in methods}
    write_json(made, "base_methods")


def base_runs(world, methods, workers):
    E, _ = agent.test_set()
    if world == "multi":
        E = E[E["group"].isin(CLOSED)]
    rows, pairs = [], []
    for _, r, p, _ in parallel(baselines.day_runs, [(d, g.to_dict("records"), methods, world) for d, g in E.groupby("date")], workers, world):
        rows += r
        pairs += p
    R = pd.DataFrame(rows)
    bad = R[R["error"] != ""]
    log.info(f"   {len(R)} runs; failed: {len(bad)} {bad.groupby('who').size().to_dict() if len(bad) else ''}")
    return R, pd.DataFrame(pairs)


def replay(workers):
    todo, old = _kept("base_replay", list(BASELINES))
    if not todo:
        return log.info("   no method is missing: nothing to run")
    R = base_runs("replay", todo, workers)[0]
    write(R if old is None else pd.concat([old, R], ignore_index=True), "base_replay")
    _note("base_replay", list(BASELINES))


def multi(workers):
    methods = [m for m in BASELINES if m != "keep"]
    todo, old = _kept("base_multi", methods)
    if not todo:
        return log.info("   no method is missing: nothing to run")
    R, P = base_runs("multi", todo, workers)
    if old is not None:
        old_p = read("base_pairs")
        R, P = pd.concat([old, R], ignore_index=True), pd.concat([old_p[old_p["who"].isin(set(old["who"]))], P], ignore_index=True)
    write(R, "base_multi")
    write(P, "base_pairs")
    _note("base_multi", methods)


def compare(workers):
    out = metrics.compare(("crew",) + KINDS + BASELINES)
    metrics.show(out, log)
    write_json(out, "compare")


def timing(workers):
    """Seconds one decision takes, for every method. The runs go one after the other in this process, so that nothing else
    competes for the processor. Encounters: N_TIMING of the groups A and Nin, spread evenly over the validation days."""
    T, _ = agent.test_set()
    T = T[T["group"].isin(["A", "Nin"])].sort_values(KEY)
    T = T.iloc[np.unique(np.linspace(0, len(T) - 1, min(N_TIMING, len(T))).astype(int))]
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    methods = list(KINDS) + [m for m in BASELINES if m != "keep"]
    clocks, days, t0 = {m: [] for m in methods}, sorted(T["date"].unique()), time.time()
    for n, day in enumerate(days, 1):
        D = ap.Day(day)
        for e in T[T["date"] == day].to_dict("records"):
            for m in methods:
                if m in KINDS:
                    agent.run(D, e, agent.Policy(M, m), np.random.default_rng(0), clock=clocks[m])
                else:
                    baselines.run(D, e, m, "replay", clock=clocks[m])
        progress("timing, days", n, len(days), t0, note=f"{sum(len(c) for c in clocks.values())} decisions so far")
    ms = lambda c, q: float(np.quantile(c, q) * 1000)
    out = dict(encounters=len(T), machine=dict(processor=platform.processor() or platform.machine(), system=platform.platform(), cores=os.cpu_count()),
               note="wall time of one decision in one process; the agent decides every 30 s, kvo and ism every 10 s, zvo every 5 s",
               methods={m: dict(decisions=len(c), median_ms=ms(c, .5), mean_ms=float(np.mean(c) * 1000), q95_ms=ms(c, .95), max_ms=ms(c, 1.0)) for m, c in clocks.items() if c})
    for m, r in out["methods"].items():
        log.info(f"   {m:<8} {r['decisions']:6d} decisions   median {r['median_ms']:7.2f} ms   mean {r['mean_ms']:7.2f}   95 % {r['q95_ms']:7.2f}   largest {r['max_ms']:7.1f}")
    write_json(out, "timing")


def case_one(args):
    """Everything about one encounter: the record, the agent (replay and multi-ship world) and the other methods."""
    e, c = args
    item, _ = agent.case_one((e, c, N_DRAWS, (MAIN,)))
    D = ap.Day(e["date"])
    ego, L, psi, U = int(e["ego"]), float(e["L_own"]), np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
    for s in item["crew"]:                                   # the crew's plane with the other ships on their recorded tracks
        if s is not None:
            s["plane_real"] = agent._b64(agent.plane(D, ego, s["k"], L, psi, U, tuple(s["cmd"]), real=True))
            o = D.own(ego, s["k"])
            r = agent.origin_state(*ap.cpa(D, ego, s["k"], L, psi, U, tuple(s["cmd"]), [tuple(s["cmd"]), (0.0, 1.0)], real=True), o[1])
            s["mn_real"], s["tm_real"] = round(r["mn"], 3), round(r["tm"], 1)
    item["other"] = {}
    for m in BASELINES:
        if m == "keep":
            continue
        try:
            out, _, _ = baselines.run(D, e, m, "replay", detail=True)
            item["other"][m] = dict(track=out["track"], acted=out["acted"], k_first=out["k_first"], max_dev=out["max_dev"], min_rng=out["min_rng"] / NM,
                                    evs=out["evs"])
        except Exception as x:                               # a method that fails on one encounter is reported, not hidden
            item["other"][m] = dict(error=repr(x)[:200])
    item["multi"] = worlds.case_one((e, N_DRAWS))[1]
    return item


def cases(workers):
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    E, C = agent.test_set()
    E["id"] = E["date"] + "#" + E["enc"].astype(int).astype(str)
    T = read("turns")[KEY + ["role", "n_band"]].drop_duplicates(KEY)
    E = E.merge(T, on=KEY, how="left")
    A = E[E["group"] == "A"]
    neutral = pd.concat([A[A["n_band"] >= 2].head(3)] + [A[(A["n_band"] == 1) & (A["role"] == r)].head(1) for r in
                        ("HEADON", "CROSS_GIVEWAY", "CROSS_STANDON", "OVERTAKING", "OVERTAKEN")] + [E[E["group"] == "Nin"].head(1)])
    R = metrics.runs()                                       # besides the sample by type: the closest passages of the agent in the replay
    R["id"] = R["date"].astype(str) + "#" + R["enc"].astype(int).astype(str)
    A_, crew = R[R["group"] == "A"], R[R["who"] == "crew"].set_index("id")["mr"]
    close = A_[A_["who"] == MAIN].groupby("id")["mr"].min().sort_values()
    why = {i: "agent_closest" for i in close.index[:CASES_PER_KIND]}
    ids = list(dict.fromkeys(list(neutral["id"]) + list(why)))
    tasks = [(E[E["id"] == i].iloc[0].to_dict(), C[(C["date"] == i.split("#")[0]) & (C["enc"] == int(i.split("#")[1]))].sort_values("i")) for i in ids]
    out = []
    for item in parallel(case_one, tasks, workers, "cases"):
        item["why"] = why.get(item["id"], "neutral sample")
        item["closest"] = dict(crew=float(crew.get(item["id"], np.nan)), agent=float(close.get(item["id"], np.nan)))      # n mile; agent: smallest of its draws
        out.append(item)
    meta = dict(course=PS.tolist(), speed=US.tolist(), side=M["side"])
    (OUT / "cases.json").write_text(json.dumps(dict(meta=meta, cases=out), separators=(",", ":"), default=float), encoding="utf-8")
    log.info(f"   saved cases.json: {len(out)} cases, {(OUT / 'cases.json').stat().st_size / 1e6:.1f} MB")


STEPS = [("curve", curve, ["hbpvo_curve.json"], "HB-PVO: its response curve fitted on the fit days"),
         ("replay", replay, ["base_replay.parquet"], "the other methods on recorded encounters"),
         ("multi", multi, ["base_multi.parquet", "base_pairs.parquet"], "the other methods against themselves"),
         ("compare", compare, ["compare.json"], "all methods against the crews"),
         ("timing", timing, ["timing.json"], "seconds per decision of every method"),
         ("cases", cases, ["cases.json"], "encounters in full detail: a sample by type of encounter and the agent's closest passages")]


def _curve_stale():
    c = read_json("hbpvo_curve")
    return f"the curve was fitted with fit_end {c.get('fit_end')}; fit_end is {FIT_END} now" if c.get("fit_end") != FIT_END else ""


STALE = dict(curve=_curve_stale, replay=_stale("base_replay", lambda: list(BASELINES)), multi=_stale("base_multi", lambda: [m for m in BASELINES if m != "keep"]))
