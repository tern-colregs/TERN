"""
Extra study - the ablations of the paper: what does each table of the crews do?

A version of the agent is four choices (configs/method.json, versions): how it decides to act (table H, probability 1, the network),
how the command is taken (selected on the plane, given by the network), how far the selection opens the distance (the distance D of
the crews, the edge of the band), and how it returns to the plan (table B, probability 1). This study runs the versions of the list
'ablation' through the same two tests as stage validate and puts them beside the versions of that stage, with the same measures
and intervals. The list 'pairs' names versions that differ in one choice; for each pair the summary gives the difference (with the
part - without it) and its 95 % interval. That is the answer to "what does this part do?".

    replay    the ablation versions on the recorded encounters                                      -> abl_replay.parquet
    multi     the ablation versions in the multi-ship closed loop                                   -> abl_multi.parquet, abl_pairs.parquet
    summary   all versions: their choices, safe passage, compliance, likeness, each with a 95 % interval;
              one part at a time: the difference inside every pair; what the crews and the versions do with speed  -> ablation.json

    more      only the versions of the list that are not in those files yet; they are added to them
    need      read only, nothing of the agent is run. On the fit days: the smallest course change that leaves the band at every step
              whose command lies in the band, and how the crews' rate of acting depends on it - and on three things of the history
              that table H does not hold (command away from the plan, an opening turn earlier, time in the band); a trigger on that
              turn, which the agent does not have: where it would fire and what the crews did there; the thresholds of the method
              on the fit days alone; how many feasible blocks of the course row hold two passing sides of one ship; the counts of
              steps in the band. On the validation steps in the band: how often table H and the network act (their level, beside
              the area under the curve). The course rows are kept in need.parquet and read from it the next time  -> need.parquet, need.json

    tern experiments [--workers 2] [--only ablation:replay ablation:multi more ablation:summary need] [--force] [--repair]

Run by 'tern experiments'. Needs stage validate (the summary holds the versions beside those of that stage; the conflict pairs come
from it). The runs of a version are made from the test set, the tables and the network alone. So with --repair, after the files of
stage validate have been made again, the steps replay and multi run only the versions whose runs do not belong to the present test
set and keep the others (without --repair they run every version of the list, as --force does).
A step whose file is older than the file of stage validate of the same test (abl_replay.parquet against replay.parquet, abl_multi.parquet
against multi.parquet) runs again although its file exists: those runs were made before stage validate was run again.
"""
import json
import pickle
import time

import numpy as np
import pandas as pd

from tern import config
from tern import metrics
from tern import network as net
from tern.core import plane as ap
from tern.config import ABLATION, AMPLE_Q, BAND, BIG, DELTA, DU_MIN, FIT_END, GAIN_MIN, GUARD_T, KINDS, KN, NM, OUT, PAIRS, PILOT_DIST, ROOT, TB, DB, TURN_MIN, USET, VERSIONS
from tern.stages.validate import choices, multi_versions, replay_versions
from tern.util import keeps, log, parallel, write, write_json



RUNS_FROM = ("collect", "process", "analyze", "fit")       # the stages the runs of a version are made from: the data, the test set, the tables and the network


def replay(workers):
    replay_versions(ABLATION, "abl_replay", workers, keep=keeps(*RUNS_FROM))      # --repair: only the versions that do not belong to the present test set


def multi(workers):
    multi_versions(ABLATION, "abl_multi", "abl_pairs", workers, keep=keeps(*RUNS_FROM))


def more(workers):
    """Only the versions of the list 'ablation' that are not yet in abl_replay.parquet / abl_multi.parquet, or whose choices have
    changed since they were run, are run; the others are kept. `tern experiments --only more ablation:summary` costs those versions alone."""
    a = replay_versions(ABLATION, "abl_replay", workers, keep=True)
    b = multi_versions(ABLATION, "abl_multi", "abl_pairs", workers, keep=True)
    return False if a is False and b is False else None      # False: nothing was made, the later steps stay as they are


def speed_crews():
    """What the plane offered at the crews' changes of command inside the band (fit days), and what the crews did. Course exit = the
    smallest compliant course change of 5 deg or more that leaves the band; speed exit = the smallest slow-down (steps of the speed
    column) that leaves the band. Needs rows.pkl (stage process, step rows)."""
    if not (OUT / "rows.pkl").exists():
        return None
    C = pd.read_parquet(OUT / "changes.parquet", columns=["date", "enc", "i", "turn", "du", "u0", "m_old", "tau"])
    X = pickle.load(open(OUT / "rows.pkl", "rb")).merge(C, on=["date", "enc", "i"])
    X = X[(X["m_old"] < BAND) & (X["tau"] > 0) & X["date"].isin(config.days("fit"))]
    th, du = [], []
    for r in X.itertuples():
        ok = ap.comply_row(r.role, np.asarray(r.sj_row)) & (np.abs(DELTA) >= TURN_MIN) & (np.asarray(r.m_row, float) >= BAND * NM)
        red = (USET <= r.u0 - DU_MIN + 1e-9) & (np.asarray(r.m_col, float) >= BAND * NM)
        th.append(np.abs(DELTA[ok]).min() if ok.any() else np.nan)
        du.append(r.u0 - USET[red].max() if red.any() else np.nan)
    X = X.assign(th=th, red=du)
    turn = X["turn"].abs() >= TURN_MIN
    slow = (X["du"] <= -DU_MIN) & ~turn
    both = X["th"].notna() & X["red"].notna()
    near = both & (X["red"] < 2 * X["u0"] * np.sin(np.radians(X["th"]) / 2))      # the slow-down is the smaller change of the velocity
    q = lambda x: [float(v) for v in np.quantile(x.dropna(), [.25, .5, .75])] if x.notna().any() else []
    return dict(n=int(len(X)), course_exit=float(X["th"].notna().mean()), speed_exit=float(X["red"].notna().mean()), turned=float(turn.mean()), slowed_alone=float(slow.mean()),
                both=int(both.sum()), both_turned=float(turn[both].mean()), both_slowed=float(slow[both].mean()), course_deg=q(X.loc[both, "th"]), slow_down=q(X.loc[both, "red"]),
                no_course=int(X["th"].isna().sum()), no_course_speed=int((X["th"].isna() & X["red"].notna()).sum()),
                near=int(near.sum()), near_turned=float(turn[near].mean()) if near.any() else None, near_slowed=float(slow[near].mean()) if near.any() else None,
                turns=int(turn.sum()), turns_slower=float((X.loc[turn, "du"] <= -DU_MIN).mean()))


def speed_versions(names):
    """How the versions use speed: their commands inside the replay (course change and speed change of every step)."""
    R = metrics.runs()
    out = {}
    for k in names:
        g = R[(R["who"] == k) & R["evs"].notna()]
        d, u, low = [], [], []
        for evs, mu in zip(g["evs"], g["min_u"] if "min_u" in g else [1.0] * len(g)):
            c0, u0 = 0.0, 1.0
            for _, c, _, _, _, uu in json.loads(evs):
                d.append(abs(c - c0)), u.append(u0 - uu)
                c0, u0 = c, uu
            low.append(mu)
        d, u, low = np.array(d), np.array(u), np.array(low, float)
        sl = u >= DU_MIN - 1e-9
        if len(d):
            out[k] = dict(n=int(len(d)), slower=float(sl.mean()), alone=float((sl & (d < 0.5)).mean()), red_med=float(np.median(u[sl])) if sl.any() else None,
                          red_q90=float(np.quantile(u[sl], .9)) if sl.any() else None, runs_below_08=float(np.nanmean(low < 0.8 - 1e-9)), lowest=float(np.nanmin(low)))
    return out


def speed(names, out):
    """Speed: what the crews do with it, and what the versions that select their command on the plane do with it."""
    c, v = speed_crews(), speed_versions([k for k in names if VERSIONS[k]["take"] == "plane"])
    out["speed"] = dict(crews=c, versions=v)
    pc = lambda x: "-" if x is None else f"{100 * x:.1f}"
    if c:
        log.info(f"   speed. The crews' changes of command inside the band, fit days (n {c['n']}): a compliant course change leaves the band in {pc(c['course_exit'])} %, slowing down in {pc(c['speed_exit'])} %; "
                 f"the crew turned in {pc(c['turned'])} %, slowed down alone in {pc(c['slowed_alone'])} %")
        log.info(f"      where both leave the band (n {c['both']}): the crew turned in {pc(c['both_turned'])} %, slowed down alone in {pc(c['both_slowed'])} %; smallest course change, quartiles {c['course_deg']} deg; "
                 f"smallest slow-down, quartiles {[round(x, 2) for x in c['slow_down']]} of the plan speed")
        log.info(f"      where the slow-down is the smaller change of the velocity (n {c['near']}): turned {pc(c['near_turned'])} %, slowed down alone {pc(c['near_slowed'])} %; "
                 f"no compliant course change leaves the band: {c['no_course']}, of these slowing down does: {c['no_course_speed']}; turns that also lose 5 % of the speed or more: {pc(c['turns_slower'])} % of {c['turns']}")
    log.info("   version      | commands | with a slow-down (%) | slow-down alone (%) | reduction: median, 90th pct | runs below 0.8 of the plan speed (%) | lowest speed ratio")
    for k, r in v.items():
        red = "-" if r["red_med"] is None else f"{r['red_med']:.2f}, {r['red_q90']:.2f}"
        log.info(f"   {k:<12} | {r['n']} | {pc(r['slower'])} | {pc(r['alone'])} | {red} | {pc(r['runs_below_08'])} | {r['lowest']:.2f}")


def summary(workers):
    names = tuple(dict.fromkeys(KINDS + ABLATION))
    out = metrics.compare(("crew",) + names, pairs=PAIRS)
    out["versions"] = {k: choices(k) for k in names}
    out["order"] = list(names)
    R = metrics.runs()                                       # paired runs: two versions on the same day, encounter and seed
    for p in out["pairs"]:
        a, b = (R.loc[R["who"] == w, ["date", "enc", "draw", "k_first"]] for w in (p["a"], p["b"]))
        m = a.merge(b, on=["date", "enc", "draw"], suffixes=("_a", "_b"))
        if len(m):                                           # same_first: both make their first action at the same step, or neither acts
            p.update(paired_runs=int(len(m)), same_first=float((m["k_first_a"] == m["k_first_b"]).mean()))
    metrics.show(out, log)
    log.info("   version         | when    take    open    back")
    for k, v in out["versions"].items():                     # open applies to a command selected on the plane
        log.info(f"   {k:<15} | {v['when']:<7} {v['take']:<7} {v['open'] if v['take'] == 'plane' else '-':<7} {v['back']}")
    log.info("   one part at a time: difference (with the part - without it), 95 % interval; an interval that excludes 0 is a real difference")
    f = lambda p, k, m=100, n=1: f"{m * p['diff'][k]:+.{n}f} [{m * p['ci'][k][0]:+.{n}f}, {m * p['ci'][k][1]:+.{n}f}]" if k in p["diff"] else "-"
    for p in out["pairs"]:
        log.info(f"   {p['part']:<50} {p['a'] + ' - ' + p['b']:<24} replay <0.1: {f(p, 'mrA_lt01')}   pairs <0.2: {f(p, 'pair_lt02')}   Rule 15: {f(p, 'rule15')}   "
                 f"commands compliant: {f(p, 'cmd_ok')}   acts though the crew did not: {f(p, 'act_Nin')}   energy: {f(p, 'energy', 1, 3)}"
                 + (f"   same first step in {100 * p['same_first']:.1f} % of {p['paired_runs']} paired replays" if "same_first" in p else ""))
    # the ablations of the paper as one table of levels (the lines above hold the differences to the agent and their intervals)
    lv = lambda r, k, m=100, n=1: f"{m * r[k]:.{n}f} [{m * r['ci'][k][0]:.{n}f}, {m * r['ci'][k][1]:.{n}f}]" if k in r and k in r.get("ci", {}) else (f"{m * r[k]:.{n}f}" if k in r else "-")
    log.info("   the ablations of the paper, one row per version: closed loop, pairs < 0.2 n mile (%) | commands compliant (%) | replay A, median distance (n mile) | "
             "replay A, turn per n mile (deg) | replay Nin, turn per n mile (deg) | replay: runs with an action in A / Nin / Nout (%) | replay A: avoidance commands per run | "
             "of the acting runs of A: returned to the plan (%), two avoidance commands or more (%), left the plan again after a return (%)")
    for k in names:
        r = out["rows"].get(k)
        if r is None:
            continue
        act = R[(R["who"] == k) & (R["group"] == "A") & (R["acted"] == 1)]
        r["back_A"] = float((act["back"] > 0).mean()) if len(act) else None       # of the acting replay runs of group A: with a return to the plan,
        r["twice_A"] = float((act["n_steps"] >= 2).mean()) if len(act) else None  # with two avoidance commands or more,
        r["again_A"] = float(act["evs"].map(_again).mean()) if len(act) else None  # and with an avoidance command given from the plan after the first one
        sh = lambda v: "-" if v is None else f"{100 * v:.1f}"
        log.info(f"   {k:<15} | {lv(r, 'pair_lt02')} | {lv(r, 'cmd_ok')} | {r['mrA'][2]:.3f} | {lv(r, 'pi_A', 1, 2)} | {lv(r, 'pi_Nin', 1, 2)} | "
                 f"{100 * r['act']['A']:.1f} / {100 * r['act']['Nin']:.1f} / {100 * r['act']['Nout']:.1f} | {r['n_A']:.2f} | {sh(r['back_A'])}, {sh(r['twice_A'])}, {sh(r['again_A'])}")
    log.info("   the same counts for every controlled ship of the closed loop, with intervals, and the progress along the plan and the whole-scene distances: tern evaluate --only scene")
    speed(names, out)
    write_json(out, "ablation")


NEED_BINS, NEED_NAMES = [0, 5, 8, 10, 13, 20, 40, 60.5], ["below 5", "5-8", "8-10", "10-13", "13-20", "20-40", "40-60"]      # deg; the last class: no command of the row leaves


def need_day(day):
    """One fit day: at every step whose command in force lies in the band (limiting ship approaching), the course row centred on that
    command and, read on it, the smallest course change that leaves the band - among the compliant changes if one of them leaves it
    (plane.need), and among all changes."""
    t0 = time.time()
    S = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "ego", "k", "cmd_dpsi", "cmd_u", "m", "tau", "role"], filters=[("date", "==", day)])
    S = S[(S["m"] < BAND * NM) & (S["tau"] > 0)]
    if not len(S):
        return day, [], time.time() - t0
    E = pd.read_parquet(ROOT / day / "encounters.parquet").set_index("enc")
    D, n, rows = ap.Day(day), len(DELTA), []
    for r in S.itertuples():
        e = E.loc[r.enc]
        res = ap.cpa(D, r.ego, int(r.k), e["L_own"], np.radians(e["psi_plan"]), e["U_plan_kn"] * KN, (r.cmd_dpsi, r.cmd_u), [(r.cmd_dpsi + x, r.cmd_u) for x in DELTA])
        if res is None or res[1] is None:
            continue
        tg, sim = res
        dm, tm = sim["dmin"][:, n // 2], sim["tmin"][:, n // 2]
        app = np.flatnonzero(tm > 0)
        if not len(app):
            continue
        j = int(app[np.argmin(dm[app])])
        role = r.role                                        # the type of encounter of the step (it depends on the steps before)
        m_row = ap.field(sim).min(axis=0)
        rows.append(dict(date=day, enc=r.enc, k=int(r.k), role_now=role, need=ap.need(m_row, ap.comply_row(role, sim["lab"][j]), BAND), need_any=ap.need(m_row, None, BAND)))
    return day, rows, time.time() - t0


def need(workers):
    """Read only. (1) Does the crews' rate of acting depend on the turn needed, beyond what the table H already holds (distance, TCPA,
    type)? For every step in the band of the fit days: the smallest compliant course change that leaves the band. The rate of opening
    turns is counted by class of that turn, and held against the rate the table H expects for the same steps. (2) A trigger the agent
    does not have, 'act once the turn needed reaches an ordinary turn of the crews': when would it fire, and what did the crews do there?
    (3) The three thresholds whose analyses read all days, on the fit days alone.
    (4) Feasible blocks of the course row at the crews' opening turns: in how many is some ship passed on both sides?
    (5) The level of table H and of the network on the validation steps in the band (when_level).
    (6) The counts of the fit days the data table of the manuscript holds: steps in the band and reference steps, each with its opening turns."""
    days = config.days("fit")
    have = OUT / "need.parquet"
    if have.exists() and have.stat().st_mtime > (OUT / "steps.parquet").stat().st_mtime:
        N = pd.read_parquet(have)                           # the course rows take minutes, the counts below seconds: the rows are kept
        log.info(f"   the turn needed at {len(N)} steps is read from need.parquet (delete that file to compute the course rows again)")
    else:
        log.info(f"   the course row at every step in the band: {len(days)} fit days")
        N = pd.DataFrame([r for _, rr, _ in parallel(need_day, days, workers, "turn needed, fit days") for r in rr])
        write(N, "need")
    S = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "k", "acted", "ev_i", "dev", "m", "tau", "role"])
    S = S[S["date"].astype(str) <= FIT_END]
    C = pd.read_parquet(OUT / "changes.parquet", columns=["date", "enc", "i", "turn", "gain_j"]).rename(columns={"i": "ev_i"})
    S = S.merge(C, on=["date", "enc", "ev_i"], how="left").sort_values(["date", "enc", "k"]).reset_index(drop=True)
    S["y"] = ((S["acted"] == 1) & (S["turn"].abs() >= TURN_MIN) & (S["gain_j"] > GAIN_MIN)).astype(int)        # the crew makes an opening turn at this step
    S["before"] = S.groupby(["date", "enc"])["y"].cumsum() - S["y"]                                            # opening turns of this encounter before this step (in the band or not)
    y, band, ref = S["y"].to_numpy(), band_steps(S), ((S["m"] / NM).fillna(9.0).between(0.5, 1.0, inclusive="left")).to_numpy()
    fit_band = dict(steps=int(band.sum()), turns=int(y[band].sum()), ref_steps=int(ref.sum()), ref_turns=int(y[ref].sum()))       # reference steps: DCPA of 0.5 to 1 n mile, the background of table H
    X = N.merge(S, on=["date", "enc", "k"]).sort_values(["date", "enc", "k"]).reset_index(drop=True)
    X["mn"], X["tm"] = X["m"] / NM, X["tau"] / 60
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    d, t = np.digitize(X["mn"], DB) - 1, np.digitize(X["tm"], TB) - 1
    X["exp"] = [M["when_type"].get((a, b, r), M["when_pool"].get((a, b), M["when_base"])) for a, b, r in zip(d, t, X["role"])]      # what the table H expects at this step
    theta = {q: float(np.quantile(M["steps"], q)) for q in (0.5, AMPLE_Q)}
    X["c"] = pd.cut(X["need"].clip(upper=60.25), NEED_BINS, labels=NEED_NAMES, right=False).astype(object)
    X.loc[~np.isfinite(X["need"]), "c"] = "no exit"
    cell = lambda g: dict(n=int(len(g)), turns=int(g["y"].sum()), per100=float(100 * g["y"].mean()), expected=float(100 * g["exp"].mean()),
                          ratio=float(g["y"].sum() / g["exp"].sum()) if g["exp"].sum() > 0 else None)
    by_need = {k: cell(X[X["c"] == k]) for k in NEED_NAMES + ["no exit"] if (X["c"] == k).any()}
    th = theta[AMPLE_Q]
    big = X["need"] >= th
    tcpa = pd.cut(X["tm"], TB, right=False)
    by_tcpa = [dict(tcpa=str(k), below=cell(g[~big.loc[g.index]]), above=cell(g[big.loc[g.index]])) for k, g in X.groupby(tcpa, observed=True)]
    by_role = {k: dict(below=cell(g[~big.loc[g.index]]), above=cell(g[big.loc[g.index]])) for k, g in X.groupby("role") if k}
    # three things of the history that table H does not hold: is the command in force away from the plan; has the crew made an opening
    # turn earlier in this encounter; how long has the command been in the band without a break (steps of 30 s)
    by_dev = {name: cell(X[X["dev"].astype(bool) == v]) for name, v in (("on the plan", False), ("away from the plan", True))}
    by_before = {name: cell(X[(X["before"] > 0) == v]) for name, v in (("no opening turn so far", False), ("an opening turn earlier", True))}
    g = X.groupby(["date", "enc"])["k"]
    run = ((g.diff().fillna(99) > 3)).cumsum()                                                                # a new stay in the band: the step before was not in it
    X["stay"] = X.groupby(run).cumcount() + 1
    stay = pd.cut(X["stay"], [0, 2, 4, 8, 12, 20, 30, 10 ** 6], labels=["0.5-1", "1.5-2", "2.5-4", "4.5-6", "6.5-10", "10.5-15", "over 15"])
    by_stay = {str(k): cell(v) for k, v in X.groupby(stay, observed=True)}
    # when the rule would fire: the first step of an encounter at which the turn needed reaches theta
    first = X[big].groupby(["date", "enc"]).first()
    acted = X[X["y"] == 1].groupby(["date", "enc"])["k"].first()
    fk = first["k"].to_frame("k_rule").join(acted.rename("k_crew"), how="left")
    q = lambda x: [float(v) for v in np.quantile(x, [.25, .5, .75])] if len(x) else []
    fire = dict(theta=th, encounters_in_band=int(X.groupby(["date", "enc"]).ngroups), fires=int(len(first)), steps_above=float(big.mean()), tcpa=q(first["tm"]), dcpa=q(first["mn"]),
                crew_acted_before=float((fk["k_crew"] < fk["k_rule"]).mean()), crew_acted_after=float((fk["k_crew"] >= fk["k_rule"]).mean()), crew_never=float(fk["k_crew"].isna().mean()),
                tcpa_crews=[M["act_time"]["q25"], M["act_time"]["q50"]])
    # the thresholds whose analyses read all days, on the fit days alone
    T = pd.read_parquet(OUT / "turns.parquet")
    T = T[T["fit"] & T["opens"]]
    late = [dict(tcpa=str(k), n=int(len(g)), need=float(g["req"].median()), turn=float(g["aturn"].median()), leaves=float((g["D_act"] >= BAND).mean()))
            for k, g in T.groupby(pd.cut(T["tau"], [0, 3, 6, 9, 12, 15, 20, 30.01], right=False), observed=True)]
    P = pd.read_parquet(OUT / "pairs.parquet")
    P = P[P["date"].astype(str) <= FIT_END]
    close = P[P["d"] < PILOT_DIST]
    pairs = dict(pairs=int(len(P)), within=int(len(close)), pilot=int((close["type"] == "pilot").sum()), large=int(close["type"].isin(BIG).sum()))
    comply = blocks = None
    if (OUT / "rows.pkl").exists():
        R = pickle.load(open(OUT / "rows.pkl", "rb"))[["date", "enc", "i", "m_row", "sj_row", "s_near", "t_near"]]
        # feasible blocks of the course row at the crews' opening turns: a block = neighbouring commands outside the band. Does one block
        # hold one passing side of every ship? Ships read: those that come within 1 n mile under some command of the row and are still
        # approaching. A ship 'passed on both sides' has commands of either side in the same block (commands that do not pass it are left out).
        nb = mixed = ships = ship_mixed = 0
        Y = T.merge(R, on=["date", "enc", "i"])
        for r in Y.itertuples():
            edge = np.diff(np.r_[False, np.asarray(r.m_row, float) >= BAND * NM, False].astype(int))
            sn = np.asarray(r.s_near)[np.asarray(r.t_near) > 0] if len(r.s_near) else np.zeros((0, len(DELTA)), int)
            for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):
                both = [bool((x[a:b] > 0).any() and (x[a:b] < 0).any()) for x in sn]
                nb, mixed, ships, ship_mixed = nb + 1, mixed + any(both), ships + len(both), ship_mixed + sum(both)
        blocks = dict(rows=int(len(Y)), blocks=int(nb), mixed=int(mixed), share=float(mixed / nb) if nb else None, ships=int(ships), ships_mixed=int(ship_mixed))
        Y = T[(T["m_old"] < BAND) & T["role"].isin(metrics.NAMED)].merge(R, on=["date", "enc", "i"])
        z = len(DELTA) // 2
        ok = [ap.comply_row(r.role, np.asarray(r.sj_row)) for r in Y.itertuples()]
        crew = np.array([o[z + int(np.clip(round(r.turn), -z, z))] for o, r in zip(ok, Y.itertuples())], bool)
        could = np.array([((np.asarray(r.m_row, float) >= BAND * NM) & o & (DELTA != 0)).any() for o, r in zip(ok, Y.itertuples())], bool)
        comply = dict(n=int(len(Y)), all=float(crew.mean()), possible=float(could.mean()), when_possible=float(crew[could].mean()))
    level = when_level(M, C, workers)
    out = dict(steps=int(len(X)), turns=int(X["y"].sum()), theta=theta, quantile=AMPLE_Q, by_need=by_need, by_tcpa=by_tcpa, by_role=by_role, by_dev=by_dev, by_before=by_before, by_stay=by_stay, fire=fire,
               fit_only=dict(late=late, pairs=pairs, comply=comply, blocks=blocks, guard_tcpa=GUARD_T, pilot_dist=PILOT_DIST), level=level, fit_band=fit_band)
    write_json(out, "need")
    log.info(f"   fit days: {fit_band['steps']} steps in the band with {fit_band['turns']} opening turns of the crews; {fit_band['ref_steps']} reference steps (DCPA 0.5 to 1 n mile) with {fit_band['ref_turns']}")
    log.info(f"   the course row was read at {out['steps']} of these steps ({out['turns']} opening turns). Turn needed = smallest compliant course change that leaves the band")
    log.info("   turn needed (deg) |   steps | turns per 100 steps | table H expects | crews / table")
    for k, v in by_need.items():
        log.info(f"   {k:>17} | {v['n']:>7} | {v['per100']:>19.2f} | {v['expected']:>15.2f} | {v['ratio'] if v['ratio'] is None else round(v['ratio'], 2)}")
    log.info(f"   an ordinary turn of the crews: median {theta[0.5]:.1f} deg, quantile {AMPLE_Q} = {th:.1f} deg (theta). Steps with a turn needed of theta or more: {100 * fire['steps_above']:.1f} %")
    log.info("   TCPA (min) | below theta: steps, per 100, crews / table | theta or more: steps, per 100, crews / table")
    f = lambda v: f"{v['n']:>6}, {v['per100']:5.2f}, {'-' if v['ratio'] is None else format(v['ratio'], '.2f')}"
    for r in by_tcpa:
        log.info(f"   {r['tcpa']:>10} | {f(r['below'])} | {f(r['above'])}")
    log.info(f"   the rule 'act once the turn needed reaches theta' would fire in {fire['fires']} of {fire['encounters_in_band']} encounters with steps in the band; "
             f"at its first firing: TCPA quartiles {[round(v, 1) for v in fire['tcpa']]} min, DCPA quartiles {[round(v, 2) for v in fire['dcpa']]} n mile "
             f"(the crews' opening turns: TCPA lower quartile {fire['tcpa_crews'][0]:.1f}, median {fire['tcpa_crews'][1]:.1f} min)")
    log.info(f"      in these encounters the crew had made an opening turn before that step in {100 * fire['crew_acted_before']:.1f} %, made one at or after it in {100 * fire['crew_acted_after']:.1f} %, "
             f"made none in {100 * fire['crew_never']:.1f} %")
    for title, tab in (("command in force", by_dev), ("earlier in the encounter", by_before), ("time in the band so far (min)", by_stay)):
        log.info(f"   {title:>30} |   steps | turns per 100 steps | table H expects | crews / table")
        for k, v in tab.items():
            log.info(f"   {k:>30} | {v['n']:>7} | {v['per100']:>19.2f} | {v['expected']:>15.2f} | {'-' if v['ratio'] is None else format(v['ratio'], '.2f')}")
    log.info(f"   thresholds on the fit days alone. Last moment ({GUARD_T} min): TCPA class, opening turns, turn needed (median), crews' turn (median), share that leaves the band")
    for r in late:
        log.info(f"      {r['tcpa']:>12} | {r['n']:>5} | {r['need']:5.1f} | {r['turn']:5.1f} | {100 * r['leaves']:5.1f} %")
    log.info(f"      pairs within {PILOT_DIST} n mile: {pairs['within']} of {pairs['pairs']} (pilot boats {pairs['pilot']}, large vessels {pairs['large']})")
    if comply:
        log.info(f"      crews' opening turns in the band where a rule names the side (n {comply['n']}): compliant {100 * comply['all']:.1f} %; a compliant way out existed in "
                 f"{100 * comply['possible']:.1f} %; compliant where it existed {100 * comply['when_possible']:.1f} %")
    if blocks and blocks["blocks"]:
        log.info(f"      feasible blocks of the course row at the crews' opening turns: {blocks['blocks']} blocks on {blocks['rows']} rows; in {blocks['mixed']} of them "
                 f"({100 * blocks['share']:.1f} %) some ship is passed on one side by some commands of the block and on the other side by others: a block is not one passing order")
    if level:
        name = dict(table="table H", net="network")
        log.info(f"   the sources of the moment on the {level['steps']} validation steps in the band (per 100 steps): crews {100 * level['crews']:.2f} opening turns; "
                 + "; ".join(f"{name[q]} {100 * level[q]:.2f} (before its background {100 * level[q + '_raw']:.2f})" for q in level["sources"]))
        log.info("      TCPA (min) |  steps | crews | " + " | ".join(name[q] for q in level["sources"]))
        for r in level["by_tcpa"]:
            log.info(f"      {r['tcpa']:>10} | {r['n']:>6} | {100 * r['crews']:5.2f} | " + " | ".join(f"{100 * r[q]:{len(name[q])}.2f}" for q in level["sources"]))
        log.info(f"      chance that no draw hits during a whole stay in the band, mean over {level['encounters']} encounters: "
                 + ", ".join(f"{name[q]} {100 * level['none_' + q]:.1f} %" for q in level["sources"]))


def band_steps(S):
    """The steps of S whose command in force lies in the band with the limiting ship approaching and at most 30 min away, and a type of
    encounter towards it: the steps on which the level of table H and of the network is counted."""
    return ((S["m"] < BAND * NM) & (S["tau"] > 0) & (S["tau"] <= 1800) & (S["role"] != "")).to_numpy()


def when_level(M, C, workers):
    """The level of the two sources of the moment. On the validation steps whose command lies in the band: opening turns of the crews
    per step, and the mean probability to act of table H and of the network, each after its background is taken off (what the agent
    and the network draw with). The area under the ROC curve compares how the sources rank the steps; this compares how often they
    act. None if no network was trained."""
    if not M.get("net"):
        return None
    S = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "ego", "k", "cmd_dpsi", "cmd_u", "acted", "ev_i", "m", "tau", "role"])
    S = S[S["date"].astype(str) > FIT_END]
    S = S[band_steps(S)]
    if not len(S):
        return None
    S = S.merge(C, on=["date", "enc", "ev_i"], how="left").sort_values(["date", "enc", "k"]).reset_index(drop=True)
    y = ((S["acted"] == 1) & (S["turn"].abs() >= TURN_MIN) & (S["gain_j"] > GAIN_MIN)).to_numpy(float)
    d, t = np.digitize(S["m"] / NM, DB) - 1, np.digitize(S["tau"] / 60, TB) - 1
    raw_h = np.array([M["when_type"].get((a, b, r), M["when_pool"].get((a, b), M["when_base"])) for a, b, r in zip(d, t, S["role"])])
    log.info(f"   the level of table H and of the network: {len(S)} validation steps in the band")
    z = net.step_logits(M["net"], S, workers, "scenes of the validation steps")
    raw = dict(table=raw_h, net=1 / (1 + np.exp(-z)))
    bg = dict(table=M["when_bg"], net=M["net"]["bg"])
    p = {k: np.maximum(raw[k] - bg[k], 0.0) for k in raw}                                           # what the versions draw with
    cut = pd.cut(S["tau"] / 60, [0, 3, 6, 9, 12, 15, 20, 30.01], right=False)
    by = [dict(tcpa=str(k), n=int(len(ii)), crews=float(y[ii].mean()), **{q: float(v[ii].mean()) for q, v in p.items()}) for k, ii in S.groupby(cut, observed=True).indices.items()]
    stay = S.assign(**{q: 1 - v for q, v in p.items()}).groupby(["date", "enc"])[list(p)].prod()    # no draw hits during the whole stay in the band
    out = dict(steps=int(len(S)), encounters=int(len(stay)), crews=float(y.mean()), by_tcpa=by, sources=list(p))
    for q in p:
        out.update({q: float(p[q].mean()), q + "_raw": float(raw[q].mean()), q + "_bg": float(bg[q]), "none_" + q: float(stay[q].mean())})
    return out


def _again(evs):
    """Did the run leave the plan again after it had come back? Every avoidance command of a run notes whether the command in force was
    off the plan when it was given (evs, fifth entry: 1 = off the plan). A second command given from the plan means that the ship had
    returned to the plan in between and turns away again."""
    try:
        return sum(1 for e in json.loads(evs) if int(e[4]) == 0) >= 2
    except (TypeError, ValueError, IndexError):
        return False


def _older(name, ref):
    """For STALE: a reason to run a step although its files exist. The runs of this study are put beside the runs of stage validate. A file of
    the study that is older than the file of stage validate of the same test was made before that stage was run again (by another version of
    the code, or with other tables): its runs are out of date. This is the case after a command that was stopped inside this study."""
    def why():
        f, g = OUT / f"{name}.parquet", OUT / f"{ref}.parquet"
        old = f.exists() and g.exists() and f.stat().st_mtime < g.stat().st_mtime
        return f"{name}.parquet is older than {ref}.parquet: its runs were made before stage validate was run again" if old else ""
    return why


STALE = dict(replay=_older("abl_replay", "replay"), multi=_older("abl_multi", "multi"))
NEEDS = ("collect", "process", "analyze", "fit", "validate")       # the stages this study reads from; a step of stage compare does not make it run again
STEPS = [("replay", replay, ["abl_replay.parquet"], "the ablation versions on recorded encounters"),
         ("multi", multi, ["abl_multi.parquet", "abl_pairs.parquet"], "the ablation versions in the multi-ship closed loop"),
         ("more", more, [], "versions of the list that have not been run yet"),
         ("summary", summary, ["ablation.json"], "all versions side by side"),
         ("need", need, ["need.parquet", "need.json"], "read only: the turn needed at the steps in the band of the fit days, and the thresholds on the fit days alone")]
