"""
Passing outcomes by the own ship's recorded role (paper Table 10) and stand-on maintenance by competing roles (paper Table 12),
from the replay result files of a run. Every threshold is read from configs/method.json (turn_min_deg, du_min), so the tables
follow the same definition of a change of command as the agent, the crews' records and the other methods.

Sample: replay runs of the groups A and Nin (2,072 encounters). Reference target of an encounter = the conflict ship that comes
closest to the own ship if the own ship keeps its plan (crew row: wind_plan), among the ships also measured on the crews' track;
it is fixed for every method and run (as metrics.ways). The role is the own ship's recorded COLREGs role towards that ship.

Measures (one value per run):
  HO   port-to-port: the summed change of bearing of the reference target is negative (anticlockwise)      (Rule 14)
  GW   no crossing ahead: the same sign                                                                     (Rule 15)
  OT   closest distance to the reference target below 0.1 n mile
  SO   maintain: no course change and no speed change during the run;  first turn to port among the runs with a turn (Rule 17 c)
  OV   maintain: as SO
  maintain, methods: the run issued no command away from the plan (n_steps = 0). A command is counted when it changes the course
                 by turn_min_deg or the speed ratio by du_min (agent.py, baselines.py, both read configs/method.json)
  maintain, crews: no rebuilt set-point in the run window departs from the plan by turn_min_deg in course or by du_min in speed
  course kept:   the largest course offset from the plan stays below turn_min_deg (a second, course-only column)
Table 12 splits the SO encounters by the other conflict ships of the encounter (the ships measured under the kept plan): none;
at least one towards which the own ship has a give-way role (HO, GW or OT); others only.
Weights: every encounter weighs the same, its runs share the weight. Intervals: the test days drawn with replacement (--boot
times, the same draws for every method); differences method - crews on the same draws.

Usage:
  tern experiments --only roles
  python experiments/outcomes_by_role.py --du 0.05      with the speed threshold of the first draft (reproduces its Tables 10 and 12)
Writes results/<run>/role_outcomes.json and role_outcomes.csv, and prints both tables.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from _common import RESULTS, RUN, config          # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
ROLES = [("HEADON", "HO", "port"), ("CROSS_GIVEWAY", "GW", "port"), ("OVERTAKING", "OT", "close"), ("CROSS_STANDON", "SO", "keep"),
         ("CROSS_STANDON", "SO", "first_port"), ("OVERTAKEN", "OV", "keep")]
GIVE = {"HEADON", "CROSS_GIVEWAY", "OVERTAKING"}
NAMES = dict(crew="Crew record", agent="TERN", agent_like="TERN, band edge", net="Network", kvo="KVO", zvo="ZVO", ism="ISM",
             hbpvo="HB-PVO (refitted)", hbpvo_pub="HB-PVO (published)", sbmpc="SB-MPC", keep="Keep plan", act_now="Acts at once",
             return_now="Returns when allowed")
ORDER = ["crew", "agent", "agent_like", "net", "kvo", "zvo", "ism", "hbpvo", "hbpvo_pub", "sbmpc", "keep", "act_now", "return_now"]


def load_runs(out):
    """Replay runs as metrics.runs: the stages' replay file, the ablation versions it does not hold, the other methods."""
    R = pd.read_parquet(out / "replay.parquet")
    if (out / "abl_replay.parquet").exists():
        A = pd.read_parquet(out / "abl_replay.parquet")
        R = pd.concat([R, A[(A["who"] != "crew") & ~A["who"].isin(R["who"].unique())]], ignore_index=True)
    if (out / "base_replay.parquet").exists():
        B = pd.read_parquet(out / "base_replay.parquet")
        R = pd.concat([R, B[B["error"] == ""] if "error" in B else B], ignore_index=True)
    return R[R["group"].isin(["A", "Nin"])].copy()


def reference(R):
    """(date, enc) -> (reference target, role towards it, roles of every conflict ship), from the crews' rows."""
    ref = {}
    for r in R[R["who"] == "crew"].itertuples():
        if not (isinstance(r.wind_plan, str) and isinstance(r.wind, str)):
            continue
        wp, wc = json.loads(r.wind_plan), json.loads(r.wind)
        m = min((m for m in wp if m in wc), key=lambda m: wp[m][1], default=None)
        roles = json.loads(r.roles) if isinstance(r.roles, str) else {}
        if m is not None:
            ref[(r.date, int(r.enc))] = (m, roles.get(m, ""), {k: roles.get(k, "") for k in wp})
    return ref


def crew_changes(out, R, turn_min, du):
    """(date, enc) -> (course changed, speed changed) of the crews' rebuilt set-points inside the run window."""
    C = pd.read_parquet(out / "changes.parquet", columns=["date", "enc", "k_d", "dpsi", "u"])
    E = pd.read_parquet(out / "encounters.parquet", columns=["date", "enc", "k_end"])
    C = C.merge(E, on=["date", "enc"])
    C = C[C["k_d"] <= C["k_end"]]
    g = C.groupby(["date", "enc"])
    crs = (g["dpsi"].apply(lambda s: bool((s.abs() >= turn_min - 1e-9).any()))).to_dict()
    spd = (g["u"].apply(lambda s: bool(((s - 1).abs() >= du - 1e-9).any()))).to_dict()
    return {(d, int(e)): (crs[(d, e)], spd[(d, e)]) for (d, e) in crs}


def run_rows(R, ref, crew_ch, turn_min):
    rows = []
    for r in R.itertuples():
        key = (r.date, int(r.enc))
        if key not in ref or not isinstance(r.wind, str):
            continue
        m, role, roles = ref[key]
        w = json.loads(r.wind).get(m)
        if w is None:
            continue
        crs = bool(np.isfinite(r.max_dev) and r.max_dev >= turn_min - 1e-9)
        if r.who == "crew":
            c, s = crew_ch.get(key, (False, False))
            keep = not (crs or c or s)
        else:
            keep = int(r.n_steps) == 0
        t = getattr(r, "turn_first", np.nan)
        t = int(t) if np.isfinite(t) else int(r.side_first)
        others = [k for k in roles if k != m]
        multi = "1 target" if not others else ("Multi, +GW" if any(roles[k] in GIVE for k in others) else "Multi, no GW")
        rows.append(dict(date=r.date, enc=int(r.enc), who=r.who, draw=int(r.draw), role=role, port=float(w[0] < 0),
                         close=float(w[1] < 0.1), keep=float(keep), keep_course=float(not crs),
                         turned=float(t != 0), first_port=float(t == -1), multi=multi))
    X = pd.DataFrame(rows)
    X["w"] = 1.0 / X.groupby(["date", "enc", "who"])["draw"].transform("size")
    return X


def table(X, measures, boot, seed):
    """measures: [(column label, role filter, numerator, denominator or None, row filter or None)] -> rows with value and interval."""
    days = np.array(sorted(X["date"].unique()))
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(days), len(days)) for _ in range(boot)]
    out = {}
    for lab, role, num, den, filt in measures:
        Y = X[X["role"] == role] if role else X
        if filt:
            Y = Y[Y["multi"] == filt]
        n_enc = Y[Y["who"] == "crew"][["date", "enc"]].drop_duplicates().shape[0]
        per = {}
        for who, G in Y.groupby("who"):
            a = (G["w"] * G[num]).groupby(G["date"]).sum().reindex(days, fill_value=0).to_numpy()
            b = (G["w"] * (G[den] if den else 1.0)).groupby(G["date"]).sum().reindex(days, fill_value=0).to_numpy()
            per[who] = (a, b)
        res = {}
        for who, (a, b) in per.items():
            val = a.sum() / b.sum() if b.sum() > 0 else np.nan
            bs = np.array([a[d].sum() / b[d].sum() if b[d].sum() > 0 else np.nan for d in draws])
            r = dict(value=100 * val, lo=100 * np.nanpercentile(bs, 2.5), hi=100 * np.nanpercentile(bs, 97.5), n_den=float(b.sum()))
            if who != "crew" and "crew" in per:
                ca, cb = per["crew"]
                dif = np.array([a[d].sum() / b[d].sum() - ca[d].sum() / cb[d].sum() if b[d].sum() > 0 and cb[d].sum() > 0 else np.nan
                                for d in draws])
                r.update(diff=100 * (val - ca.sum() / cb.sum()), diff_lo=100 * np.nanpercentile(dif, 2.5), diff_hi=100 * np.nanpercentile(dif, 97.5))
            res[who] = r
        out[lab] = dict(encounters=n_enc, methods=res)
    return out


def show(T, title):
    labs = list(T)
    whos = [w for w in ORDER if any(w in T[l]["methods"] for l in labs)]
    print(f"\n{title}")
    print(f"{'':22s}" + "".join(f"{l:>16s}" for l in labs))
    for w in whos:
        print(f"{NAMES.get(w, w):22s}" + "".join(f"{T[l]['methods'][w]['value']:16.1f}" if w in T[l]["methods"] and np.isfinite(T[l]['methods'][w]['value'])
                                                 else f"{'--':>16s}" for l in labs))
    print(f"{'Encounters':22s}" + "".join(f"{T[l]['encounters']:16d}" for l in labs))
    for l in labs:
        r = T[l]["methods"].get("agent", {})
        if "diff" in r:
            print(f"   TERN - crews, {l}: {r['diff']:+.1f} pp [{r['diff_lo']:+.1f}, {r['diff_hi']:+.1f}]")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--out", help="folder of the run's result files (default: results/<run>)")
    ap.add_argument("--du", type=float, help="smallest speed change counted in the crews' set-points (default: du_min of configs/method.json); "
                                             "the methods' commands were counted with du_min when their runs were made")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    M = json.loads((config.config_dir() / "method.json").read_text(encoding="utf-8"))
    turn_min, du = float(M.get("turn_min_deg", 5)), float(a.du if a.du is not None else M.get("du_min", 0.1))
    out = Path(a.out) if a.out else RESULTS / a.run
    R = load_runs(out)
    ref = reference(R)
    X = run_rows(R, ref, crew_changes(out, R, turn_min, du), turn_min)
    T10 = table(X, [("HO port-to-port", "HEADON", "port", None, None), ("GW no cross ahead", "CROSS_GIVEWAY", "port", None, None),
                    ("OT < 0.1 nmi", "OVERTAKING", "close", None, None), ("SO maintain", "CROSS_STANDON", "keep", None, None),
                    ("SO first port", "CROSS_STANDON", "first_port", "turned", None), ("OV maintain", "OVERTAKEN", "keep", None, None),
                    ("SO course kept", "CROSS_STANDON", "keep_course", None, None), ("OV course kept", "OVERTAKEN", "keep_course", None, None)],
                a.boot, a.seed)
    T12 = table(X, [(f"SO maintain, {g}", "CROSS_STANDON", "keep", None, g) for g in ("1 target", "Multi, +GW", "Multi, no GW")], a.boot, a.seed)
    res = dict(run=a.run, turn_min_deg=turn_min, du_min=du, boot=a.boot, encounters=int(X[X["who"] == "crew"][["date", "enc"]].drop_duplicates().shape[0]),
               table10=T10, table12=T12)
    (out / "role_outcomes.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    pd.DataFrame([dict(table=t, measure=l, encounters=T[l]["encounters"], method=w, **v) for t, T in (("10", T10), ("12", T12))
                  for l in T for w, v in T[l]["methods"].items()]).to_csv(out / "role_outcomes.csv", index=False)
    print(f"run {a.run}: {res['encounters']} encounters with a reference target; course change >= {turn_min:g} deg, speed change >= {du:g}")
    show(T10, "Table 10: passing outcomes by recorded role (%)")
    show(T12, "Table 12: SO course-and-speed maintenance by other conflict targets (%)")
    print(f"\nwritten {out / 'role_outcomes.json'} and role_outcomes.csv")


if __name__ == "__main__":
    main()
