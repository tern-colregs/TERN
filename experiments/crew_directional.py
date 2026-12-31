"""
Directional condition K at command issue for the human mariners, counted the way the methods' commands are counted
(paper Section 6, Table 8, column C_K).

Why: the draft compares the crews' C_K (74.02 %, n = 512) with TERN and Network, but the two sides count different commands.
  crews (draft):   effective avoidance turns only (y_t = 1): a rebuilt set-point change of 5 deg or more, made inside the band
                   (m_old < 0.3 n mile), that raises the DCPA of the limiting ship by more than gain_min_nm
  methods:         every avoidance command the policy issues (turns and speed reductions), without the band or gain test
This script counts the crews' commands with the methods' rule:
  every rebuilt set-point change inside the run window (k_start <= k_d <= k_end)
  that changes the course by turn_min_deg or the speed ratio by du_min (configs/method.json)
  and moves further from the plan (|course offset| up by more than 1 deg, or |u - 1| up by more than 0.02; baselines.py)
  towards the limiting ship (the approaching ship with the smallest DCPA under the command in force; stage process, changes)
  in groups A and Nin, where the own ship's role towards that ship is HO, GW or SO.
Compliance is plane.comply_cmd on the passing class of the limiting ship under the crew's actual new command (acts: s_new)
and the course change (0 for a change of speed alone), the same reading as the methods' commands.
The role is that of steps.parquet at the decision step (as plane.rows_day); a change without such a step: colregs_role at the change.

Also printed: the draft definition (reproduces 74.02 %, 512), the agreement of the recomputed roles with the draft's roles,
the make-up of the new set (turn / speed / both, inside the band, raises the DCPA), and TERN and Network from compare.json.
Interval: the 70 test days drawn with replacement (--boot times).

Usage:
  tern experiments --only crew_ck
  python experiments/crew_directional.py --check       quick test on 3 days
Writes results/<run>/crew_ck.json.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

NAMED = ("HEADON", "CROSS_GIVEWAY", "CROSS_STANDON")
SHORT = {"HEADON": "HO", "CROSS_GIVEWAY": "GW", "CROSS_STANDON": "SO"}


def role_day(task):
    """Role of the own ship towards the limiting ship of every change of one day, read as plane.rows_day reads it."""
    day, recs = task
    t0 = time.time()
    from tern.core import plane as ap
    from tern.core import Ship, colregs_role
    D = ap.Day(day)
    out = []
    for enc, i, ego, k, m in recs:
        role = ""
        o = D.own(ego, k)
        if o is not None:
            op, ov = o
            for mm, _src, p, v, _st in D.targets(ego, k, op):
                if int(mm) == m:
                    role = colregs_role(Ship("own", np.zeros(2), float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov))),
                                        Ship("j", p, float(np.arctan2(v[0], v[1])), float(np.hypot(*v))))
                    break
        out.append(dict(date=day, enc=enc, i=i, role_new=role))
    return day, out, time.time() - t0


def boot_rate(dates, hit, days, W):
    num = {d: n for n, d in enumerate(days)}
    idx = np.array([num[d] for d in dates], int)
    h = np.bincount(idx, weights=np.asarray(hit, float), minlength=len(days))
    n = np.bincount(idx, minlength=len(days)).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = (W @ h) / (W @ n)
    return [float(x) for x in np.nanquantile(v, [0.025, 0.975])]


def summary(X, days, W):
    x = X[X["role"].isin(NAMED)]
    r = dict(n=int(len(x)), ck=float(x["ok"].mean()) if len(x) else np.nan,
             ci=boot_rate(x["date"], x["ok"], days, W) if len(x) else [np.nan, np.nan],
             by_role={SHORT[q]: [float(g["ok"].mean()), int(len(g))] for q, g in x.groupby("role")})
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=RUN)
    p.add_argument("--workers", type=int, default=WORKERS)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--check", action="store_true", help="3 days only, to test the script")
    a = p.parse_args()
    from tern import config
    from tern.core import plane as ap
    from tern.util import parallel
    OUT = config.OUT
    TURN, DU, BAND, GAIN = float(config.TURN_MIN), float(config.DU_MIN), float(config.BAND), float(config.GAIN_MIN)
    z = len(config.DELTA) // 2

    R = pd.read_parquet(OUT / "replay.parquet", columns=["date", "enc", "who", "group"])
    crew = R[(R["who"] == "crew") & R["group"].isin(["A", "Nin"])][["date", "enc", "group"]].drop_duplicates()
    days = sorted(crew["date"].unique())
    if a.check:
        days = days[:3]
        crew = crew[crew["date"].isin(days)]
    rng = np.random.default_rng(0)
    W = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=a.boot).astype(float)

    # ---- the draft definition: effective avoidance turns (metrics.taken, crews)
    T = pd.read_parquet(OUT / "turns.parquet")
    T = T[T["opens"]].merge(crew[["date", "enc"]], on=["date", "enc"])
    rows = pd.read_pickle(OUT / "rows.pkl")[["date", "enc", "i", "sj_row"]]
    T = T.merge(rows, on=["date", "enc", "i"])
    T["ok"] = [bool(ap.comply_row(r.role, np.asarray(r.sj_row))[z + int(np.clip(round(r.turn), -z, z))]) for r in T.itertuples()]
    old = summary(T, days, W)

    # ---- the methods' rule applied to the crews
    C = pd.read_parquet(OUT / "changes.parquet").merge(crew, on=["date", "enc"])
    E = pd.read_parquet(OUT / "encounters.parquet", columns=["date", "enc", "k_start", "k_end"])
    C = C.merge(E, on=["date", "enc"], how="left")
    inwin = (C["k_d"] >= C["k_start"]) & (C["k_d"] <= C["k_end"])
    size = (C["turn"].abs() >= TURN - 1e-9) | (C["du"].abs() >= DU - 1e-9)
    away = (C["dpsi"].abs() > C["dp0"].abs() + 1) | ((C["u"] - 1).abs() > (C["u0"] - 1).abs() + 0.02)
    has_j = C["mmsi"].notna() & (C["mmsi"] >= 0)
    steps = dict(changes=int(len(C)), in_window=int(inwin.sum()), and_size=int((inwin & size).sum()),
                 and_away=int((inwin & size & away).sum()), and_limiting_ship=int((inwin & size & away & has_j).sum()))
    X = C[inwin & size & away & has_j].copy()
    X["mmsi"] = X["mmsi"].astype(int)

    tasks = [(d, [(int(r.enc), int(r.i), int(r.ego), int(r.k_d), int(r.mmsi)) for r in g.itertuples()]) for d, g in X.groupby("date")]
    got = []
    for _, r, _ in parallel(role_day, tasks, a.workers, "crew roles"):
        got += r
    X = X.merge(pd.DataFrame(got), on=["date", "enc", "i"], how="left")
    Q = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "ev_i", "acted", "role"])      # the type of encounter at the decision instant (overtaking relations kept)
    Q = Q[(Q["acted"] == 1) & (Q["role"] != "")].rename(columns={"ev_i": "i", "role": "role_step"})[["date", "enc", "i", "role_step"]].drop_duplicates(["date", "enc", "i"])
    X = X.merge(Q, on=["date", "enc", "i"], how="left")
    X["role"] = X["role_step"].fillna(X["role_new"]).fillna("")
    X["ok"] = [bool(ap.comply_cmd(r.role, [int(r.s_new)], [float(r.turn) if abs(r.turn) >= TURN - 1e-9 else 0.0])[0])
               if r.role in NAMED and np.isfinite(r.s_new) else False for r in X.itertuples()]
    new = summary(X, days, W)

    # ---- make-up of the new set (applicable roles only)
    x = X[X["role"].isin(NAMED)].copy()
    t5, s10 = x["turn"].abs() >= TURN - 1e-9, x["du"].abs() >= DU - 1e-9
    x["kind"] = np.where(t5 & s10, "turn and speed", np.where(t5, "turn only", "speed only"))
    x["y1"] = t5 & (x["m_old"] < BAND) & (x["gain_j"] > GAIN)
    make = dict(kind={k: int(v) for k, v in x["kind"].value_counts().items()},
                speed_up_only=int((~t5 & (x["du"] > 0)).sum()),
                inside_band=int((x["m_old"] < BAND).sum()), raises_dcpa=int((x["gain_j"] > GAIN).sum()),
                effective_turn_y1=int(x["y1"].sum()),
                ck_effective_turns=float(x.loc[x["y1"], "ok"].mean()) if x["y1"].any() else np.nan,
                ck_other_commands=float(x.loc[~x["y1"], "ok"].mean()) if (~x["y1"]).any() else np.nan,
                ck_by_kind={k: [float(g["ok"].mean()), int(len(g))] for k, g in x.groupby("kind")})

    # ---- check: recomputed role and compliance against the draft's, on the turns in both sets
    Tn = T[T["role"].isin(NAMED)]
    J = Tn[["date", "enc", "i", "role", "ok"]].merge(X[["date", "enc", "i", "role", "ok"]], on=["date", "enc", "i"], suffixes=("_draft", "_new"))
    D_ = J[J["ok_draft"] != J["ok_new"]]
    check = dict(common_named=int(len(J)), same_role=float((J["role_draft"] == J["role_new"]).mean()) if len(J) else np.nan,
                 same_ok=float((J["ok_draft"] == J["ok_new"]).mean()) if len(J) else np.nan, differ=int(len(D_)),
                 draft_named_turns_outside_new_set=int(len(Tn) - len(J)))
    Tw = Tn.merge(E, on=["date", "enc"], how="left")
    Tw = Tw[(Tw["k_d"] >= Tw["k_start"]) & (Tw["k_d"] <= Tw["k_end"])]
    check["draft_in_window"] = summary(Tw, days, W)
    keep = ["date", "enc", "i", "k_d", "k_start", "k_end", "turn", "du", "dpsi", "dp0", "u", "u0", "m_old", "gain_j", "s_new", "role", "ok"]
    X[keep].to_csv(OUT / ("crew_ck_commands_check.csv" if a.check else "crew_ck_commands.csv"), index=False)
    J.to_csv(OUT / ("crew_ck_common_check.csv" if a.check else "crew_ck_common.csv"), index=False)

    ref = {}
    cj = OUT / "compare.json"
    if cj.exists():
        rows_c = json.load(open(cj))["rows"]
        ref = {w: [rows_c[w].get("cmd_ok"), rows_c[w].get("cmd_ok_n")] for w in ("agent", "net") if w in rows_c}

    res = dict(run=a.run, check=a.check, days=len(days), turn_min_deg=TURN, du_min=DU, band_nm=BAND, gain_min_nm=GAIN,
               draft=old, methods_rule=new, filter_steps=steps, make_up=make, role_check=check, methods=ref)
    name = "crew_ck_check.json" if a.check else "crew_ck.json"
    json.dump(res, open(OUT / name, "w"), indent=1, default=float)

    pc = lambda v: f"{100 * v:.2f}%"
    print(f"\nrun {a.run}, {len(days)} days{' (check)' if a.check else ''}")
    print(f"draft (effective avoidance turns): C_K {pc(old['ck'])}  n {old['n']}  CI [{pc(old['ci'][0])}, {pc(old['ci'][1])}]  "
          + ", ".join(f"{k} {pc(v)} (n {n})" for k, (v, n) in old["by_role"].items()))
    print(f"methods' rule (every avoidance command): C_K {pc(new['ck'])}  n {new['n']}  CI [{pc(new['ci'][0])}, {pc(new['ci'][1])}]  "
          + ", ".join(f"{k} {pc(v)} (n {n})" for k, (v, n) in new["by_role"].items()))
    print("filter steps:", steps)
    print("make-up:", {k: v for k, v in make.items() if k != "ck_by_kind"})
    print("C_K by kind:", {k: f"{pc(v)} (n {n})" for k, (v, n) in make["ck_by_kind"].items()})
    print("role check on the common HO/GW/SO turns:", {k: v for k, v in check.items() if k != "draft_in_window"})
    dw = check["draft_in_window"]
    print(f"draft turns inside the run window only: C_K {pc(dw['ck'])}  n {dw['n']}")
    if ref:
        print("methods (compare.json):", {w: f"{pc(v)} (n {n})" for w, (v, n) in ref.items() if v is not None})
    print(f"written: {OUT / name}")


if __name__ == "__main__":
    main()
