"""Why did TERN issue no counted avoidance command in the group-A replay runs that passed below 0.2 nmi?

    tern experiments --only close   or   python experiments/close_passages.py [--below 0.2] [--group A]

Reads results/<run>/scene_metrics/runs.parquet (TERN replay runs of the group with system_min_nm < --below and no counted
command), replays each run again with the same random generator as stage 5 (agent.replay_day: seed [date, enc, draw]) and logs
every decision step: the clearance of the command in force m0 (all ships), the limiting target's predicted DCPA / TCPA,
p_act, the draw r_H, the urgent check, and what the selector returned. Each run is then put in one class (first that holds):

  A  never in band         m0 >= d_b at every decision step: the constant-velocity prediction never showed a conflict
  B  no draw came up       in band at some step, but r_H >= p_act at every in-band step and the urgent check never held
  C  selector kept         a draw came up in band (or the urgent check held), but the selector kept the command in force
  D  small change only     the selector changed the command by less than the counting threshold (5 deg, 0.10 speed ratio)

Checks that the replay reproduces the stored run (no counted command, same closest range as replay.parquet).
Writes results/<run>/close_noact_trace.csv (one row per run) and close_noact_summary.json.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", default=RUN)
    a.add_argument("--below", type=float, default=0.2)
    a.add_argument("--group", default="A")
    a.add_argument("--limit", type=int, default=0, help="first N runs only (a test)")
    o = a.parse_args()
    from tern import agent
    from tern.core import plane as ap
    from tern.config import OUT, BAND, NM, TURN_MIN, DU_MIN, GUARD_T

    R = pd.read_parquet(OUT / "scene_metrics" / "runs.parquet")
    R = R[(R["who"] == "agent") & (R["mode"] == "replay") & (R["group"] == o.group)]
    n_all, n_close = len(R), int((R["system_min_nm"] < o.below).sum())
    T = R[(R["system_min_nm"] < o.below) & (R["commands_per_ship"] == 0)].sort_values(["date", "enc", "draw"])
    if o.limit:
        T = T.head(o.limit)
    print(f"group {o.group}: {n_all} TERN runs, {n_close} below {o.below} nmi, {len(T)} of them with no counted command", flush=True)

    S = pd.read_parquet(OUT / "replay.parquet", columns=["date", "enc", "who", "draw", "min_rng", "taken"])
    S = S[S["who"] == "agent"].set_index(["date", "enc", "draw"])
    E, _ = agent.test_set()
    E = E.set_index(["date", "enc"])
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    pol = agent.Policy(M, "agent")

    log = []
    orig = agent.decide

    def traced(pol_, rng, cmd, look, ov, psi, typ, rel=None):
        new, s, p_act, p_back, ev = orig(pol_, rng, cmd, look, ov, psi, typ, rel)
        log.append(dict(cmd0=cmd[0], u0=cmd[1], new0=new[0], newu=new[1], ev=None if ev is None else ev.get("type"),
                        level=None if ev is None else ev.get("level"), j=s.get("j", -1), mn=s.get("mn", np.nan),
                        tm=s.get("tm", np.nan), role=s.get("role", ""), m0=s.get("m0", np.nan), in_band=s.get("in_band", False),
                        urgent=s.get("urgent", False), r_H=s.get("r_H", np.nan), p_act=p_act, branch=s.get("branch", 4)))
        return new, s, p_act, p_back, ev

    agent.decide = traced
    rows, days = [], {}
    for (date, enc, draw), z in zip(T[["date", "enc", "draw"]].itertuples(index=False, name=None), T.itertuples(index=False)):
        if date not in days:
            days.clear()
            days[date] = ap.Day(date)
        D = days[date]
        e = E.loc[(date, int(enc))].copy()
        e["enc"], e["date"] = int(enc), date
        log.clear()
        rng = np.random.default_rng([int(date.replace("-", "")), int(enc), int(draw)])
        out = agent.run(D, e, pol, rng)
        L = pd.DataFrame(log)
        st = S.loc[(date, int(enc), int(draw))]
        same = bool(out["taken"] == [] and len(out["evs"]) == 0 and abs(out["min_rng"] - st["min_rng"]) < 1.0)
        inb = L[L["in_band"]]
        hit = inb[inb["r_H"] < inb["p_act"]]
        trig = L[L["branch"].isin([1, 2])]
        changed = trig[(np.abs(trig["new0"] - trig["cmd0"]) > 1e-6) | (np.abs(trig["newu"] - trig["u0"]) > 1e-6)]
        if not len(inb) and not L["urgent"].any():
            cls = "A"
        elif not len(trig):
            cls = "B"
        elif not len(changed):
            cls = "C"
        else:
            cls = "D"
        p_none = float(np.prod(1.0 - inb["p_act"].clip(0, 1))) if len(inb) else np.nan
        rows.append(dict(date=date, enc=int(enc), draw=int(draw), cls=cls, reproduced=same, closest_nm=float(z.system_min_nm),
                         min_m0_nm=float(L["m0"].min()), min_mn_nm=float(L["mn"].min()), steps=len(L), in_band_steps=len(inb),
                         hits_in_band=len(hit), urgent_steps=int(L["urgent"].sum()), triggered_steps=len(trig),
                         changes_below_count=len(changed), max_change_deg=float(np.abs(changed["new0"] - changed["cmd0"]).max()) if len(changed) else 0.0,
                         p_no_draw=p_none, sum_p_in_band=float(inb["p_act"].sum()) if len(inb) else 0.0,
                         role_in_band=inb["role"].mode().iloc[0] if len(inb) else (L.loc[L["mn"].idxmin(), "role"] if L["mn"].notna().any() else ""),
                         first_in_band_tcpa_min=float(inb["tm"].iloc[0]) if len(inb) else np.nan,
                         first_in_band_dcpa_nm=float(inb["mn"].iloc[0]) if len(inb) else np.nan,
                         min_dcpa_last6_nm=float(L.loc[(L["tm"] > 0) & (L["tm"] < GUARD_T), "mn"].min()) if ((L["tm"] > 0) & (L["tm"] < GUARD_T)).any() else np.nan,
                         closest_ge_pred=bool(z.system_min_nm >= L["m0"].min() - 1e-6)))
        print(f"  {date}#{enc} draw {draw}: class {cls}, closest {z.system_min_nm:.3f}, min m0 {L['m0'].min():.3f}, in-band steps {len(inb)}, "
              f"reproduced {same}", flush=True)
    agent.decide = orig

    W = pd.DataFrame(rows)
    if not len(W):                                           # no such run: nothing to trace
        (OUT / "close_noact_summary.json").write_text(json.dumps(dict(group=o.group, below_nm=o.below, runs=n_all, close=n_close, close_no_command=0), indent=1), encoding="utf-8")
        return print(f"no run of group {o.group} comes within {o.below} n mile without a command")
    W.to_csv(OUT / "close_noact_trace.csv", index=False)
    if W.empty:                                              # no such run (a small test run): the counts alone
        summ = dict(group=o.group, below_nm=o.below, runs=n_all, close=n_close, close_no_command=0)
        (OUT / "close_noact_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        print(json.dumps(summ, indent=1))
        return
    summ = dict(group=o.group, below_nm=o.below, runs=n_all, close=n_close, close_no_command=len(W),
                reproduced=int(W["reproduced"].sum()), classes={c: int((W["cls"] == c).sum()) for c in "ABCD"},
                class_A_min_m0_median=float(W.loc[W["cls"] == "A", "min_m0_nm"].median()) if (W["cls"] == "A").any() else None,
                class_A_min_m0_quartiles=[float(q) for q in W.loc[W["cls"] == "A", "min_m0_nm"].quantile([0.25, 0.75])] if (W["cls"] == "A").any() else None,
                class_B_in_band_steps_median=float(W.loc[W["cls"] == "B", "in_band_steps"].median()) if (W["cls"] == "B").any() else None,
                class_B_p_no_draw_median=float(W.loc[W["cls"] == "B", "p_no_draw"].median()) if (W["cls"] == "B").any() else None,
                encounters=int(W[["date", "enc"]].drop_duplicates().shape[0]),
                roles_by_class={c: {str(k): int(v) for k, v in W.loc[W["cls"] == c, "role_in_band"].value_counts().items()} for c in "ABCD"},
                class_B_min_dcpa_last6_median=float(W.loc[W["cls"] == "B", "min_dcpa_last6_nm"].median()) if (W["cls"] == "B").any() else None,
                class_B_min_dcpa_last6_quartiles=[float(q) for q in W.loc[W["cls"] == "B", "min_dcpa_last6_nm"].quantile([0.25, 0.75])] if (W["cls"] == "B").any() else None,
                closest_ge_min_predicted=int(W["closest_ge_pred"].sum()),
                class_B_first_in_band_tcpa_median=float(W.loc[W["cls"] == "B", "first_in_band_tcpa_min"].median()) if (W["cls"] == "B").any() else None)
    (OUT / "close_noact_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
