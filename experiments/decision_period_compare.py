"""Sensitivity check: the five published planners at their own decision period (run A) against the same planners deciding every 30 s
(run B, TERN_DEC_S=30), on the same encounters, seeds and shared dynamics.

    python experiments/decision_period_compare.py [--a RUN] [--b RUN_dec30] [--boot 2000]     (tern experiments --only dec30 runs it)

Why: an order takes effect 30 s after it is issued, and orders queue. A planner that decides every 5-10 s therefore has two to five
orders waiting while it plans, and its prediction does not contain them. At a 30 s period no order is waiting at a decision (as for
TERN and Network). If the planners' command counts, side switches or close passages fall sharply at 30 s, the mismatch, not their
decision logic, drove them.

1. scene_metrics measures (runs.parquet of both runs), per setting (replay, replay_A, closed) and planner: the value in A, in B, and
   B - A with a 95 % interval from the same day-bootstrap as the step scene of 'tern evaluate' (70 test days, 2000 draws, seed 0), on the
   encounters present in both. Means over encounters (first over the runs of an encounter), as the paper's tables.
2. Own-ship side switches (base_replay / base_multi of both runs): counted commands away from the plan per run, and the share of
   them that turn to the other side within 60 s of the previous one.
3. TERN and Network from run A, for reference (they do not change).

Writes results/<b>/dec30_compare.csv, dec30_compare.md and dec30_switch.csv.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLAN = ["kvo", "zvo", "ism", "hbpvo", "hbpvo_pub", "sbmpc"]
NAME = dict(kvo="KVO", zvo="ZVO", ism="ISM", hbpvo="HB-PVO (refitted)", hbpvo_pub="HB-PVO (published)", sbmpc="SB-MPC", agent="TERN", net="Network")
MEAN = ["below_0.1", "below_0.2", "below_0.3", "observed_signature_agreement", "passage_completion", "completed_same_side_rate",
        "clear_and_same_side", "progress_ratio", "cross_track_nm", "commands_per_ship", "avoid_per_ship", "returns_per_ship",
        "acting_share", "repeat_share", "updates_per_ship", "effort_deg_per_nm"]
SHOW = ["below_0.1", "below_0.2", "below_0.3", "commands_per_ship", "updates_per_ship", "repeat_share", "effort_deg_per_nm",
        "progress_ratio", "observed_signature_agreement"]
PCT = {"below_0.1", "below_0.2", "below_0.3", "repeat_share", "observed_signature_agreement", "passage_completion",
       "completed_same_side_rate", "clear_and_same_side", "acting_share", "progress_ratio"}


def sets(R):
    return dict(replay=R["mode"] == "replay", replay_A=(R["mode"] == "replay") & (R["group"] == "A"), closed=R["mode"] == "closed")


def enc_means(R, who, k):
    Q = R[(R["who"] == who) & (R["error"] == "")]
    return Q.groupby(["date", "enc"])[k].mean()


def switches(path):
    """Own-ship counted commands away from the plan (evs) per run, and side switches within 60 s (6 track steps of 10 s)."""
    if not path.exists():
        return {}
    B = pd.read_parquet(path, columns=["who", "evs"])
    out = {}
    for w, g in B.groupby("who"):
        n = nc = r60 = 0
        for e in g["evs"]:
            ev = json.loads(e) if isinstance(e, str) else (e or [])
            n += 1
            prev, pk, pd_ = 0.0, None, 0.0
            for x in ev:
                k, off = x[0], x[1]
                d = off - prev
                if abs(d) > 1e-9:
                    nc += 1
                    if pk is not None and pd_ * d < 0 and k - pk <= 6:
                        r60 += 1
                    pd_, pk = d, k
                prev = off
        out[w] = dict(runs=n, away_per_run=nc / max(n, 1), switch60=r60, switch60_share=r60 / max(nc, 1))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--a", default=RUN)
    a.add_argument("--b", default=f"{RUN}_dec30")
    a.add_argument("--boot", type=int, default=2000)
    o = a.parse_args()
    A_dir, B_dir = (Path(x) if Path(x).is_absolute() else RESULTS / x for x in (o.a, o.b))
    RA = pd.read_parquet(A_dir / "scene_metrics" / "runs.parquet")
    RB = pd.read_parquet(B_dir / "scene_metrics" / "runs.parquet")
    for R in (RA, RB):
        R["error"] = R["error"].fillna("").astype(str)
        R["date"] = R["date"].astype(str)
    days = sorted(RA["date"].unique())
    rng = np.random.default_rng(0)
    W = np.vstack([np.ones(len(days)), rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=o.boot)]).astype(np.float64)
    dix = {d: i for i, d in enumerate(days)}

    def boot(s):
        """s: Series indexed by (date, enc) -> bootstrap means over encounters, by day weights."""
        d = np.array([dix[x] for x in s.index.get_level_values(0)])
        sm, n = np.bincount(d, s.to_numpy(float), len(days)), np.bincount(d, minlength=len(days)).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ sm) / (W @ n)

    rows = []
    SA, SB = sets(RA), sets(RB)
    for g in SA:
        GA, GB = RA[SA[g]], RB[SB[g]]
        for m in PLAN:
            if not (GB["who"] == m).any():
                continue
            for k in MEAN:
                if k not in GA or k not in GB:
                    continue
                ea, eb = enc_means(GA, m, k).dropna(), enc_means(GB, m, k).dropna()
                idx = ea.index.intersection(eb.index)
                if not len(idx):
                    continue
                ba, bb = boot(ea.loc[idx]), boot(eb.loc[idx])
                df = bb - ba
                rows.append(dict(setting=g, method=m, measure=k, n_enc=len(idx), a=ba[0], b=bb[0], diff=df[0],
                                 lo=np.nanpercentile(df[1:], 2.5), hi=np.nanpercentile(df[1:], 97.5)))
        for m in ("agent", "net"):                           # reference, run A only
            for k in MEAN:
                if k in GA:
                    e = enc_means(GA, m, k).dropna()
                    if len(e):
                        rows.append(dict(setting=g, method=m, measure=k, n_enc=len(e), a=float(e.mean()),
                                         b=np.nan, diff=np.nan, lo=np.nan, hi=np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(B_dir / "dec30_compare.csv", index=False)

    S = []
    for world, f in (("replay", "base_replay.parquet"), ("closed", "base_multi.parquet")):
        sa, sb = switches(A_dir / f), switches(B_dir / f)
        for m in PLAN:
            if m in sa and m in sb:
                S.append(dict(world=world, method=m, **{f"{k}_a": v for k, v in sa[m].items()}, **{f"{k}_b": v for k, v in sb[m].items()}))
    S = pd.DataFrame(S)
    S.to_csv(B_dir / "dec30_switch.csv", index=False)

    L = [f"# Planners at their own period ({o.a}) vs. 30 s ({o.b})", ""]
    for g in ("replay_A", "replay", "closed"):
        L += [f"## {g}", "", "| method | measure | own period | 30 s | 30 s - own [95% CI] | encounters |", "|---|---|---|---|---|---|"]
        for _, r in T[(T["setting"] == g) & T["measure"].isin(SHOW)].iterrows():
            f = 100.0 if r["measure"] in PCT else 1.0
            nd = 2 if f == 100.0 else 3
            if np.isnan(r["b"]):
                L.append(f"| {NAME.get(r['method'], r['method'])} (reference) | {r['measure']} | {r['a'] * f:.{nd}f} | | | {r['n_enc']} |")
            else:
                L.append(f"| {NAME.get(r['method'], r['method'])} | {r['measure']} | {r['a'] * f:.{nd}f} | {r['b'] * f:.{nd}f} | "
                         f"{r['diff'] * f:+.{nd}f} [{r['lo'] * f:+.{nd}f}, {r['hi'] * f:+.{nd}f}] | {r['n_enc']} |")
        L.append("")
    L += ["## Own-ship side switches within 60 s (counted commands away from the plan)", "",
          "| world | method | away commands per run (own / 30 s) | switches within 60 s (own / 30 s) | share of away commands (own / 30 s) |",
          "|---|---|---|---|---|"]
    for _, r in S.iterrows():
        L.append(f"| {r['world']} | {NAME[r['method']]} | {r['away_per_run_a']:.3f} / {r['away_per_run_b']:.3f} | {r['switch60_a']} / {r['switch60_b']} | "
                 f"{100 * r['switch60_share_a']:.1f}% / {100 * r['switch60_share_b']:.1f}% |")
    (B_dir / "dec30_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
