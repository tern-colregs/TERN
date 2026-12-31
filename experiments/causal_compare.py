"""The backward-looking velocity sensitivity check on the measures of the paper (Section 6.4.4): results/<run> against results/<run>_causal.

Run '<run>_causal' is run '<run>' with TERN_OBS=causal (target velocity = backward displacement over 120 s) and the same fitted tables.
Its scene measures (step scene of the causal run, methods crew keep agent agent_like net) are compared with those of the run:
  0  the core measures (CORE): TERN, and TERN minus the network with its paired interval, in both runs
  1  every measure of every setting of scene_metrics/summary.json, for TERN, its band-edge version and the network:
     the causal value, the value of 'full' and its 95 % day-bootstrap interval; whether the causal value lies inside it
  2  the fixed controlled-ship conflict pairs measured as Eq. (18) (as experiments/review_numbers.py): pair runs below 0.2 and 0.1 nmi
Run by 'tern experiments' (step causal), after the causal run.
Writes results/<run>/causal_scene_check.csv and results/<run>/causal_scene_check.json and prints a report.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A, B = OUT, RESULTS / f"{RUN}_causal"
WHO = ["agent", "agent_like", "net"]
NM, KEY = 1852.0, ["date", "enc", "a", "b"]


def measures():
    SA = json.loads((A / "scene_metrics" / "summary.json").read_text(encoding="utf-8"))["sets"]
    SB = json.loads((B / "scene_metrics" / "summary.json").read_text(encoding="utf-8"))["sets"]
    rows = []
    for st in SA:
        if st not in SB:
            continue
        for w in WHO:
            a, b = SA[st]["methods"].get(w), SB[st]["methods"].get(w)
            if a is None or b is None:
                continue
            for m, va in a.items():
                vb = b.get(m)
                if not (isinstance(va, dict) and isinstance(vb, dict) and "lo" in va and va.get("v") is not None and vb.get("v") is not None):
                    continue
                lo, hi = va["lo"], va["hi"]
                rows.append(dict(set=st, who=w, measure=m, full=va["v"], lo=lo, hi=hi, causal=vb["v"], diff=vb["v"] - va["v"],
                                 inside=bool(lo is not None and hi is not None and lo - 1e-12 <= vb["v"] <= hi + 1e-12)))
    return pd.DataFrame(rows)


CORE = ["below_0.1", "below_0.2", "system_min_tail10", "system_min_median", "commands_per_ship", "effort_deg_per_nm"]
CORE_SETS = ["replay_A", "replay", "closed", "closed2"]


def core():
    """The measures the paper's conclusions rest on: TERN in both runs, and TERN minus the network with its paired 95 % interval in both
    runs. 'kept': the interval of the backward-looking run excludes zero on the same side as that of run full (or both include zero)."""
    SA = json.loads((A / "scene_metrics" / "summary.json").read_text(encoding="utf-8"))["sets"]
    SB = json.loads((B / "scene_metrics" / "summary.json").read_text(encoding="utf-8"))["sets"]
    rows = []
    for st in CORE_SETS:
        if st not in SA or st not in SB:
            continue
        for m in CORE:
            a, b = SA[st]["methods"].get("agent", {}).get(m), SB[st]["methods"].get("agent", {}).get(m)
            da, db = SA[st].get("diff", {}).get("net", {}).get(m), SB[st].get("diff", {}).get("net", {}).get(m)
            if not (a and b and da and db):
                continue
            side = lambda d: 0 if d["lo"] <= 0 <= d["hi"] else (1 if d["lo"] > 0 else -1)
            rows.append(dict(set=st, measure=m, tern_full=a["v"], tern_causal=b["v"], diff_full=da["v"], diff_full_ci=[da["lo"], da["hi"]],
                             diff_causal=db["v"], diff_causal_ci=[db["lo"], db["hi"]], kept=side(da) == side(db)))
    return rows


def fixed_pairs(run):
    P = pd.read_parquet(run / "scene_metrics" / "pairs.parquet", columns=["date", "enc", "mode", "who", "draw", "a", "b", "ctrl", "d_m", "keep_m"])
    C = P[(P["mode"] == "closed") & P["ctrl"]]
    crew = C.loc[C["who"] == "crew", KEY + ["d_m"]]
    keep = C.loc[C["who"] == "keep", KEY + ["keep_m"]].drop_duplicates(KEY)
    F = crew[np.isfinite(crew["d_m"])][KEY].merge(keep, on=KEY)
    F = F[F["keep_m"] < 0.3 * NM][KEY].drop_duplicates()
    out = dict(pairs=int(len(F)))
    for w in WHO:
        X = C[C["who"] == w].merge(F, on=KEY)
        out[w] = dict(runs=int(len(X)), lt02=int((X["d_m"] < 0.2 * NM).sum()), lt01=int((X["d_m"] < 0.1 * NM).sum()))
    return out


if __name__ == "__main__":
    T = measures()
    T.to_csv(OUT / "causal_scene_check.csv", index=False)
    fa, fb = fixed_pairs(A), fixed_pairs(B)
    C = core()
    res = dict(measures=int(len(T)), inside=int(T["inside"].sum()), outside=T[~T["inside"]].to_dict("records"), core=C, fixed_pairs=dict(full=fa, causal=fb))
    (OUT / "causal_scene_check.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"1  {res['inside']} of {res['measures']} measures (settings x TERN, band edge, network) lie inside the 95 % interval of run full")
    for r in res["outside"]:
        print(f"   outside: {r['set']:<13} {r['who']:<11} {r['measure']:<30} full {r['full']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]  causal {r['causal']:.4f}")
    print("0  core measures: TERN (full -> backward-looking) and TERN - Network with its 95 % interval (full -> backward-looking)")
    for r in C:
        print(f"   {r['set']:<9} {r['measure']:<19} TERN {r['tern_full']:.4f} -> {r['tern_causal']:.4f}   TERN - Network {r['diff_full']:+.4f} "
              f"[{r['diff_full_ci'][0]:+.4f}, {r['diff_full_ci'][1]:+.4f}] -> {r['diff_causal']:+.4f} [{r['diff_causal_ci'][0]:+.4f}, {r['diff_causal_ci'][1]:+.4f}]  "
              + ("same conclusion" if r['kept'] else "CONCLUSION CHANGES"))
    print(f"2  fixed pairs (Eq. 18): full {fa['pairs']} pairs, causal {fb['pairs']} pairs")
    for w in WHO:
        print(f"   {w:<11} < 0.2 nmi: full {fa[w]['lt02']}/{fa[w]['runs']}, causal {fb[w]['lt02']}/{fb[w]['runs']};  < 0.1 nmi: full {fa[w]['lt01']}, causal {fb[w]['lt01']}")
