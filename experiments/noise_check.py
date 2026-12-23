"""
Noise check of the parameters that rebuild the crews' set-points from AIS (paper section 4.2).

It reads the days of the fitting period, takes every own ship of an encounter with status ok, rebuilds its
set-points with the same rule as data/changes.py (plateaus: 60 s median, 3 deg / 5 %, 60 s dwell,
merge below 5 deg and 10 %), and measures:

  steady_60s_median_vs_5min  how far the 60 s median course and speed move from their own 5 min centred median
                             (the noise the plateau tolerances 3 deg / 5 % must stand above)
  course_30s / speed_30s     the same for the course and speed of a 30 s centred mean of the positions, the series
                             on which the onset is found (thresholds 2 deg / 3 %); "quiet" = points where the 60 s
                             median lies within 1 deg and 1 % of its 5 min median
  changes                    the size of the changes between consecutive rebuilt set-points
  speed_onset_sensitivity    onset of the speed-only changes with 3 % minus onset with 5 % (s)

Usage:
  tern experiments --only noise       (all 322 fitting days; --every/--offset take a share of them; --keep: only the encounters of
                                       the study, default results/<run>/encounters.parquet)
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import os

import numpy as np
import pandas as pd

KN, DT = 0.514444, 10


def plateaus(ps, U):
    psm = pd.Series(ps).rolling(6, center=True, min_periods=1).median().to_numpy()
    usm = pd.Series(U).rolling(6, center=True, min_periods=1).median().to_numpy()
    n, segs, i = len(ps), [], 0
    while i < n:
        j = i + 1
        while j < n:
            med, medU = np.median(psm[i:j + 1]), np.median(usm[i:j + 1])
            if abs(psm[j] - med) > 3.0 or abs(usm[j] / max(medU, .1) - 1) > .05:
                break
            j += 1
        segs.append((i, j - 1))
        i = j
    pl = [dict(i0=a, i1=b, idx=list(range(a, b + 1))) for a, b in segs if b - a + 1 >= 6]
    merged = []
    for p in pl:
        p["psi"], p["U"] = float(np.median(psm[p["idx"]])), float(np.median(usm[p["idx"]]))
        if merged:
            q = merged[-1]
            if abs(p["psi"] - q["psi"]) < 5 and abs(p["U"] / max(q["U"], .1) - 1) < .1:
                q["idx"] += p["idx"]
                q["i1"] = p["i1"]
                q["psi"], q["U"] = float(np.median(psm[q["idx"]])), float(np.median(usm[q["idx"]]))
                continue
        merged.append(p)
    return merged, psm, usm


def onset_speed(sp, q, p, thr):
    a = q["i0"]
    base = max(float(np.median(sp[q["i0"]:q["i1"] + 1])), 0.05)
    dev = np.sign(p["U"] / max(q["U"], .1) - 1) * (sp / base - 1)
    k = p["i0"]
    while k - 1 > a and dev[k - 1] > thr:
        k -= 1
    return min(k, p["i0"])


def runs_mean(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return float(np.mean(np.where(d == -1)[0] - np.where(d == 1)[0]))


def q(v, thr):
    return dict(n=int(len(v)), p50=float(np.percentile(v, 50)), p90=float(np.percentile(v, 90)),
                p95=float(np.percentile(v, 95)), p99=float(np.percentile(v, 99)), share_over_thr=float((v > thr).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default=str(DAYS))
    ap.add_argument("--out", default=str(OUT / "noise_check_all.json"))
    ap.add_argument("--fit-end", default="2026-07-22")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--keep", default=str(OUT / "encounters.parquet"),
                    help="encounter table of the paper (date, ego, k_start); only these encounters are used. '' = all")
    a = ap.parse_args()
    keep = None
    if a.keep:
        K = pd.read_parquet(a.keep, columns=["date", "ego", "k_start"])
        keep = set(zip(K["date"].astype(str), K["ego"].astype("int64"), K["k_start"].astype("int64")))
    fit = sorted(d for d in os.listdir(a.days) if d <= a.fit_end)
    days = [d for n, d in enumerate(fit) if n % a.every == a.offset]
    L = dict(lp=[], lu=[], cp=[], cu=[], quiet=[], rp=[], ru=[], cd=[], cuu=[], dur=[], shift=[])
    L["n_listed"], L["n_used"] = 0, 0
    for d in days:
        tr = pd.read_parquet(f"{a.days}/{d}/tracks.parquet", columns=["mmsi", "seg", "k", "x", "y", "vx", "vy"])
        en = pd.read_parquet(f"{a.days}/{d}/encounters.parquet", columns=["ego", "k_start", "k_end", "status"])
        en = en[en.status == "ok"]
        if keep is not None:
            en = en[[(d, int(m), int(k0)) in keep for m, k0 in zip(en.ego, en.k_start)]]
        L["n_listed"] += len(en)
        g = {m: df for m, df in tr[tr.mmsi.isin(set(en.ego))].sort_values(["mmsi", "k"]).groupby("mmsi")}
        for e in en.itertuples():
            df = g.get(e.ego)
            if df is None:
                continue
            k = df.k.to_numpy()
            i0 = np.searchsorted(k, e.k_start)
            if i0 >= len(k) or k[i0] != e.k_start:
                continue
            seg = df.seg.to_numpy()
            lo = hi = i0
            while lo > 0 and k[lo - 1] == k[lo] - 1 and seg[lo - 1] == seg[lo] and k[lo] > e.k_start - 30:
                lo -= 1
            while hi + 1 < len(k) and k[hi + 1] == k[hi] + 1 and seg[hi + 1] == seg[hi] and k[hi] < e.k_end + 120:
                hi += 1
            s = df.iloc[lo:hi + 1]
            vx, vy, x, y = (s[c].to_numpy() for c in ("vx", "vy", "x", "y"))
            U = np.hypot(vx, vy) / KN
            ps = np.degrees(np.unwrap(np.arctan2(vx, vy)))
            if len(ps) < 30 or np.median(U) < 2:
                continue
            L["n_used"] += 1
            pls, psm, usm = plateaus(ps, U)
            L["dur"] += [(p["i1"] - p["i0"] + 1) * DT for p in pls]
            xs = pd.Series(x).rolling(3, center=True, min_periods=1).mean().to_numpy()
            ys = pd.Series(y).rolling(3, center=True, min_periods=1).mean().to_numpy()
            ovx, ovy = np.gradient(xs, DT), np.gradient(ys, DT)
            cs, sp = np.degrees(np.unwrap(np.arctan2(ovx, ovy))), np.hypot(ovx, ovy) / KN
            for qq, p in zip(pls[:-1], pls[1:]):
                dp, du = abs(p["psi"] - qq["psi"]), abs(p["U"] / max(qq["U"], .1) - 1)
                L["cd"].append(dp)
                L["cuu"].append(du)
                if dp < 5 and du >= 0.10:
                    L["shift"].append((onset_speed(sp, qq, p, 0.03) - onset_speed(sp, qq, p, 0.05)) * DT)
            med = lambda v: pd.Series(v).rolling(31, center=True, min_periods=31).median().to_numpy()
            lp, lu, lc, ls = med(psm), med(usm), med(cs), med(sp)
            ok = np.isfinite(lp) & (usm > 3)
            L["lp"].append(np.abs(psm - lp)[ok])
            L["lu"].append(np.abs(usm / lu - 1)[ok])
            ok2 = np.isfinite(lc) & (sp > 3)
            quiet = ok2 & (np.abs(psm - lp) < 1) & (np.abs(usm / lu - 1) < 0.01)
            dp_, du_ = cs - lc, sp / ls - 1
            L["cp"].append(dp_[ok2])
            L["cu"].append(du_[ok2])
            L["quiet"].append(quiet[ok2])
            if quiet.any():
                L["rp"].append((dp_ > 2)[quiet])
                L["ru"].append((du_ > 0.03)[quiet])
    C = {k: np.concatenate(L[k]) for k in ("lp", "lu", "cp", "cu", "quiet")}
    cd, cu, sh, dur, qt = np.array(L["cd"]), np.array(L["cuu"]), np.array(L["shift"]), np.array(L["dur"]), C["quiet"]
    so = cd < 5
    res = dict(
        n_days=len(days), days=days, keep=a.keep, encounters_listed=L["n_listed"], encounters_used=L["n_used"],
        points=int(len(C["lp"])),
        steady_60s_median_vs_5min=dict(course_deg=q(C["lp"], 3.0), speed_frac=q(C["lu"], 0.05)),
        course_30s_deg_all=q(np.abs(C["cp"]), 2.0), course_30s_deg_quiet=q(np.abs(C["cp"][qt]), 2.0),
        speed_30s_frac_all=q(np.abs(C["cu"]), 0.03), speed_30s_frac_quiet=q(np.abs(C["cu"][qt]), 0.03),
        one_sided_over_psi=float((C["cp"][qt] > 2).mean()), one_sided_over_u=float((C["cu"][qt] > 0.03).mean()),
        mean_run_steps_psi=float(np.mean([runs_mean(r) for r in L["rp"] if r.any()])),
        mean_run_steps_u=float(np.mean([runs_mean(r) for r in L["ru"] if r.any()])),
        changes=dict(n=int(len(cd)), both_small=int((so & (cu < 0.10)).sum()), speed_only=int(so.sum()),
                     speed_only_5_to_10pct=int((so & (cu >= 0.05) & (cu < 0.10)).sum()),
                     course=int((~so).sum()), course_5_7=float((cd[~so] < 7).mean()), course_med=float(np.median(cd[~so]))),
        plateau_dur_s=dict(n=int(len(dur)), p10=float(np.percentile(dur, 10)), p50=float(np.percentile(dur, 50)),
                           share_lt_120=float((dur < 120).mean())),
        speed_onset_sensitivity=dict(n_speed_only=int(len(sh)), mean=float(sh.mean()), p50=float(np.median(sh)),
                                     p10=float(np.percentile(sh, 10)), share_earlier=float((sh < 0).mean()),
                                     share_earlier_ge30s=float((sh <= -30).mean())))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "days"}, indent=1))


if __name__ == "__main__":
    main()
