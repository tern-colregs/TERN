"""
Sensitivity of the rebuilt set-points to the merge thresholds (paper section 4.2).

The data module (data/changes.py, plateaus) merges two neighbouring set-points when they differ by less than
merge_psi_deg (5 deg) in course AND less than merge_speed_frac (10 %) in speed. This script rebuilds the set-points of
every own ship of an encounter (status ok) on the fitting days, with the same rule, and repeats the merge step for
other thresholds. The steps before the merge (60 s median, 3 deg / 5 % stretches, 60 s dwell) are done once.

For each pair of thresholds it reports
  n_changes          changes between consecutive set-points
  course             changes of course >= merge_psi
  speed_only         changes of course < merge_psi and speed >= merge_speed
  below              changes below both (the median of a stretch moves when stretches are merged)
  share_speed_only   speed_only / n_changes
  short_return       share of speed-only changes whose new speed lasts <= 180 s and is followed by a return to
                     within merge_speed of the old speed: a sign of noise rather than an order
  band_*             the same for the speed-only changes below 10 % only (thresholds under 10 %), i.e. the changes
                     that a lower threshold adds
  first_*            the first change after the start of each encounter: share that is speed-only
  enc_with_change    encounters with at least one change after their start

Usage:
  tern experiments --only merge
  python experiments/merge_sensitivity.py --workers 8
Writes the JSON and a CSV with one row per threshold pair, and prints the table.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

KN, DT = 0.514444, 10
PRE, POST = 30, 120                 # pre_s 300 s and post_s 1200 s of configs/data.json -> changes, in 10 s steps
SPEED = [0.05, 0.06, 0.08, 0.10, 0.12, 0.15]
COURSE = [3.0, 4.0, 5.0, 6.0, 8.0]
SHORT_S = 180


def stretches(ps, U):
    """Steps before the merge: 60 s running median, stretches within 3 deg / 5 % of their median, kept if >= 60 s."""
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
    return [(a, b) for a, b in segs if b - a + 1 >= 6], psm, usm


def merge(segs, psm, usm, mpsi, mu):
    out = []
    for a, b in segs:
        idx = list(range(a, b + 1))
        p = dict(i0=a, i1=b, idx=idx, psi=float(np.median(psm[idx])), U=float(np.median(usm[idx])))
        if out:
            q = out[-1]
            if abs(p["psi"] - q["psi"]) < mpsi and abs(p["U"] / max(q["U"], .1) - 1) < mu:
                q["idx"] += idx
                q["i1"] = b
                q["psi"], q["U"] = float(np.median(psm[q["idx"]])), float(np.median(usm[q["idx"]]))
                continue
        out.append(p)
    return out


def day_stats(args):
    days_dir, d, keep = args
    tr = pd.read_parquet(f"{days_dir}/{d}/tracks.parquet", columns=["mmsi", "seg", "k", "vx", "vy"])
    en = pd.read_parquet(f"{days_dir}/{d}/encounters.parquet", columns=["ego", "k_start", "k_end", "status"])
    en = en[en.status == "ok"]
    if keep is not None:
        en = en[[(int(m), int(k0)) in keep for m, k0 in zip(en.ego, en.k_start)]]
    n_listed = len(en)
    g = {m: df for m, df in tr[tr.mmsi.isin(set(en.ego))].sort_values(["mmsi", "k"]).groupby("mmsi")}
    keys = [(c, s) for c in COURSE for s in SPEED]
    R = {k: dict(n_changes=0, course=0, speed_only=0, below=0, short_return=0, band=0, band_short=0,
                 first_n=0, first_speed=0, enc=0) for k in keys}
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
        while lo > 0 and k[lo - 1] == k[lo] - 1 and seg[lo - 1] == seg[lo] and k[lo] > e.k_start - PRE:
            lo -= 1
        while hi + 1 < len(k) and k[hi + 1] == k[hi] + 1 and seg[hi + 1] == seg[hi] and k[hi] < e.k_end + POST:
            hi += 1
        vx, vy = df.vx.to_numpy()[lo:hi + 1], df.vy.to_numpy()[lo:hi + 1]
        U = np.hypot(vx, vy) / KN
        ps = np.degrees(np.unwrap(np.arctan2(vx, vy)))
        if len(ps) < 30 or np.median(U) < 2:
            continue
        segs, psm, usm = stretches(ps, U)
        j0 = i0 - lo
        for (mpsi, mu) in keys:
            r = R[(mpsi, mu)]
            r["enc"] += 1
            pls = merge(segs, psm, usm, mpsi, mu)
            kinds = []
            for n in range(1, len(pls)):
                q, p = pls[n - 1], pls[n]
                dp = abs(p["psi"] - q["psi"])
                du = p["U"] / max(q["U"], .1) - 1
                r["n_changes"] += 1
                if dp >= mpsi:
                    kinds.append("course")
                    r["course"] += 1
                    continue
                if abs(du) < mu:
                    kinds.append("below")
                    r["below"] += 1
                    continue
                kinds.append("speed")
                r["speed_only"] += 1
                short = False
                if n + 1 < len(pls):
                    nx = pls[n + 1]
                    short = ((p["i1"] - p["i0"] + 1) * DT <= SHORT_S
                             and abs(nx["U"] / max(q["U"], .1) - 1) < mu and abs(nx["psi"] - q["psi"]) < mpsi)
                r["short_return"] += short
                if abs(du) < 0.10:
                    r["band"] += 1
                    r["band_short"] += short
            # first change after the start of the encounter
            cur = next((n for n, p in enumerate(pls) if p["i0"] <= j0 <= p["i1"]), None)
            if cur is None:
                before = [n for n, p in enumerate(pls) if p["i1"] < j0]
                cur = before[-1] if before else 0
            nxt = [kinds[n - 1] for n in range(cur + 1, len(pls)) if kinds[n - 1] != "below"]
            if nxt:
                r["first_n"] += 1
                r["first_speed"] += nxt[0] == "speed"
    out = {f"{c}|{s}": v for (c, s), v in R.items()}
    out["_listed"] = dict(n=n_listed)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default=str(DAYS))
    ap.add_argument("--out", default=str(OUT / "merge_sensitivity.json"))
    ap.add_argument("--fit-end", default="2026-07-22")
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--keep", default=str(OUT / "encounters.parquet"),
                    help="encounter table of the paper (date, ego, k_start); only these encounters are used. '' = all")
    a = ap.parse_args()
    keep = {}
    if a.keep:
        K = pd.read_parquet(a.keep, columns=["date", "ego", "k_start"])
        for d, m, k0 in zip(K["date"].astype(str), K["ego"].astype("int64"), K["k_start"].astype("int64")):
            keep.setdefault(d, set()).add((int(m), int(k0)))
    days = sorted(d for d in os.listdir(a.days) if d <= a.fit_end
                  and os.path.exists(f"{a.days}/{d}/tracks.parquet")
                  and os.path.exists(f"{a.days}/{d}/encounters.parquet"))
    print(f"{len(days)} fitting days, {a.workers} workers")
    tot = {}
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(day_stats, [(a.days, d, keep.get(d, set()) if a.keep else None) for d in days]), 1):
            for key, v in r.items():
                t = tot.setdefault(key, dict.fromkeys(v, 0))
                for f, x in v.items():
                    t[f] += x
            if n % 20 == 0:
                print(f"  {n}/{len(days)} days")
    n_listed = tot.pop("_listed")["n"]
    rows = []
    for key, t in tot.items():
        c, s = key.split("|")
        rows.append(dict(
            merge_course_deg=float(c), merge_speed_frac=float(s), encounters=t["enc"], n_changes=t["n_changes"],
            course=t["course"], speed_only=t["speed_only"], below=t["below"],
            share_speed_only=t["speed_only"] / max(t["n_changes"], 1),
            short_return=t["short_return"] / max(t["speed_only"], 1),
            band_lt10=t["band"], band_short_return=(t["band_short"] / t["band"]) if t["band"] else None,
            ge10_short_return=((t["short_return"] - t["band_short"]) / (t["speed_only"] - t["band"]))
            if t["speed_only"] > t["band"] else None,
            enc_with_change=t["first_n"], first_speed_only=t["first_speed"] / max(t["first_n"], 1)))
    df = pd.DataFrame(rows).sort_values(["merge_course_deg", "merge_speed_frac"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(n_days=len(days), keep=a.keep, encounters_listed=n_listed, short_s=SHORT_S,
                   rows=df.to_dict("records")), open(a.out, "w"), indent=1)
    print(f"encounters listed {n_listed}, used {int(df.encounters.iloc[0])}")
    df.to_csv(os.path.splitext(a.out)[0] + ".csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\nspeed threshold, course fixed at 5 deg:")
    print(df[df.merge_course_deg == 5.0].round(4).to_string(index=False))
    print("\ncourse threshold, speed fixed at 10 %:")
    print(df[df.merge_speed_frac == 0.10].round(4).to_string(index=False))
    print(f"\nwritten {a.out} and the .csv beside it")


if __name__ == "__main__":
    main()
