"""
How much information from after the decision step is in the velocity the agent observes for another ship?

The agent observes another ship's velocity as the mean of its last 12 velocities of tracks.parquet (120 s, plane.Day.targets).
Those velocities come from the track cleaning (data/clean.py, M1): a centred 60 s mean of the positions, then a central difference. Written out in the
positions p of the 10 s grid, the observed velocity at step t is

    v_obs(t) = [ mean_w p(t-30 .. t+30) - mean_w p(t-150 .. t-90) ] / 120 s,   weights 1 2 2 2 2 2 1 (sum 12)

so 5 of the 12 weights of the 'now' end lie after t (at t+10, t+20, t+30 s). The causal counterpart with the same 120 s base
uses p(t) itself:  v_c(t) = [ p(t) - p(t-120) ] / 120 s  (core.TrackStore.causal_velocity).

This tool takes every observation the agent makes in the replay: for every encounter of the chosen days (the encounters
stage 1 keeps, as plane.encounters), every decision step (every STEP steps from k_start to k_end) and every recorded ship
within the scene radius. For each it compares v_obs with v_c:
    course and speed difference;
    DCPA and TCPA if the own ship keeps its recorded velocity, with v_obs and with v_c, and whether the ship is in the band
    (DCPA < band_nm and TCPA > 0) with one and not with the other.
Rows are split by whether the other ship manoeuvres within +-60 s on its recorded track (course change > 5 deg or speed
change > 5 %).

Usage:
    tern experiments --only lookahead                             validation days of the run
    python experiments/causal_velocity.py --days all --workers 8
    python experiments/causal_velocity.py --csv obs_lookahead_rows.csv.gz
--run names the run whose exclude.parquet (pilot transfers, stage collect) selects the encounters, as in the replay.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd


def manoeuvre_flag(s, half=6, course_deg=5.0, speed_rel=0.05):
    """1 if the recorded track changes course or speed within +-half steps, 0 if not, 2 if the run is too short to tell."""
    N = len(s.k)
    start = s._runs_start()
    end = np.empty(N, int)                                      # last row of the run of every row
    nxt = np.r_[start[1:] != start[:-1], True]
    last = np.flatnonzero(nxt)
    end[:] = np.repeat(last, np.diff(np.r_[-1, last]))
    i = np.arange(N)
    a, b = i - half, i + half
    ok = (a >= start) & (b <= end)
    a, b = np.clip(a, 0, N - 1), np.clip(b, 0, N - 1)
    c = np.degrees(np.arctan2(s.vx, s.vy))
    u = np.hypot(s.vx, s.vy)
    dc = np.abs((c[b] - c[a] + 180.0) % 360.0 - 180.0)
    du = np.abs(u[b] - u[a]) / np.maximum(np.maximum(u[a], u[b]), 0.1)
    return np.where(ok, ((dc > course_deg) | (du > speed_rel)).astype(int), 2)


def cpa(p, w):
    ww = (w * w).sum(1)
    t = np.where(ww > 1e-12, -(p * w).sum(1) / np.maximum(ww, 1e-12), 0.0)
    d = np.hypot(p[:, 0] + w[:, 0] * t, p[:, 1] + w[:, 1] * t)
    return d, t


def one_day(day):
    from tern.core import plane as ap
    from tern.config import BAND, DT, NM, OBS, R_SCENE, STEP
    t0 = time.time()
    E = ap.encounters(day)
    D = ap.Day(day)                                             # observation as published (TERN_OBS unset)
    s = D.store
    cvx, cvy, fb = s.causal_velocity(OBS, DT)
    man = manoeuvre_flag(s)
    rows = []
    for e in E.itertuples():
        ego, k0, k1 = int(e.ego), int(e.k_start), int(e.k_end)
        for k in range(k0, k1 + 1, STEP):
            o = D.own(ego, k)
            if o is None:
                continue
            op, ov = o
            js = [j for j in s.snapshot(k) if int(s.mmsi[j]) != ego]
            if not js:
                continue
            js = np.array(js)
            p = np.c_[s.x[js] - op[0], s.y[js] - op[1]]
            near = np.hypot(p[:, 0], p[:, 1]) < R_SCENE
            if not near.any():
                continue
            js, p = js[near], p[near]
            vo = np.c_[s.svx[js], s.svy[js]]
            vc = np.c_[cvx[js], cvy[js]]
            d_o, t_o = cpa(p, vo - ov)
            d_c, t_c = cpa(p, vc - ov)
            for n, j in enumerate(js):
                rows.append((day, int(e.enc), k, int(s.mmsi[j]), int(man[j]), bool(fb[j]),
                             float(np.degrees(np.arctan2(vo[n, 0], vo[n, 1]))), float(np.degrees(np.arctan2(vc[n, 0], vc[n, 1]))),
                             float(np.hypot(*vo[n])), float(np.hypot(*vc[n])), float(d_o[n]), float(d_c[n]), float(t_o[n]), float(t_c[n]),
                             bool((d_o[n] < BAND * NM) and (t_o[n] > 0)), bool((d_c[n] < BAND * NM) and (t_c[n] > 0))))
    return day, rows, time.time() - t0


COLS = ["date", "enc", "k", "mmsi", "manoeuvre", "fallback", "course_obs", "course_causal", "speed_obs", "speed_causal",
        "dcpa_obs_m", "dcpa_causal_m", "tcpa_obs_s", "tcpa_causal_s", "band_obs", "band_causal"]


def summarise(R):
    from tern.config import KN
    dcourse = np.abs((R["course_obs"] - R["course_causal"] + 180.0) % 360.0 - 180.0)
    dspeed = np.abs(R["speed_obs"] - R["speed_causal"]) / KN
    ddcpa = np.abs(R["dcpa_obs_m"] - R["dcpa_causal_m"])
    flip = R["band_obs"] != R["band_causal"]
    q = lambda x: {f"p{int(100 * a)}": round(float(np.quantile(x, a)), 3) for a in (0.5, 0.9, 0.95, 0.99)} | {"max": round(float(x.max()), 3)}
    out = {}
    for name, sel in (("all", np.ones(len(R), bool)), ("steady", R["manoeuvre"].to_numpy() == 0),
                      ("manoeuvre", R["manoeuvre"].to_numpy() == 1), ("unknown", R["manoeuvre"].to_numpy() == 2)):
        if not sel.any():
            continue
        out[name] = dict(n=int(sel.sum()),
                         course_diff_deg=q(dcourse[sel]),
                         course_diff_share={f">{x}": round(float((dcourse[sel] > x).mean()), 4) for x in (1, 2, 5)},
                         speed_diff_kn=q(dspeed[sel]),
                         dcpa_diff_m=q(ddcpa[sel]),
                         dcpa_diff_share={f">{x} m": round(float((ddcpa[sel] > x).mean()), 4) for x in (50, 100, 185)},
                         band_changed_share=round(float(flip[sel].mean()), 4),
                         band_changed_n=int(flip[sel].sum()),
                         in_band_obs_n=int(R["band_obs"][sel].sum()))
    out["fallback_rows"] = int(R["fallback"].sum())
    return out


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--run", default=RUN, help="run whose encounter selection is used")
    ap_.add_argument("--days", choices=["val", "fit", "all"], default="val")
    ap_.add_argument("--workers", type=int, default=None)
    ap_.add_argument("--out", default=str(OUT / "obs_lookahead.json"))
    ap_.add_argument("--csv", default=None, help="also write every observation (e.g. obs_lookahead_rows.csv.gz)")
    a = ap_.parse_args()
    if os.environ.get("TERN_OBS", "track") != "track":
        sys.exit("unset TERN_OBS for this tool: it compares the published observation with the causal one")
    os.environ["TERN_RUN"] = a.run                           # read by tern.config, also in the worker processes
    from tern import config
    if not (config.OUT / "exclude.parquet").exists():
        print(f"note: {config.OUT / 'exclude.parquet'} not found; no encounter is left out for a pilot transfer")
    from tern.util import parallel
    days = config.days(a.days)
    print(f"{len(days)} days ({a.days}), data {config.ROOT}, run {config.RUN}")
    rows = []
    for _, r, _ in parallel(one_day, days, a.workers or config.WORKERS, "obs_lookahead"):
        rows += r
    R = pd.DataFrame(rows, columns=COLS)
    if not len(R):
        sys.exit("no observations found")
    res = dict(days=a.days, n_days=len(days), **summarise(R))
    txt = json.dumps(res, indent=1)
    print(txt)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(txt)
    if a.csv:
        R.to_csv(a.csv, index=False)
    print(f"written: {a.out}" + (f", {a.csv}" if a.csv else ""))


if __name__ == "__main__":
    main()
