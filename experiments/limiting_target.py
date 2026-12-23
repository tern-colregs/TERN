"""How often does the limiting target hide a more urgent conflict? Counted on the crews' own AIS records (no policy is run).

The steps are those of stage process (steps.parquet): every 30 s while a crew command is in force, other ships on their
records, the own ship keeping that command. At each step, among the approaching ships (TCPA > 0):
  limiting j    the ship with the smallest DCPA (as in the agent and in the fitting of H and D)
  earlier       j is inside the band and another approaching ship inside the band has a smaller TCPA than j
  earlier_half  the same, with that TCPA at most half of j's
  urgent_miss   another approaching ship meets the urgent condition (DCPA < guard distance, 0 < TCPA < guard time)
                while j does not: the urgent check of the agent, which reads j only, would not fire for it
  role_change   (earlier steps) the earliest ship inside the band has another COLREGs role than j: K would differ

    tern experiments --only limiting                                         the 70 test days
    python experiments/limiting_target.py --days 2026-09-16                  a short test (one day)
    python experiments/limiting_target.py --part all                         all days
    python experiments/limiting_target.py --stats                            the summary again from the csv

Writes output/<run>/limiting_check_{part}.csv (one row per step) and limiting_check_{part}.json (the summary), and prints the summary.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "src") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "src"))


def day_rows(day):
    """The steps of one day, read the same way as plane.steps_day, with every approaching ship kept."""
    from tern.core import plane as ap
    from tern.config import BAND, EVENTS, GUARD_D, GUARD_T, KN, NM, STEP
    t0 = time.time()
    E = ap.encounters(day).set_index("enc")
    S = pd.read_parquet(ap.ROOT / day / "changes.parquet", columns=["enc", "ego", "i", "kind", "k_d", "dpsi", "u"])
    D = ap.Day(day)
    rows = []

    def role(ov, t):
        return ap.colregs_role(ap.Ship("own", np.zeros(2), float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov))),
                               ap.Ship("j", t[2], float(np.arctan2(t[3][0], t[3][1])), float(np.hypot(*t[3]))))

    for enc, g in S[S["enc"].isin(E.index)].sort_values(["enc", "i"]).groupby("enc"):
        e = E.loc[enc]
        psi, U = np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
        g = g.reset_index(drop=True)
        for n in range(len(g)):
            r = g.iloc[n]
            if r["kind"] not in ["start"] + EVENTS[:-1]:
                break
            nxt = g.iloc[n + 1] if n + 1 < len(g) else None
            event = nxt is not None and nxt["kind"] in EVENTS
            k_stop = int(nxt["k_d"]) if nxt is not None else int(e["k_end"])
            cmd = (float(r["dpsi"]), float(r["u"]))
            for k in range(k_stop, int(r["k_d"]), -STEP):
                res = ap.cpa(D, r["ego"], k, e["L_own"], psi, U, cmd, [cmd])
                if res is None:
                    continue
                tg, sim = res
                if not tg:
                    continue
                dm, tm = sim["dmin"][:, 0] / NM, sim["tmin"][:, 0] / 60          # n mile, min
                app = np.flatnonzero(tm > 0)
                if not len(app):
                    continue
                j = int(app[np.argmin(dm[app])])
                oth = app[app != j]
                band = oth[dm[oth] < BAND]                                       # other approaching ships inside the band
                lim_band = bool(dm[j] < BAND)
                lim_urg = bool(dm[j] < GUARD_D and 0 < tm[j] < GUARD_T)
                urg_oth = oth[(dm[oth] < GUARD_D) & (tm[oth] > 0) & (tm[oth] < GUARD_T)]
                earlier = band[tm[band] < tm[j]] if lim_band else band[:0]
                row = dict(date=day, enc=int(enc), k=int(k), acted=int(event and k == k_stop), n_app=len(app), n_band=int(lim_band) + len(band),
                           d_j=round(float(dm[j]), 4), t_j=round(float(tm[j]), 2), lim_band=lim_band, lim_urgent=lim_urg,
                           earlier=bool(len(earlier)), earlier_half=bool(len(earlier) and tm[earlier].min() <= 0.5 * tm[j]),
                           urgent_miss=bool(len(urg_oth) and not lim_urg), d_i=np.nan, t_i=np.nan, role_j="", role_i="", role_change=False,
                           k_change=False)
                if len(earlier):
                    i = int(earlier[np.argmin(tm[earlier])])
                    ov = D.own(r["ego"], k)[1]
                    rj, ri = role(ov, tg[j]), role(ov, tg[i])
                    K = {"HEADON": "HO", "CROSS_GIVEWAY": "GW", "CROSS_STANDON": "SO"}             # roles with a directional condition
                    row.update(d_i=round(float(dm[i]), 4), t_i=round(float(tm[i]), 2), role_j=str(rj), role_i=str(ri), role_change=bool(rj != ri),
                               k_change=bool(K.get(str(rj), "none") != K.get(str(ri), "none")))
                rows.append(row)
    return day, rows, time.time() - t0


def share(x, w=None):
    return round(100 * float(x.mean()), 3) if len(x) else float("nan")


def summary(S, fit_end):
    out = {}
    for part, X in (("all", S), ("fit", S[S["date"] <= fit_end]), ("test", S[S["date"] > fit_end])):
        if not len(X):
            continue
        B = X[X["lim_band"]]
        enc = X.groupby(["date", "enc"])
        encB = B.groupby(["date", "enc"])
        Er = B[B["earlier"]]
        out[part] = dict(
            steps=len(X), encounters=enc.ngroups,
            steps_in_band=len(B), encounters_in_band=encB.ngroups,
            earlier_pct_of_band_steps=share(B["earlier"]),
            earlier_half_pct_of_band_steps=share(B["earlier_half"]),
            encounters_with_earlier_pct=round(100 * float(encB["earlier"].any().mean()), 3) if len(B) else float("nan"),
            role_change_pct_of_earlier_steps=share(Er["role_change"]),
            role_change_pct_of_band_steps=share(B["role_change"]),
            k_change_steps=int(B["k_change"].fillna(False).astype(bool).sum()) if "k_change" in B else 0,
            k_change_pct_of_band_steps=share(B["k_change"].fillna(False).astype(bool)) if "k_change" in B else float("nan"),
            encounters_with_k_change_pct=round(100 * float(B.assign(kc=B["k_change"].fillna(False).astype(bool)).groupby(["date", "enc"])["kc"].any().mean()), 3)
                                         if "k_change" in B and len(B) else float("nan"),
            urgent_miss_steps=int(X["urgent_miss"].sum()),
            urgent_miss_encounters=int(enc["urgent_miss"].any().sum()),
            urgent_miss_pct_of_steps=share(X["urgent_miss"]),
            limiting_urgent_steps=int(X["lim_urgent"].sum()),
            role_pairs_on_earlier_steps={f"{a} -> {b}": int(v) for (a, b), v in
                                         Er.groupby(["role_j", "role_i"]).size().sort_values(ascending=False).head(10).items()},
        )
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--run", default=RUN)
    a.add_argument("--part", default="test", choices=["test", "fit", "all"])
    a.add_argument("--days", nargs="*", default=[])
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--stats", action="store_true", help="only the summary again, from limiting_check_{part}.csv")
    A = a.parse_args()
    os.environ["PYTHONPATH"] = os.pathsep.join([str(HERE.parent / "src"), os.environ.get("PYTHONPATH", "")])
    from tern import config
    if A.stats:
        S = pd.read_csv(config.OUT / f"limiting_check_{A.part}.csv", keep_default_na=False, na_values=[""])
        S["date"] = S["date"].astype(str)
        res = dict(run=A.run, part="from csv", days=int(S["date"].nunique()), band_nm=config.BAND, guard=[config.GUARD_D, config.GUARD_T],
                   summary=summary(S, config.FIT_END))
        (config.OUT / f"limiting_check_{A.part}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))
        return
    days = A.days or config.days("val" if A.part == "test" else A.part)
    print(f"run {A.run}: {len(days)} days, {A.workers} workers -> {config.OUT}", flush=True)
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max(1, min(A.workers, len(days))), mp_context=mp.get_context("spawn")) as ex:
        fut = [ex.submit(day_rows, d) for d in days]
        for n, f in enumerate(as_completed(fut), 1):
            day, r, sec = f.result()
            rows += r
            print(f"  {n}/{len(days)}  {day}  {len(r)} steps  {sec:.0f} s  (elapsed {time.time() - t0:.0f} s)", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(config.OUT / f"limiting_check_{A.part}.csv", index=False)
    res = dict(run=A.run, part=A.part, days=len(days), band_nm=config.BAND, guard=[config.GUARD_D, config.GUARD_T], summary=summary(S, config.FIT_END))
    (config.OUT / f"limiting_check_{A.part}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
