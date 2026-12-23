"""
Stage 1 - collect the encounters and filter them coarsely.

Input (one folder per day; the format is described in data/README.md):
    tracks.parquet, static.parquet, reports.parquet        the AIS record
    encounters.parquet, changes.parquet                    the encounters and the command changes of every own ship
Steps:
    scan     every pair (own ship, other ship) of every encounter: closest recorded distance, relative speed there,
             minutes within 0.1 n mile; traffic density of the area                  -> pairs.parquet, density.parquet
    select   own ship = cargo ship or tanker of 100 m or more; encounters with a pilot transfer (a pilot boat within
             0.1 n mile) are left out: there the ship slows down for the pilot, it does not avoid a collision
                                                              -> encounters.parquet, exclude.parquet, collect.json
Every later stage reads the encounters through tern.core.plane.encounters(), which applies the same two rules.

    tern process [--workers 2] [--only scan select] [--force]
"""
import numpy as np
import pandas as pd

from tern import config
from tern.config import BIG, DT, KN, NM, OWN_LEN, OWN_TYPES, PILOT_DIST, ROOT, STEP
from tern.core import plane as ap
from tern.util import log, parallel, read, write, write_json

CELL = 250.0                                                # m, cell of the traffic-density map
SMALL = ("fishing", "sailing", "pleasure")


def scan_day(day):
    D = ap.Day(day)
    E = pd.read_parquet(ROOT / day / "encounters.parquet")
    funnel = dict(date=day, found=len(E), status_ok=int((E["status"] == "ok").sum()))
    E = E[(E["status"] == "ok") & E["own_type"].isin(OWN_TYPES) & (E["L_own"] >= OWN_LEN)]
    funnel["own_ship"] = len(E)
    rows = []
    for e in E.itertuples():
        best = {}
        for k in range(int(e.k_start), int(e.k_end) + 1, STEP):
            o = D.own(e.ego, k)
            if o is None:
                continue
            for m, src, p, v, _ in D.targets(e.ego, k, o[0]):
                d = float(np.hypot(*p))
                b = best.setdefault(m, dict(d=np.inf, vrel=np.nan, n=0, src=src))
                b["n"] += d < PILOT_DIST * NM
                if d < b["d"]:
                    b.update(d=d, vrel=float(np.hypot(*(v - o[1])) / KN))
        kind = lambda m: D.typ.get(m) if isinstance(D.typ.get(m), str) else "unknown"
        rows += [dict(date=day, enc=int(e.enc), ego=int(e.ego), mmsi=int(m), src=b["src"], type=kind(m),
                      L=D.L.get(m), d=b["d"] / NM, vrel=b["vrel"], min_close=b["n"] * STEP * DT / 60) for m, b in best.items()]
    s = D.store                                             # traffic density: track points per cell
    cells, n = np.unique(np.c_[np.floor(s.x / CELL), np.floor(s.y / CELL)].astype(np.int32), axis=0, return_counts=True)
    return rows, funnel, pd.DataFrame(dict(ix=cells[:, 0], iy=cells[:, 1], n=n))


def scan(workers):
    rows, funnel, dens = [], [], []
    for r, f, d in parallel(scan_day, config.days(), workers, "scan"):
        rows += r
        funnel.append(f)
        dens.append(d)
    write(pd.DataFrame(rows), "pairs")
    write(pd.concat(dens).groupby(["ix", "iy"], as_index=False)["n"].sum(), "density")
    write(pd.DataFrame(funnel), "collect_days")


def select(workers):
    P, F = read("pairs"), read("collect_days")
    close = P[P["d"] < PILOT_DIST]
    X = close.loc[close["type"] == "pilot", ["date", "enc"]].drop_duplicates()
    write(X, "exclude")
    E = pd.concat([ap.encounters(d).assign(date=d) for d in config.days()], ignore_index=True)
    E["fit"] = E["date"] <= config.FIT_END
    write(E, "encounters")
    kind = np.select([close["type"].isin(BIG), close["type"].isin(SMALL)], ["large vessel", "small craft"], close["type"])
    g = close.assign(kind=kind).groupby("kind").agg(pairs=("d", "size"), vrel=("vrel", "median"), minutes=("min_close", "median"))
    out = dict(days=len(F), fit_days=len(config.days("fit")), val_days=len(config.days("val")),
               found=int(F["found"].sum()), status_ok=int(F["status_ok"].sum()), own_ship=int(F["own_ship"].sum()),
               excluded=len(X), kept=len(E), pairs=len(P), close_pairs=len(close),
               close_pilot=int((close["type"] == "pilot").sum()), close_large=int(close["type"].isin(BIG).sum()),
               close_by_kind=[dict(kind=k, **r) for k, r in g.sort_values("pairs", ascending=False).iterrows()],
               per_day=F.assign(kept=F["date"].map(E.groupby("date").size())).to_dict("records"))
    write_json(out, "collect")
    log.info(f"   encounters found {out['found']}, studied own ships {out['own_ship']}, pilot transfers left out {out['excluded']}, kept {out['kept']}")
    log.info(f"   pairs within {PILOT_DIST} n mile: {out['close_pairs']} (pilot boats {out['close_pilot']}, large vessels {out['close_large']})")


STEPS = [("scan", scan, ["pairs.parquet", "density.parquet", "collect_days.parquet"], "closest distance of every pair; traffic density"),
         ("select", select, ["encounters.parquet", "exclude.parquet", "collect.json"], "own-ship filter and pilot-transfer rule")]
