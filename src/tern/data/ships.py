"""
Ship length and type from AIS only, filled across days.

The analysis uses only what the ships reported themselves. For a ship on a given day:

    length  1. the length reported that day (static.parquet: 'length', otherwise a + b)
            2. otherwise the length reported on the nearest other day (earlier day on a tie)
            3. otherwise unknown (None): an encounter whose own ship has no length is not analysed
    type    the same order with 'ship_type'

size_source / type_source record which case applied: 'same_day', 'other_day' or None.
Output: <data>/ships.parquet (one row per day and ship with a valid value).
"""
import os
from datetime import date as Date

import numpy as np
import pandas as pd

from ..util import log


def day_values(day_dir):
    """Valid length and type of every ship of one day."""
    p = os.path.join(day_dir, "static.parquet")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["mmsi", "length", "ship_type"])
    st = pd.read_parquet(p, columns=["mmsi", "length", "a", "b", "ship_type"])
    L = st["length"].where(st["length"] > 0)
    ab = (st["a"] + st["b"]).where((st["a"] >= 0) & (st["b"] >= 0) & (st["a"] + st["b"] > 0))
    out = pd.DataFrame(dict(mmsi=st["mmsi"].astype("int64"), length=L.fillna(ab),
                            ship_type=st["ship_type"].where(st["ship_type"].notna(), None)))
    return out[out["length"].notna() | out["ship_type"].notna()]


def build(days_dir, days, out_path):
    """ships.parquet: one row per day and ship with a valid length or type; returns the lookup (ShipInfo)."""
    rows = []
    for d in days:
        v = day_values(os.path.join(days_dir, d))
        if len(v):
            rows.append(v.assign(date=d))
    T = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["mmsi", "length", "ship_type", "date"])
    T.to_parquet(out_path, index=False)
    log.info(f"   ships: {T['mmsi'].nunique() if len(T) else 0} ships with a length or type on {len(days)} days")
    return ShipInfo(T)


def _ord(d):
    return Date.fromisoformat(str(d)).toordinal()


class ShipInfo:
    def __init__(self, T):
        self.L, self.type = {}, {}
        for col, store in (("length", self.L), ("ship_type", self.type)):
            x = T[T[col].notna()]
            for m, g in x.groupby("mmsi"):
                store[int(m)] = (np.array([_ord(d) for d in g["date"]]), g[col].to_numpy(), list(g["date"]))

    @staticmethod
    def _pick(store, m, day):
        rec = store.get(int(m))
        if rec is None:
            return None, None
        ords, vals, dates = rec
        o = _ord(day)
        hit = np.flatnonzero(ords == o)
        if len(hit):
            return vals[hit[0]], "same_day"
        dist = np.abs(ords - o) * 2 + (ords > o)               # nearest day, earlier day first on a tie
        return vals[int(np.argmin(dist))], "other_day"

    def for_day(self, day, mmsis):
        """{mmsi: dict(L, size_source, type, type_source)} for the ships of one day."""
        out = {}
        for m in mmsis:
            L, ls = self._pick(self.L, m, day)
            t, ts = self._pick(self.type, m, day)
            out[int(m)] = dict(L=(float(L) if L is not None else None), size_source=ls,
                               type=(str(t) if t is not None else None), type_source=ts)
        return out
