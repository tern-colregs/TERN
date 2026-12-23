"""
Reading one day of AIS reports (M0) and cleaning and resampling the tracks (M1).

M0 (read_day): from the unified table of download.py
    M0-2 drop rows without a valid time or without a 9-digit MMSI
    M0-3 analysis table: device class A (read.keep_device_classes), inside the study area -> dynamic.parquet
    M0-4 replay table: classes A and B inside the area + display_margin_deg -> reports.parquet. Same ship, same second:
         the first report is kept; conflict = 1 if their positions differ. Sorted by (time block, MMSI, time).
    M0-5 static table, one row per MMSI -> static.parquet
         length, width, draught: median of the day's positive values (weighted by number of reports)
         A, B, C, D: the most frequent complete set; name, call sign, IMO, ship type: the most frequent valid value

M1 (clean_day): dynamic.parquet -> tracks.parquet (mmsi, seg, k, x, y, vx, vy, status, special, mismatch); t = k dt
    M1-1 sort by (mmsi, t); same ship and same time: keep the first report
    M1-2 SOG >= 102.2 and COG >= 360 become missing
    M1-3 remove moored, at anchor, aground; flag the Rule 18 statuses (special); drop ships with fewer than 3 reports
    M1-4 project to UTM 32N (EPSG 25832) and compute the meridian convergence of every point
    M1-5 remove isolated jumps (two passes): implied speed to the previous and to the next point both above 40 kn;
         the first point (last point) of a ship by the leg after (before) it
    M1-6 split at a new ship or a gap > 120 s; drop segments shorter than 30 min
    M1-7 resample to the grid k dt (dt = 10 s): positions linear, COG through sine and cosine, status = latest report
    M1-8 centred moving average of the positions over 60 s, then the time derivative gives (vx, vy); flag points whose
         derived speed or course disagrees with SOG/COG
    M1-9 split again where the speed is below 2 kn and drop short pieces again
"""
import json
import os
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pyproj import Transformer

from ..util import log
from .download import NULL_TEXT

KN = 0.514444                  # knot in m/s, as the tracks were made with (core/tracks.py uses the same value)
PARQUET = dict(compression="zstd", compression_level=9)
KEYS = ("lat_min", "lat_max", "lon_min", "lon_max")


def write_json(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)


def boxes(region):
    """Enabled boxes of the study area as dicts (name, lat_min, lat_max, lon_min, lon_max)."""
    if "boxes" in region:
        raw = [b for b in region["boxes"] if b.get("enabled", True)]
    else:
        raw = [dict(region, name=region.get("name", "box1"))]
    out, names = [], set()
    for i, b in enumerate(raw, 1):
        missing = [k for k in KEYS if k not in b]
        if missing:
            raise ValueError(f"configs/data.json -> region: box {i} lacks {missing}")
        bb = dict(name=str(b.get("name") or f"box{i}"), **{k: float(b[k]) for k in KEYS})
        if not (-90 <= bb["lat_min"] < bb["lat_max"] <= 90 and -180 <= bb["lon_min"] < bb["lon_max"] <= 180):
            raise ValueError(f"configs/data.json -> region: box '{bb['name']}' has min >= max or values out of range")
        if bb["name"] in names:
            raise ValueError(f"configs/data.json -> region: box name '{bb['name']}' is used twice")
        names.add(bb["name"])
        out.append(bb)
    if not out:
        raise ValueError("configs/data.json -> region: no enabled box")
    return out


# ------------------------------------------------------------------ M0
DYN_COLS = ["t", "mmsi", "lat", "lon", "status", "sog", "cog", "heading"]
STATIC_COLS = ["mmsi", "cls", "name", "callsign", "imo", "ship_type", "length", "width", "draught", "a", "b", "c", "d"]
CLS_CODE = {"A": 1, "B": 2}
CLS_NAME = {1: "A", 2: "B"}
REP_SCHEMA = [("mmsi", pa.int32()), ("t", pa.int32()), ("lat", pa.float32()), ("lon", pa.float32()),
              ("sog", pa.float32()), ("cog", pa.float32()), ("heading", pa.float32()),
              ("status", pa.string()), ("cls", pa.int8()), ("conflict", pa.int8())]


def valid_imo(v):
    """IMO number: 7 digits; the sum of the first six times 7..2 ends in the seventh digit."""
    s = str(v).strip()
    if s.upper().startswith("IMO"):
        s = s[3:].strip()
    if not re.fullmatch(r"\d{7}", s) or s == "0000000":
        return None
    return s if sum(int(s[i]) * (7 - i) for i in range(6)) % 10 == int(s[6]) else None


def clean_text(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    s = str(v).strip()
    return None if s.lower() in NULL_TEXT else s


def static_counts(tbl):
    """M0-5 (per block): how often each combination of static values occurs. Every report carries the
    static fields, and the number of combinations is small."""
    df = tbl.select(STATIC_COLS).to_pandas()
    return df.groupby(STATIC_COLS, dropna=False).size().rename("n").reset_index()


def weighted_median(v, w):
    ok = np.isfinite(v) & (v > 0)
    if not ok.any():
        return np.nan
    v, w = v[ok], w[ok]
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return float(v[o][np.searchsorted(c, c[-1] / 2)])


def weighted_mode(values, w):
    best, bw = None, 0
    acc = {}
    for x, n in zip(values, w):
        if x is None or (isinstance(x, float) and x != x):
            continue
        acc[x] = acc.get(x, 0) + n
        if acc[x] > bw:
            best, bw = x, acc[x]
    return best, len(acc)


def build_static(parts):
    """M0-5 (merge): one row per MMSI."""
    if not parts:
        return pd.DataFrame(columns=STATIC_COLS + ["n_reports", "static_variant_fields"])
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(STATIC_COLS, dropna=False)["n"].sum().reset_index()
    for c in ["name", "callsign", "ship_type"]:
        df[c] = df[c].map(clean_text)
    df["imo"] = df["imo"].map(lambda v: valid_imo(v) if clean_text(v) else None)
    rows = []
    for mmsi, g in df.groupby("mmsi", sort=True):
        w = g["n"].to_numpy(float)
        r = dict(mmsi=int(mmsi), n_reports=int(w.sum()))
        cls_w = g.groupby("cls")["n"].sum()
        r["cls"] = "/".join(CLS_NAME.get(int(k), "?") for k in cls_w.sort_values(ascending=False).index)
        variant = []
        for c in ["name", "callsign", "imo", "ship_type"]:
            r[c], k = weighted_mode(list(g[c]), w)
            if k > 1:
                variant.append(c)
        for c in ["length", "width", "draught"]:
            v = g[c].to_numpy(float)
            r[c] = weighted_median(v, w)
            if len(np.unique(v[np.isfinite(v) & (v > 0)])) > 1:
                variant.append(c)
        abcd = g[["a", "b", "c", "d"]].to_numpy(float)
        ok = np.isfinite(abcd).all(1) & (abcd >= 0).all(1) & (abcd[:, 0] + abcd[:, 1] > 0) & (abcd[:, 2] + abcd[:, 3] > 0)
        tup, k = weighted_mode([tuple(x) for x in abcd[ok]], w[ok])
        r["a"], r["b"], r["c"], r["d"] = tup if tup else (np.nan,) * 4
        if k > 1:
            variant.append("abcd")
        r["static_variant_fields"] = "|".join(variant)
        rows.append(r)
    return pd.DataFrame(rows)[STATIC_COLS + ["n_reports", "static_variant_fields"]]


def finish_reports(parts, block_s, path):
    """M0-4 (merge): remove duplicates, flag same-second position conflicts, write sorted by time block."""
    if not parts:
        pq.write_table(pa.table({c: pa.array([], t) for c, t in REP_SCHEMA}), path, **PARQUET)
        return 0, 0
    tbl = pa.concat_tables(parts).combine_chunks()
    n = tbl.num_rows
    mm = tbl["mmsi"].to_numpy()
    tt = tbl["t"].to_numpy()
    order = np.lexsort((np.arange(n), tt, mm))                    # same ship, same second: keep file order
    mm, tt = mm[order], tt[order]
    lat = tbl["lat"].to_numpy(zero_copy_only=False)[order]
    lon = tbl["lon"].to_numpy(zero_copy_only=False)[order]
    dup = np.r_[False, (mm[1:] == mm[:-1]) & (tt[1:] == tt[:-1])]
    moved = np.r_[False, (np.abs(np.diff(lat)) > 1e-5) | (np.abs(np.diff(lon)) > 1e-5)]
    first = np.maximum.accumulate(np.where(~dup, np.arange(n), 0))      # first row of each same-second group
    conflict_grp = np.zeros(n, bool)
    np.logical_or.at(conflict_grp, first[dup & moved], True)
    keep = ~dup
    out = tbl.take(pa.array(order[keep])).append_column("conflict", pa.array(conflict_grp[keep].astype(np.int8)))
    blk = (out["t"].to_numpy() // block_s).astype(np.int64)
    o2 = np.lexsort((out["t"].to_numpy(), out["mmsi"].to_numpy(), blk))
    out = out.take(pa.array(o2))
    blk = blk[o2]
    cuts = np.r_[0, np.flatnonzero(np.diff(blk)) + 1, len(blk)]
    with pq.ParquetWriter(path, out.schema, **PARQUET) as w:
        for a, b in zip(cuts[:-1], cuts[1:]):
            w.write_table(out.slice(int(a), int(b - a)), row_group_size=int(b - a))
    return out.num_rows, int(out["conflict"].to_numpy().sum())


def _inside(x, lo_lat, hi_lat, lo_lon, hi_lon):
    return pc.and_(pc.and_(pc.greater_equal(x["lat"], lo_lat), pc.less_equal(x["lat"], hi_lat)),
                   pc.and_(pc.greater_equal(x["lon"], lo_lon), pc.less_equal(x["lon"], hi_lon)))


def _inside_any(x, bs, m=0.0):
    """Inside at least one box of the region (widened by m degrees)."""
    out = None
    for b in bs:
        one = _inside(x, b["lat_min"] - m, b["lat_max"] + m, b["lon_min"] - m, b["lon_max"] + m)
        out = one if out is None else pc.or_(out, one)
    return out


def read_day(src, adapter, cfg, day_dir):
    """M0 for one day: dynamic.parquet, reports.parquet, static.parquet, meta.json in day_dir. Returns the counts."""
    rd, bs = cfg["read"], boxes(cfg["region"])
    os.makedirs(day_dir, exist_ok=True)
    est_rows = adapter.estimate_rows(src)
    day = adapter.day_of(src)
    log.info(f"   input: {adapter.label(src)} ({adapter.size_of(src) / 1e6:,.1f} MB uncompressed, about {est_rows:,} rows)")
    m = float(rd.get("display_margin_deg", 0.0))
    keep_cls = pa.array(rd["keep_device_classes"], pa.string())
    disp_cls = pa.array(rd.get("display_device_classes", rd["keep_device_classes"]), pa.string())
    cls_keys = pa.array(list(CLS_CODE.keys()), pa.string())
    cls_vals = np.array([0] + list(CLS_CODE.values()), np.int8)
    dyn_path = os.path.join(day_dir, "dynamic.parquet")
    writer = None
    rep_parts, stat_parts = [], []
    n_in = n_out = n_disp = 0
    for tbl, n_raw in adapter.read_batches(src, cfg):                                       # M0-1
        n_in += n_raw
        valid = pc.fill_null(pc.and_(pc.is_valid(tbl["t"]),                                # M0-2
                                     pc.and_(pc.greater_equal(tbl["mmsi"], 100000000),
                                             pc.less_equal(tbl["mmsi"], 999999999))), False)
        mask = pc.and_(pc.is_in(tbl["device"], value_set=keep_cls), _inside_any(tbl, bs))       # M0-3
        sel = tbl.filter(pc.and_(pc.fill_null(mask, False), valid))
        n_out += sel.num_rows
        dyn = sel.select(DYN_COLS)
        if writer is None:
            writer = pq.ParquetWriter(dyn_path, dyn.schema, compression="zstd")
        writer.write_table(dyn)
        dtbl = tbl.filter(pc.fill_null(pc.and_(pc.is_in(tbl["device"], value_set=disp_cls), valid), False))   # M0-4
        code = pa.array(cls_vals[pc.fill_null(pc.add(pc.index_in(dtbl["device"], value_set=cls_keys), 1), 0)
                                 .to_numpy(zero_copy_only=False)])
        dtbl = dtbl.append_column("cls", code)
        stat_parts.append(static_counts(dtbl))                                                # M0-5
        pos = dtbl.filter(pc.fill_null(_inside_any(dtbl, bs, m), False))
        if pos.num_rows:
            rep_parts.append(pa.table({
                "mmsi": pc.cast(pos["mmsi"], pa.int32()), "t": pc.cast(pos["t"], pa.int32()),
                "lat": pc.cast(pos["lat"], pa.float32()), "lon": pc.cast(pos["lon"], pa.float32()),
                "sog": pc.cast(pos["sog"], pa.float32()), "cog": pc.cast(pos["cog"], pa.float32()),
                "heading": pc.cast(pos["heading"], pa.float32()), "status": pos["status"], "cls": pos["cls"]}))
            n_disp += pos.num_rows
        if len(stat_parts) > 50:                                                              # bound the memory
            stat_parts = [pd.concat(stat_parts).groupby(STATIC_COLS, dropna=False)["n"].sum().reset_index()]
    if writer is not None:
        writer.close()
    else:                                                   # empty input: write an empty table
        pq.write_table(pa.table({c: pa.array([], pa.float64()) for c in DYN_COLS}), dyn_path)
    n_rep = n_conf = 0
    if rd.get("save_reports", True):
        n_rep, n_conf = finish_reports(rep_parts, int(rd.get("report_block_s", 1800)), os.path.join(day_dir, "reports.parquet"))
        log.info(f"   M0 replay table: {n_rep:,} reports ({n_disp - n_rep:,} same-second duplicates removed, {n_conf:,} position conflicts)")
    del rep_parts
    st = build_static(stat_parts)
    st.to_parquet(os.path.join(day_dir, "static.parquet"), index=False, **PARQUET)
    write_json(os.path.join(day_dir, "meta.json"), dict(day=day, source="DMA", input=adapter.label(src)))
    n_ships = len(st)
    n_a = int(st["cls"].astype(str).str.startswith("A").sum()) if n_ships else 0
    log.info(f"   M0: read {n_in:,} rows, kept {n_out:,} ({n_out / max(n_in, 1):.1%}); static table {n_ships} ships "
        f"({n_a} mainly class A)")
    return dict(rows_in=n_in, rows_kept=n_out, reports=n_rep, report_conflicts=n_conf, ships=n_ships, day=day)


# ------------------------------------------------------------------ M1
def project(lon, lat, epsg):
    """M1-4: project the whole table at once; convergence = grid bearing of a small step towards true north (deg)."""
    tr = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    x, y = tr.transform(lon, lat)
    xn, yn = tr.transform(lon, lat + 1e-3)
    return np.asarray(x), np.asarray(y), np.degrees(np.arctan2(np.asarray(xn) - x, np.asarray(yn) - y))


def ship_sizes(mm):
    """Number of reports of the ship of every row."""
    _, inv, cnt = np.unique(mm, return_inverse=True, return_counts=True)
    return cnt[inv]


def remove_spikes(mm, t, x, y, v_phys):
    """M1-5: keep mask after removing isolated jumps."""
    keep = np.ones(len(t), bool)
    for _ in range(2):
        idx = np.flatnonzero(keep)
        if len(idx) < 3:
            break
        m, tt, xx, yy = mm[idx], t[idx], x[idx], y[idx]
        same = m[1:] == m[:-1]
        sp = np.hypot(np.diff(xx), np.diff(yy)) / np.maximum(np.diff(tt), 1e-3)
        sp = np.where(same, sp, np.nan)
        n = len(idx)
        prev = np.full(n, np.nan); prev[1:] = sp                 # speed from the previous point
        nxt = np.full(n, np.nan); nxt[:-1] = sp                  # speed to the next point
        prev2 = np.full(n, np.nan); prev2[1:] = prev[:-1]        # leg before the previous one
        nxt2 = np.full(n, np.nan); nxt2[:-1] = nxt[1:]           # leg after the next one
        big = ship_sizes(m) >= 3
        with np.errstate(invalid="ignore"):
            interior = (prev > v_phys) & (nxt > v_phys)
            first = np.isnan(prev) & (nxt > v_phys) & (nxt2 <= v_phys)
            last = np.isnan(nxt) & (prev > v_phys) & (prev2 <= v_phys)
        bad = (interior | first | last) & big
        if not bad.any():
            break
        keep[idx[bad]] = False
    return keep


def split_runs(mask):
    """Runs of True in a boolean sequence as [(start, end + 1), ...]."""
    m = np.concatenate([[False], mask, [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def centered_mean(a, w):
    """M1-8: centred moving average, window [i - w//2, i + w - w//2 - 1]; fewer points at the edges."""
    n = len(a)
    lo, hi = w // 2, w - w // 2 - 1
    cs = np.concatenate([[0.0], np.cumsum(a)])
    i = np.arange(n)
    s, e = np.maximum(0, i - lo), np.minimum(n, i + hi + 1)
    return (cs[e] - cs[s]) / (e - s)


def resample_segment(t, x, y, conv, sog, cog, st, sp, c):
    """M1-7 to M1-9 for one segment: a list of pieces, each a dict of columns."""
    dt = c["dt_s"]
    k0, k1 = int(np.ceil(t[0] / dt)), int(np.floor(t[-1] / dt))
    if k1 <= k0:
        return []
    k = np.arange(k0, k1 + 1)
    tg = k * dt
    r = dict(k=k, t=tg, x=np.interp(tg, t, x), y=np.interp(tg, t, y), conv=np.interp(tg, t, conv))
    ok = np.isfinite(sog)
    r["sog"] = np.interp(tg, t[ok], sog[ok]) if ok.sum() >= 2 else np.full(len(k), np.nan)
    cr = np.radians(cog)
    ok = np.isfinite(cr)
    if ok.sum() >= 2:
        r["cog"] = np.degrees(np.arctan2(np.interp(tg, t[ok], np.sin(cr[ok])), np.interp(tg, t[ok], np.cos(cr[ok])))) % 360
    else:
        r["cog"] = np.full(len(k), np.nan)
    pos = np.clip(np.searchsorted(t, tg, side="right") - 1, 0, len(t) - 1)
    r["status"], r["special"] = st[pos], sp[pos]
    w = max(1, int(round(c["smooth_window_s"] / dt)))                                       # M1-8
    r["vx"] = np.gradient(centered_mean(r["x"], w), dt)
    r["vy"] = np.gradient(centered_mean(r["y"], w), dt)
    r["speed_kn"] = np.hypot(r["vx"], r["vy"]) / KN
    r["course_deg"] = np.degrees(np.arctan2(r["vx"], r["vy"])) % 360
    cog_grid = (r["cog"] + r["conv"]) % 360
    dcourse = np.abs((r["course_deg"] - cog_grid + 180) % 360 - 180)
    with np.errstate(invalid="ignore"):
        r["mismatch"] = (np.abs(r["speed_kn"] - r["sog"]) > c["mismatch_speed_kn"]) | \
                        ((r["sog"] > 2) & (dcourse > c["mismatch_course_deg"]))
    out = []
    for a, b in split_runs(r["speed_kn"] >= c["sog_min_kn"]):                                # M1-9
        if (b - a - 1) * dt >= c["min_segment_s"]:
            out.append({key: v[a:b] for key, v in r.items()})
    return out


def clean_day(day_dir, cfg):
    """M1 for one day: tracks.parquet from dynamic.parquet. Returns the counts."""
    c = cfg["clean"]
    d = pd.read_parquet(os.path.join(day_dir, "dynamic.parquet"))
    stats = dict(ships_in=int(d["mmsi"].nunique()), ships_out=0, segments=0)
    d = d.sort_values(["mmsi", "t"], kind="stable").drop_duplicates(["mmsi", "t"], keep="first")     # M1-1
    sog = d["sog"].to_numpy(float).copy()                                                         # M1-2
    cog = d["cog"].to_numpy(float).copy()
    sog[sog >= c["invalid"]["sog_ge"]] = np.nan
    cog[cog >= c["invalid"]["cog_ge"]] = np.nan
    keep = ~d["status"].isin(c["drop_status"]).to_numpy()                                         # M1-3
    mm = d["mmsi"].to_numpy()[keep]
    sel = np.flatnonzero(keep)[ship_sizes(mm) >= 3]
    mm, t = d["mmsi"].to_numpy()[sel], d["t"].to_numpy(float)[sel]
    sog, cog = sog[sel], cog[sel]
    status_cat = pd.Categorical(d["status"].to_numpy()[sel])
    st_codes = status_cat.codes
    special = d["status"].isin(c["special_status"]).to_numpy()[sel]
    x, y, conv = project(d["lon"].to_numpy()[sel], d["lat"].to_numpy()[sel], c["utm_epsg"])       # M1-4
    k5 = remove_spikes(mm, t, x, y, c["v_phys_kn"] * KN)                                          # M1-5
    k5 &= ship_sizes(np.where(k5, mm, -1)) >= 3
    mm, t, x, y, conv, sog, cog, st_codes, special = (a[k5] for a in (mm, t, x, y, conv, sog, cog, st_codes, special))
    if len(t) == 0:
        starts = ends = np.array([], int)
    else:
        new = np.r_[True, (mm[1:] != mm[:-1]) | (np.diff(t) > c["max_gap_s"])]                    # M1-6
        starts = np.flatnonzero(new)
        ends = np.r_[starts[1:], len(t)]
    long_ = (t[ends - 1] - t[starts]) >= c["min_segment_s"]
    starts, ends = starts[long_], ends[long_]
    parts, ships = [], set()
    for a, b in list(zip(starts, ends)):
        for sub in resample_segment(t[a:b], x[a:b], y[a:b], conv[a:b], sog[a:b], cog[a:b], st_codes[a:b], special[a:b], c):
            sub["mmsi"] = np.full(len(sub["k"]), mm[a])
            sub["seg"] = np.full(len(sub["k"]), len(parts))
            parts.append(sub)
            ships.add(int(mm[a]))
    stats["ships_out"], stats["segments"] = len(ships), len(parts)
    cols = ["mmsi", "seg", "k", "t", "x", "y", "vx", "vy", "speed_kn", "course_deg", "sog", "cog", "status", "special", "mismatch"]
    if parts:
        tracks = pd.DataFrame({col: np.concatenate([p[col] for p in parts]) for col in cols})
        codes = tracks["status"].to_numpy().astype(int)
        names = np.asarray(status_cat.categories, dtype=object)
        tracks["status"] = pd.Series(np.where(codes >= 0, names[np.clip(codes, 0, None)], None)).astype("string")
    else:
        tracks = pd.DataFrame(columns=cols).astype({"status": "string"})
    stats["points"] = int(len(tracks))
    stats["mismatch_share"] = float(tracks["mismatch"].mean()) if len(tracks) else None
    keep = ["mmsi", "seg", "k", "x", "y", "vx", "vy", "status", "special", "mismatch"]
    tracks[keep].to_parquet(os.path.join(day_dir, "tracks.parquet"), index=False, **PARQUET)
    log.info(f"   M1: {stats['ships_in']} ships in -> {stats['ships_out']} ships, {stats['segments']} segments, "
        f"{stats['points']} points; velocity/SOG mismatch share {stats['mismatch_share']}")
    return stats
