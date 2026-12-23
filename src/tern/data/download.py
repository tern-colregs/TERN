"""
Download of the Danish Maritime Authority (DMA) AIS archive and its conversion to one unified table.

    list_files(cfg)                 -> {archive name: size} from the S3 listing, or None if unavailable
    fetch(day, cfg, files, raw_dir) -> (path, kind) of the archive that holds the day, kind "day" or "month";
                                       (None, None) if the day is not published
    member_for(day, path, kind)     -> what read_batches should open: a path, or (zip path, CSV name) for monthly archives
    day_of(src)                     -> "YYYY-MM-DD" taken from the file name
    read_batches(src, cfg)          -> iterator of (pyarrow table in the unified schema, raw rows)

Data location
    daily archives   <base_url>[YYYY/]aisdk-YYYY-MM-DD.zip (published a few days after the data day)
    monthly archives <base_url>[YYYY/]aisdk-YYYY-MM.zip   (older data; one CSV per day inside, or one CSV for the month)

Download: read the S3 listing (paged); locate the daily archive, else the monthly one; download to <name>.part with
resume (HTTP Range) and retries; check the size and that the file opens as a zip; rename.

Unified table (one row per AIS position report)
    t          float64  seconds since 00:00 UTC of the day
    mmsi       int64
    device     string   "A", "B", or another lower-case code (base_station, aton, ...)
    lat, lon   float64  degrees (WGS 84)
    status     string   navigational status code (STATUS_CODES), or null
    sog, cog, heading   float64; null where AIS says 'not available' (SOG >= 102.3, COG >= 360, heading >= 360, < 0)
    ship_type  string   type code (lower case, words joined by '_'), or null
    length, width, draught, a, b, c, d   float64  static dimensions (m)
    name, callsign, imo                  string
"""
import os
import re
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pcsv

from ..util import log

STATUS_CODES = [
    "underway_engine", "at_anchor", "not_under_command", "restricted_maneuverability", "constrained_by_draught",
    "moored", "aground", "fishing", "underway_sailing", "towing_astern", "pushing_or_towing_alongside",
    "reserved", "ais_sart", "unknown",
]

SCHEMA = pa.schema([
    ("t", pa.float64()), ("mmsi", pa.int64()), ("device", pa.string()),
    ("lat", pa.float64()), ("lon", pa.float64()), ("status", pa.string()),
    ("sog", pa.float64()), ("cog", pa.float64()), ("heading", pa.float64()),
    ("ship_type", pa.string()),
    ("length", pa.float64()), ("width", pa.float64()), ("draught", pa.float64()),
    ("a", pa.float64()), ("b", pa.float64()), ("c", pa.float64()), ("d", pa.float64()),
    ("name", pa.string()), ("callsign", pa.string()), ("imo", pa.string()),
])

NULL_TEXT = {"", "unknown", "n/a", "na", "null", "none", "nan", "undefined"}


def code_of(text):
    """Turn a type name into a unified code: lower case, non-alphanumeric runs replaced by '_'.
    Null-like text ('Undefined', 'Unknown', empty) gives None."""
    if text is None:
        return None
    s = str(text).strip()
    if s.lower() in NULL_TEXT:
        return None
    return re.sub(r"[^0-9a-z]+", "_", s.lower()).strip("_") or None


def conform(tbl):
    """Check that an adapter's table has the unified columns and types; reorder them."""
    missing = [f.name for f in SCHEMA if f.name not in tbl.column_names]
    if missing:
        raise ValueError(f"adapter output lacks columns {missing}")
    return tbl.select(SCHEMA.names).cast(SCHEMA)


DATE_RE = re.compile(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})")
DAY_ZIP = re.compile(r"^aisdk[-_](\d{4})[-_]?(\d{2})[-_]?(\d{2})\.zip$", re.I)
MONTH_ZIP = re.compile(r"^aisdk[-_](\d{4})[-_]?(\d{2})\.zip$", re.I)
REQUIRED = ("time", "mmsi", "lat", "lon", "sog", "cog")

STATUS_MAP = {
    "Under way using engine": "underway_engine",
    "At anchor": "at_anchor",
    "Not under command": "not_under_command",
    "Restricted maneuverability": "restricted_maneuverability",
    "Restricted manoeuvrability": "restricted_maneuverability",
    "Constrained by her draught": "constrained_by_draught",
    "Moored": "moored",
    "Aground": "aground",
    "Engaged in fishing": "fishing",
    "Under way sailing": "underway_sailing",
    "Power-driven vessel towing astern": "towing_astern",
    "Power-driven vessel pushing ahead or towing alongside": "pushing_or_towing_alongside",
    "Reserved for future amendment [HSC]": "reserved",
    "Reserved for future amendment [WIG]": "reserved",
    "Reserved for future use": "reserved",
    "AIS-SART": "ais_sart",
    "Unknown value": "unknown",
}
DEVICE_MAP = {"Class A": "A", "Class B": "B"}
NUM = ["lat", "lon", "sog", "cog", "heading", "length", "width", "draught", "a", "b", "c", "d"]
TXT = ["time", "device", "status", "ship_type", "name", "imo", "callsign"]


# ---------------------------------------------------------------- download
def _ua(cfg):
    return {"User-Agent": cfg["dma"].get("user_agent", "tern-research/1.0")}


def list_files(cfg):
    """D1: {file name: bytes}; None if the listing is unavailable."""
    d = cfg["dma"]
    files, token = {}, None
    try:
        while True:
            url = d["list_url"] + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
            with urllib.request.urlopen(urllib.request.Request(url, headers=_ua(cfg)), timeout=d["timeout_s"]) as r:
                root = ET.fromstring(r.read())
            ns = {"s": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
            find = (lambda e, t: e.find(f"s:{t}", ns)) if ns else (lambda e, t: e.find(t))
            findall = (lambda e, t: e.findall(f"s:{t}", ns)) if ns else (lambda e, t: e.findall(t))
            for c in findall(root, "Contents"):
                files[find(c, "Key").text] = int(find(c, "Size").text)
            trunc = find(root, "IsTruncated")
            if trunc is not None and trunc.text == "true":
                token = find(root, "NextContinuationToken").text
            else:
                break
        log.info(f"   DMA listing: {len(files)} files")
        return files
    except Exception as e:
        log.info(f"   WARNING  DMA listing failed ({e}); daily file addresses will be tried directly")
        return None


def _locate(day, files, cfg):
    """D2: list of (url, archive name, 'day' or 'month', expected size or None) to try in order; [] if not available.
    With a listing: the daily archive of the day, else the monthly archive, under any folder and either name style.
    Without a listing: the daily and monthly addresses at the top level and in the year folder."""
    base = cfg["dma"]["base_url"]
    y, m, d = day[:4], day[5:7], day[8:10]
    dname, mname = f"aisdk-{day}.zip", f"aisdk-{day[:7]}.zip"
    if files is None:
        return [(base + dname, dname, "day", None), (base + f"{y}/" + dname, dname, "day", None),
                (base + mname, mname, "month", None), (base + f"{y}/" + mname, mname, "month", None)]
    days, months = [], []
    for key, size in files.items():
        b = key.rsplit("/", 1)[-1]
        g = DAY_ZIP.match(b)
        if g and g.groups() == (y, m, d):
            days.append((base + key, b, "day", size))
            continue
        g = MONTH_ZIP.match(b)
        if g and g.groups() == (y, m):
            months.append((base + key, b, "month", size))
    return days + months


def _valid_zip(path, size=None):
    if not os.path.exists(path) or (size is not None and os.path.getsize(path) != size):
        return False
    try:
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def _download(url, dest, size, cfg):
    """D3, D4: resumable download with retries and a final check."""
    d = cfg["dma"]
    if _valid_zip(dest, size):
        log.info(f"   archive already complete: {dest}")
        return dest
    part = dest + ".part"
    chunk = int(d["chunk_mb"]) << 20
    for attempt in range(1, d["retries"] + 1):
        try:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(url, headers=dict(_ua(cfg), **({"Range": f"bytes={have}-"} if have else {})))
            with urllib.request.urlopen(req, timeout=d["timeout_s"]) as r:
                if have and r.status != 206:                     # server ignores Range: start again
                    have = 0
                total = size or (have + int(r.headers.get("Content-Length", 0))) or None
                log.info(f"   download {os.path.basename(dest)}" + (f" ({total / 1e9:.2f} GB)" if total else ""))
                with open(part, "ab" if have else "wb") as f:
                    while True:
                        buf = r.read(chunk)
                        if not buf:
                            break
                        f.write(buf)
            if _valid_zip(part, size):
                os.replace(part, dest)
                return dest
            raise IOError("downloaded file is incomplete or not a valid zip")
        except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                raise FileNotFoundError(url)
            if isinstance(e, urllib.error.HTTPError) and e.code == 416:      # Range beyond the end: already complete
                if _valid_zip(part, size):
                    os.replace(part, dest)
                    return dest
                os.remove(part)
            wait = 5 * 2 ** (attempt - 1)
            log.info(f"   WARNING  download failed (attempt {attempt}/{d['retries']}): {e}; retrying in {wait} s")
            time.sleep(wait)
    raise IOError(f"could not download after {d['retries']} attempts: {url}")


def fetch(day, cfg, files, raw_dir):
    """Download the archive that holds ``day``. Returns (path, kind) or (None, None)."""
    locs = _locate(day, files, cfg)
    if not locs:
        log.info(f"   {day}: not in the DMA listing (not published yet?)")
        return None, None
    os.makedirs(raw_dir, exist_ok=True)
    for url, name, kind, size in locs:
        try:
            return _download(url, os.path.join(raw_dir, name), size, cfg), kind
        except FileNotFoundError:
            log.info(f"   {day}: {url} does not exist")
    return None, None


def _has_day(name, day):
    return day in name or day.replace("-", "") in name or day.replace("-", "_") in name


def member_for(day, path, kind):
    """What to read for this day: the archive itself, (archive, CSV of the day) inside a monthly archive, or
    (archive, CSV of the month, day) when the month is one CSV (its rows are filtered to the day)."""
    if kind != "month":
        return path
    with zipfile.ZipFile(path) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
    member = next((n for n in csvs if _has_day(os.path.basename(n), day)), None)
    if member:
        return (path, member)
    if len(csvs) == 1:
        return (path, csvs[0], day)
    return None


# ---------------------------------------------------------------- reading
def _open(src):
    """(binary stream, label, uncompressed size, file name used for the date)."""
    if isinstance(src, (tuple, list)):
        zpath, member = src[0], src[1]
    elif str(src).lower().endswith(".zip"):
        zpath, member = src, None
    else:
        return open(src, "rb"), os.path.basename(src), os.path.getsize(src), os.path.basename(src)
    zf = zipfile.ZipFile(zpath)
    if member is None:
        csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csvs:
            raise ValueError(f"no CSV file in {zpath}")
        member = csvs[0]
    info = zf.getinfo(member)
    return zf.open(member), f"{os.path.basename(zpath)}:{member}", info.file_size, os.path.basename(member)


def label(src):
    f, lab, _, _ = _open(src)
    f.close()
    return lab


def day_of(src):
    """Date of the data, from the CSV file name (inside the archive if src is a zip)."""
    if isinstance(src, (tuple, list)) and len(src) > 2:
        return src[2]                                   # a month in one CSV: the day was given
    if isinstance(src, str) and not src.lower().endswith(".zip"):
        fname = os.path.basename(src)
    else:
        f, _, _, fname = _open(src)
        f.close()
    m = DATE_RE.search(fname)
    if not m:
        raise ValueError(f"no date (YYYY-MM-DD or YYYYMMDD) in the file name {fname}")
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"


def estimate_rows(src, sample=4 * 1024 * 1024):
    f, _, size, _ = _open(src)
    head = f.read(sample)
    f.close()
    n = head.count(b"\n")
    return int(size / (len(head) / n)) if n > 1 else 1


def _map_strings(arr, fn):
    """Map every distinct string of a pyarrow array through fn (None allowed)."""
    arr = pc.cast(arr, pa.string())
    uniq = pc.unique(arr).to_pylist()
    keys = [u for u in uniq if u is not None]
    if not keys:
        return pa.nulls(len(arr), pa.string())
    vals = pa.array([fn(k) for k in keys], pa.string())
    idx = pc.index_in(arr, value_set=pa.array(keys, pa.string()))
    return pc.take(vals, idx)


def read_batches(src, cfg):
    """Yield the DMA CSV of one day as unified tables (sources/schema.py)."""
    d = cfg["dma"]
    cols = d["columns"]
    inv = {v: k for k, v in cols.items()}
    stream, lab, size, fname = _open(src)
    day0 = int(pd.Timestamp(day_of(src)).timestamp())
    head = stream.peek(65536)[:65536] if hasattr(stream, "peek") else b""
    if head:
        first = head.splitlines()[0].decode("utf-8-sig", "replace")
        names = [x.strip() for x in first.split(",")]
        miss = [k for k in REQUIRED if cols[k] not in names]
        if miss:
            stream.close()
            raise ValueError(f"{lab}: columns {[cols[k] for k in miss]} not in the CSV header {names[:30]}; "
                             f"update configs/data.json -> dma.columns")
    checked = False
    col_types = {cols[k]: pa.float64() for k in NUM}
    col_types.update({cols["mmsi"]: pa.int64(), **{cols[k]: pa.string() for k in TXT}})
    reader = pcsv.open_csv(stream, read_options=pcsv.ReadOptions(block_size=int(cfg["read"].get("block_mb", 64)) << 20),
                           convert_options=pcsv.ConvertOptions(include_columns=list(cols.values()),
                                                               include_missing_columns=True, column_types=col_types))
    try:
        for batch in reader:
            tbl = pa.Table.from_batches([batch]).rename_columns([inv[c] for c in batch.schema.names])
            ts = pc.strptime(tbl["time"], format=d["time_format"], unit="s", error_is_null=True)
            if not checked and len(tbl):
                bad = ts.null_count / len(tbl)
                if bad > 0.5:
                    ex = tbl["time"].slice(0, 3).to_pylist()
                    stream.close()
                    raise ValueError(f"{lab}: {bad:.0%} of the times do not match dma.time_format "
                                     f"'{d['time_format']}' (examples {ex}); update configs/data.json")
                checked = True
            t = pc.subtract(pc.cast(ts, pa.int64()), day0).cast(pa.float64())
            out = {"t": t, "mmsi": tbl["mmsi"]}
            out["device"] = _map_strings(tbl["device"], lambda s: DEVICE_MAP.get(s, code_of(s)))
            out["status"] = _map_strings(tbl["status"], lambda s: STATUS_MAP.get(s, code_of(s)))
            out["ship_type"] = _map_strings(tbl["ship_type"], code_of)
            for c, hi in (("sog", 102.3), ("cog", 360.0), ("heading", 360.0)):        # AIS 'not available'
                v = tbl[c]
                out[c] = pc.if_else(pc.and_(pc.greater_equal(v, 0), pc.less(v, hi)), v, None)
            for c in ("lat", "lon", "length", "width", "draught", "a", "b", "c", "d", "name", "callsign", "imo"):
                out[c] = tbl[c]
            tb = pa.table(out)
            inday = pc.and_(pc.greater_equal(t, 0.0), pc.less(t, 86400.0))        # a month in one CSV, or stray rows
            if pc.sum(pc.cast(inday, pa.int64())).as_py() != len(tb):
                tb = tb.filter(pc.fill_null(inday, False))
            yield conform(tb), batch.num_rows
    finally:
        stream.close()


def size_of(src):
    _, _, size, _ = _open(src)
    return size
