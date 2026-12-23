"""
Stage data: the AIS record of the study, day by day (tern data).

Steps (each skips the days whose files exist; --force makes them again):
    download   download the DMA archive of each day, read it (M0) and clean the tracks (M1)
               -> days/<date>/tracks.parquet, static.parquet, reports.parquet, meta.json
    episodes   encounter episodes (M2)                         -> days/<date>/episodes.json, companions.json
    ships      ship lengths and types, filled across days      -> ships.parquet
    changes    encounters and their command changes            -> days/<date>/encounters.parquet, changes.parquet

The days are those of configs/data.json -> dates. A day the archive does not hold is reported and left out.
"""
import os
from datetime import date as Date, timedelta

import pandas as pd

from .. import config
from ..util import forced, log, parallel, ran
from . import changes, clean, download, encounters, ships

CFG = config.D
DATA, DAYS = config.DATA, config.ROOT
TRACK_FILES = ("tracks.parquet", "static.parquet", "reports.parquet")


def wanted_days():
    out = []
    for a, b in CFG["dates"]:
        d0, d1 = Date.fromisoformat(a), Date.fromisoformat(b)
        out += [(d0 + timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]
    return sorted(set(out))


def day_dir(day):
    return str(DAYS / day)


def has(day, *files):
    return all(os.path.exists(os.path.join(day_dir(day), f)) for f in files)


def download_day(args):
    day, files = args
    raw = str(DATA / "raw")
    path, kind = download.fetch(day, CFG, files, raw)
    if path is None:
        return day, "not available"
    src = download.member_for(day, path, kind)
    if src is None:
        return day, "not in the archive"
    dd = day_dir(day)
    clean.read_day(src, download, CFG, dd)
    clean.clean_day(dd, CFG)
    os.remove(os.path.join(dd, "dynamic.parquet"))
    if kind == "day" and not CFG.get("keep_raw", False):
        os.remove(path)
    return day, "done"


def get(workers):
    todo = [d for d in wanted_days() if forced() or not has(d, *TRACK_FILES)]
    log.info(f"   {len(wanted_days()) - len(todo)} days already read, {len(todo)} to download")
    if not todo:
        return False
    files = download.list_files(CFG)
    res = list(parallel(download_day, [(d, files) for d in todo], workers, "download"))
    missing = [d for d, s in res if s != "done"]
    if missing:
        log.info(f"   WARNING  {len(missing)} days not available: {', '.join(missing)}")


def episodes_day(day):
    return day, encounters.episodes_day(day_dir(day), CFG)


def episodes(workers):
    days = [d for d in wanted_days() if has(d, "tracks.parquet")]
    todo = [d for d in days if forced() or not has(d, "episodes.json")]
    log.info(f"   {len(days) - len(todo)} days done, {len(todo)} to do")
    if not todo:
        return False
    list(parallel(episodes_day, todo, workers, "episodes"))


_rebuilt = []


def ship_table(workers):
    """Made again when a day was added or changed in this command (a length may come from another day)."""
    if (DATA / "ships.parquet").exists() and not forced() and "data" not in ran():
        log.info("   ships.parquet exists, kept")
        return False
    days = [d for d in wanted_days() if has(d, "tracks.parquet", "episodes.json")]
    ships.build(str(DAYS), days, DATA / "ships.parquet")
    _rebuilt.append(True)


def changes_day(args):
    day, info = args
    return day, changes.changes_day(day, day_dir(day), CFG, info)


def command_changes(workers):
    days = [d for d in wanted_days() if has(d, "tracks.parquet", "episodes.json")]
    todo = [d for d in days if forced() or _rebuilt or not has(d, "encounters.parquet", "changes.parquet")]
    log.info(f"   {len(days) - len(todo)} days done, {len(todo)} to do")
    if not todo:
        return False
    T = pd.read_parquet(DATA / "ships.parquet")
    info = ships.ShipInfo(T)
    tasks = []
    for d in todo:
        mm = pd.read_parquet(os.path.join(day_dir(d), "tracks.parquet"), columns=["mmsi"])["mmsi"].unique()
        tasks.append((d, info.for_day(d, mm)))
    res = list(parallel(changes_day, tasks, workers, "changes"))
    n = pd.DataFrame([dict(day=d, **r) for d, r in res])
    log.info(f"   {int(n['encounters'].sum())} encounters, {int(n['analysed'].sum())} with status ok")


STEPS = [("download", get, [], "download, read and clean the AIS record of every day"),
         ("episodes", episodes, [], "encounter episodes of every day"),
         ("ships", ship_table, [], "ship lengths and types, filled across days"),
         ("changes", command_changes, [], "encounters and their command changes")]
