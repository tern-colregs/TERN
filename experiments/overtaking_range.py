"""Sensitivity to the range at which an overtaking relation starts (configs/method.json, "overtaking"; Rule 13 (b), (d)).

Rule 13 names no distance. The paper takes 3 n mile for the start (the smallest range at which the sternlight of a ship of 50 m or more
must be visible, Rule 22 (a)) and 1 n mile for the end. This script runs TERN with other values and puts the results side by side.

The run of the command (TERN_RUN) must be finished first, with the values of the configuration (start 3, end 1). It is only read. For
every other value a run of its own is made, <run>_ot<start> or <run>_ot<start>_end<end>:
    1  the files that do not depend on the type of encounter are copied
    2  tern process --only steps rows turns     the types of encounter of the crews' record
    3  tern fit --only fit tables               table H and the distance D, counted again with these types
    4  tern evaluate, stage validate            replay and closed loop of the agent (version 'agent' only)
    5  tern evaluate --only scene               whole-scene measures of the agent, the crews and the kept plan
Then overtaking_compare.py writes results/<run>/overtaking_sensitivity.md and .csv.
The encounters, seeds and draws are those of the base run; the groups of the test set do not depend on the type of encounter.

Usage:
    tern sensitivity --only overtaking                      starts at 2 and 4 n mile, beside the run at 3
    python experiments/overtaking_range.py --ends 0.5 2     also: ends at 0.5 and 2 n mile (start as in the base run)
    python experiments/overtaking_range.py --compare        only the table, from the runs that exist
A run that is complete is skipped (--redo makes it again). A run that stopped is made again from its start.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from _common import OUT, RESULTS, RUN, WORKERS
from _runs import OWN, call, environment, put_aside, tern
from tern.config import OT_END, OT_START

HERE = Path(__file__).resolve().parent
SKIP = ("base_", "abl_", "sens_", "cases", "atlas", "replay", "multi", "validate", "compare", "models", "steps", "rows", "turns", "tables", "need", "limiting")


def name(base, start, end, start0, end0):
    return base if (start, end) == (start0, end0) else f"{base}_ot{start:g}" + ("" if end == end0 else f"_end{end:g}")


def base_ok(folder, start0, end0):
    """The base run must be complete and made with the start and end of the configuration."""
    miss = [f for f in ("changes.parquet", "models.pkl", "replay.parquet", "multi.parquet", "validate.json", "scene_metrics/runs.parquet") if not (folder / f).exists()]
    if miss:
        sys.exit(f"the base run {folder} is not complete: {', '.join(miss)} missing")
    m = json.loads((folder / "configs" / "method.json").read_text(encoding="utf-8")).get("overtaking")
    if m is None or (float(m["start_nm"]), float(m["end_nm"])) != (start0, end0):
        sys.exit(f"the base run {folder} was made with overtaking = {m}, the configuration now says start {start0:g}, end {end0:g}: they must be the same")
    for f in (folder / "logs").glob("*/env.json"):
        o = json.loads(f.read_text(encoding="utf-8")).get("overrides") or {}
        if set(o) & set(OWN):
            sys.exit(f"the base run {folder} holds results made with {o} ({f.parent.name})")


def one(run, start, end, workers, redo):
    dst = RESULTS / run
    done = dst / "overtaking_done.json"
    if done.exists() and not redo:
        return print(f"{run}: complete, skipped")
    put_aside(dst)
    dst.mkdir()
    for f in OUT.iterdir():
        if f.is_file() and f.suffix in (".parquet", ".json") and not f.name.startswith(SKIP):
            shutil.copy2(f, dst / f.name)
    shutil.copytree(OUT / "configs", dst / "configs")
    env = environment(TERN_OT_START_NM=start, TERN_OT_END_NM=end, TERN_KINDS="agent",
                      TERN_SET=json.dumps({"method": {"ablation": []}}))      # without the versions of the ablation no network is trained
    print(f"{run}: start {start:g}, end {end:g} n mile")
    call(tern(run, workers, "process", "--only", "steps", "rows", "turns"), env, run)
    call(tern(run, workers, "fit", "--only", "fit", "tables"), env, run)
    call(tern(run, workers, "evaluate", "--only", "validate:replay", "validate:multi", "validate:summary", "--force"), env, run)
    call(tern(run, workers, "evaluate", "--only", "scene", "--force"), {**env, "TERN_SCENE_METHODS": "crew,keep,agent"}, run)
    done.write_text(json.dumps(dict(start_nm=start, end_nm=end, base=RUN, made=time.strftime("%Y-%m-%d %H:%M:%S"))), encoding="utf-8")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--starts", type=float, nargs="*", default=[2, 3, 4])
    a.add_argument("--ends", type=float, nargs="*", default=[])
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--redo", action="store_true")
    a.add_argument("--compare", action="store_true")
    o = a.parse_args()
    start0, end0 = OT_START, OT_END
    base_ok(OUT, start0, end0)
    todo = [(s, end0) for s in sorted(set(o.starts) | {start0})] + [(start0, e) for e in sorted(set(o.ends) - {end0})]
    runs = [name(RUN, s, e, start0, end0) for s, e in todo]
    if not o.compare:
        for (s, e), r in zip(todo, runs):
            if r != RUN:
                one(r, s, e, o.workers, o.redo)
    have = [(r, s, e) for r, (s, e) in zip(runs, todo) if r == RUN or (RESULTS / r / "overtaking_done.json").exists()]
    cmd = [sys.executable, HERE / "overtaking_compare.py", "--runs", *[f"{r}:{s:g}:{e:g}" for r, s, e in have]]
    sys.exit(subprocess.run([str(c) for c in cmd], env=environment(TERN_RUN=RUN)).returncode)


if __name__ == "__main__":
    main()
