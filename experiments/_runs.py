"""Further runs beside a finished run (used by tune_planners.py, sensitivity.py, overtaking_range.py and common_distance.py).

The finished run (the base run: the run of the command, TERN_RUN) is only read. A further run is a folder results/<base>_<name>/ with
the files of the base run it needs; its settings are given to the commands in TERN_SET (tern/config.py), configs/ is not changed.
"""
import json
import os
import shutil
import subprocess
import sys
import time

from _common import RESULTS, RUN, config

OWN = ("TERN_OT_START_NM", "TERN_OT_END_NM", "TERN_KINDS", "TERN_SET", "TERN_OBS", "TERN_DEC_S", "TERN_SCENE_METHODS")
BASE = RESULTS / RUN
INPUT = ("steps.parquet", "changes.parquet", "rows.pkl", "turns.parquet", "encounters.parquet", "exclude.parquet", "models.pkl", "tables.json", "hbpvo_curve.json")
MISSING_OK = ("exclude.parquet",)                          # written only when the filter of the data left something out
DONE = "further_run.json"
DRAWS = 2                                                  # runs per encounter in the further runs (the base run: 5)


def environment(**new):
    """The environment of a step: none of the settings of a single command from outside, then those given."""
    e = {k: v for k, v in os.environ.items() if k not in OWN and k != "TERN_RUN"}
    e["PYTHONPATH"] = str(config.PKG.parent) + os.pathsep + e.get("PYTHONPATH", "")
    e.update(PYTHONIOENCODING="utf-8", TERN_CONFIGS=str(config.config_dir()))
    return {**e, **{k: str(v) for k, v in new.items()}}


def call(cmd, env, note=""):
    """Run a command and stop if it fails; what was run and how long it took goes to results/<base>_further.log."""
    cmd, t = [str(c) for c in cmd], time.time()
    print("   " + " ".join(cmd[1:]), flush=True)
    with open(RESULTS / f"{RUN}_further.log", "a", encoding="utf-8") as log:
        log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(cmd) + (f"   {note}" if note else "") + "\n")
        log.flush()
        r = subprocess.run(cmd, env=env)
        log.write(f"      return code {r.returncode}, {time.time() - t:.0f} s\n")
    if r.returncode:
        sys.exit(f"stopped: return code {r.returncode}: {' '.join(cmd)}")


def tern(run, workers, *args):
    return [sys.executable, "-m", "tern", *args, "--run", run, "--workers", workers]


def put_aside(dst):
    """Nothing is deleted: a folder that is in the way gets another name."""
    if dst.exists():
        old = dst.with_name(f"{dst.name}_old_{time.strftime('%Y%m%d-%H%M%S')}")
        dst.rename(old)
        print(f"{dst.name}: the folder there is now {old.name}")


def prepare(run, files=INPUT):
    """A new folder with files of the base run."""
    dst = RESULTS / run
    put_aside(dst)
    dst.mkdir()
    for f in files:
        if (BASE / f).exists():
            shutil.copy2(BASE / f, dst / f)
        elif f not in MISSING_OK:
            sys.exit(f"the run {RUN} has no {f}: run 'tern process', 'tern fit' and 'tern evaluate' first")
    return dst


def complete(run, change, methods):
    """Has this run been made with these settings?"""
    f = RESULTS / run / DONE
    if not f.exists():
        return False
    J = json.loads(f.read_text(encoding="utf-8"))
    return J["asked"] == json.loads(json.dumps(change)) and J["methods"] == list(methods)


def play(run, change, methods, workers, refit=False, curve=False, draws=DRAWS, **env):
    """One set of settings: the tables of the agent again (refit) and the response curve of HB-PVO again (curve) if asked for, then the
    whole-scene measures of the methods."""
    dst, asked, methods = prepare(run), change, list(methods)
    if refit:                                                # the versions of the ablation are not part of these runs: without them no network is trained
        change = {**change, "method": {**change.get("method", {}), "ablation": []}}
        env = {**env, "TERN_KINDS": "agent"}
    if draws:
        change = {**change, "run": {"n_draws": int(draws)}}
    e, note = environment(TERN_SET=json.dumps(change), **env), json.dumps(change)
    if refit:
        call(tern(run, workers, "process", "--only", "turns"), e, note)
        call(tern(run, workers, "fit", "--only", "fit", "tables"), e, note)
    if curve:
        call(tern(run, workers, "evaluate", "--only", "curve"), e, note)
    call(tern(run, workers, "evaluate", "--only", "scene", "--force"), {**e, "TERN_SCENE_METHODS": ",".join(["crew", "keep", *methods])}, note)
    (dst / DONE).write_text(json.dumps(dict(base=RUN, asked=asked, set=change, methods=methods, made=time.strftime("%Y-%m-%d %H:%M:%S"))), encoding="utf-8")


def base_ready():
    if not (BASE / "scene_metrics" / "runs.parquet").exists():
        sys.exit(f"the run {RUN} is not complete: scene_metrics/runs.parquet is missing (tern evaluate)")
