"""
Run records, logging, progress and small file helpers.

Every command writes a record of itself to   <output>/<run>/logs/<YYYYmmdd-HHMMSS>_<command>/
    run.log        everything, with times: every log line and every step of every count (on the screen a count is one
                   bar that is rewritten in place; the file keeps one line per step)
    configs/       copy of the configuration files used
    env.json       command line, versions of Python and the libraries, git commit of the code, data folder
    summary.json   every step: done or skipped, seconds, output files; written at the end (also after an error)
The first command of a run also keeps the configuration in <output>/<run>/configs/; a later command of the same run
warns if a setting has changed since.
"""
import json
import logging
import multiprocessing
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib import metadata

import numpy as np
import pandas as pd

from tern import __version__, config
from tern.config import LOG, OUT

log = logging.getLogger("tern")


class _Screen(logging.StreamHandler):
    """The screen. On a terminal it stays short: ONE line, rewritten in place, shows what is being done now - the last log line or the
    progress bar. Only the lines that close a step, warnings, failures and the last line of the run stay on the screen. Every line is
    in run.log (its place is printed first). With --verbose, or when the output is not a terminal (sent to a file), every line is
    printed as it comes."""
    bar = 0                                                 # length of the line now being rewritten (0: none)
    live = False                                            # set by start_run
    KEEP = ("WARNING", "FAILED", "STOPPED", "finished in", "record:", ": done in", "skipped", "Traceback")

    def emit(self, record):
        msg = record.getMessage()
        if _Screen.live and "\n" not in msg and not any(k in msg for k in _Screen.KEEP):
            return live_line(f"{time.strftime('%H:%M:%S')}  {msg.strip()}", self.stream)
        if _Screen.bar:
            self.stream.write("\r" + " " * _Screen.bar + "\r")
            _Screen.bar = 0
        super().emit(record)


def live_line(text, out=None):
    """Rewrite the one live line of the screen (cut to the width of the terminal, so that it never wraps and can be rewritten)."""
    out = out or sys.stdout
    text = text[:max(shutil.get_terminal_size((120, 20)).columns - 1, 20)]
    out.write("\r" + text + " " * max(_Screen.bar - len(text), 0))
    out.flush()
    _Screen.bar = len(text)


def _to(handler, text):
    """One line to one handler only (the log file or the screen), in the format of the log."""
    if handler is not None:
        handler.handle(log.makeRecord(log.name, logging.INFO, "", 0, text, (), None))


def _clock(s):
    s = int(max(s, 0))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def progress(name, done, n, t0, note="", record=True, left="left"):
    """One step of a count that runs from 0 to n (t0 = time.time() at its start).
    Log file: one line per call, so the record is complete (record=False: an update that only moves the clock on the screen).
    Screen: one bar, rewritten in place, with the share done, the time elapsed and the time left; it ends with a line break when
    done reaches n. If the output is not a terminal (sent to a file), a plain line at every tenth of the way instead."""
    el, shown = time.time() - t0, f"{done:.1f}" if isinstance(done, float) else str(done)
    rest = el / done * (n - done) if 0 < done < n else None
    if record:
        _to(_run.get("file"), f"   {name}  {shown}/{n}   elapsed {el:5.0f} s" + ("" if rest is None else f"   {left} {rest:5.0f} s") + (f"   {note}" if note else ""))
    out = _run["screen"].stream if _run.get("screen") is not None else sys.stdout
    if not (hasattr(out, "isatty") and out.isatty()):
        if record and n and (done >= n or done * 10 // n != (done - 1) * 10 // n):
            line = f"   {name}  {shown}/{n}   elapsed {el:5.0f} s" + ("" if rest is None else f"   {left} {rest:5.0f} s") + (f"   {note}" if note else "")
            if _run.get("screen") is not None:
                _to(_run["screen"], line)
            else:                                           # a script run on its own (experiments/): the line goes to the screen
                print(line, flush=True)
        return
    k = int(24 * done / n) if n else 24
    bar = (f"{time.strftime('%H:%M:%S')}     {name}  [{'#' * k}{'.' * (24 - k)}] {shown}/{n}  {int(100 * done / max(n, 1)):3d}%   elapsed {_clock(el)}"
           + ("" if rest is None else f"   {left} {_clock(rest)}") + (f"   {note}" if note else ""))
    bar = bar[:max(shutil.get_terminal_size((120, 20)).columns - 1, 20)]
    end = done >= n and not _Screen.live                    # live screen: a finished bar is not kept, the next line takes its place
    out.write("\r" + bar + " " * max(_Screen.bar - len(bar), 0) + ("\n" if end else ""))
    out.flush()
    _Screen.bar = 0 if end else len(bar)
_run = dict(dir=None, steps=[], t0=0.0, command="", ran=set(), force=False, repair=False, file=None, screen=None)


def _settings(folder):
    return {p.name: {k: v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if not k.startswith("_")} for p in sorted(folder.glob("*.json"))}


def start_run(command, argv):
    """Open the record of this command and send the log to it and to the screen."""
    rec = LOG / f"{time.strftime('%Y%m%d-%H%M%S')}_{command}"
    (rec / "configs").mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers = [logging.FileHandler(rec / "run.log", encoding="utf-8"), _Screen(sys.stdout)]
    for h in log.handlers:
        h.setFormatter(fmt)
    _run.update(file=log.handlers[0], screen=log.handlers[1])
    _Screen.live = bool(hasattr(sys.stdout, "isatty") and sys.stdout.isatty() and not os.environ.get("TERN_VERBOSE"))
    for p in config.config_dir().glob("*.json"):
        shutil.copy(p, rec / "configs" / p.name)
    kept = OUT / "configs"
    if kept.is_dir():
        old, new = _settings(kept), _settings(rec / "configs")
        changed = [f"{f}: {k}" for f in new for k in new[f] if old.get(f, {}).get(k) != new[f][k]]
        if changed:
            log.info(f"WARNING  settings changed since this run started: {', '.join(changed)}")
            log.info("         results of earlier stages were made with the old values; re-run them with --force or use another --run")
    else:
        shutil.copytree(rec / "configs", kept)
    versions = {}
    for lib in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "pyproj", "pillow", "torch", "matplotlib"):
        try:
            versions[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            versions[lib] = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.PKG, capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    env = dict(command=" ".join(["tern"] + list(argv)), started=time.strftime("%Y-%m-%d %H:%M:%S"), run=config.RUN, tern=__version__,
               commit=commit, python=sys.version.split()[0], platform=platform.platform(), libraries=versions,
               overrides={k: v for k, v in sorted(os.environ.items()) if k.startswith("TERN_") and k not in ("TERN_RUN", "TERN_VERBOSE")},
               configs=str(config.config_dir()), data_dir=str(config.ROOT), output=str(OUT))
    (rec / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    _run.update(dir=rec, steps=[], t0=time.time(), command=command, ran=set())
    log.info(f"run '{config.RUN}'   record: {rec}")
    return rec


def end_run(error=None):
    s = dict(command=_run["command"], ok=error is None, seconds=round(time.time() - _run["t0"], 1), steps=_run["steps"], error=error)
    (_run["dir"] / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    log.info(f"{'finished' if error is None else 'FAILED'} in {s['seconds']:.0f} s   record: {_run['dir']}" + ("   (every line: run.log there; --verbose prints them)" if _Screen.live else ""))


def run_steps(stage, steps, workers, only=(), force=False, stale=None, needs=None, repair=False):
    """steps = [(name, function(workers), [output files], what it does), ...]. A step whose outputs exist is skipped,
    unless force is set or an earlier step of this command has run (its results would be out of date).
    only = names of the steps to run; they run even if their outputs exist, and nothing else runs.
    stale = {step name: function() -> reason}: a step whose outputs exist runs all the same if its function gives a reason
    (stage compare: a method listed in configs/run.json that its files do not hold yet).
    repair: see repairing().
    needs = names of the stages whose results this stage reads (None: every stage before it). A step that has run in a stage this
    stage does not read from leaves its results valid: the ablation does not read the results of stage compare, so a new method
    there does not make it run its versions again."""
    _run["force"], _run["repair"] = bool(force), bool(repair)
    redo = bool(_run["ran"] if needs is None else _run["ran"] & set(needs))      # a stage this one reads from has run something in this command
    unknown = [x for x in only if x not in [s[0] for s in steps]]
    if unknown:
        raise SystemExit(f"{stage} has no step {unknown}; steps: {[s[0] for s in steps]}")
    for n, (name, fn, outputs, what) in enumerate(steps, 1):
        tag, rec = f"[{stage} {n}/{len(steps)}] {name}", dict(stage=stage, step=name, outputs=outputs)
        _run["steps"].append(rec)
        if only and name not in only:
            rec["status"] = "not asked"
            continue
        if not only and not force and not redo and outputs and all((OUT / f).exists() for f in outputs):
            why = (stale or {}).get(name, lambda: "")()
            if not why:
                log.info(f"{tag}: outputs exist, skipped (--force to redo)")
                rec["status"] = "skipped"
                continue
            log.info(f"{tag}: outputs exist, but {why}")
        log.info(f"{tag}: {what}")
        t0 = time.time()
        rec["status"] = "failed"
        did = fn(workers)
        rec.update(status="done" if did is not False else "nothing to do", seconds=round(time.time() - t0, 1))
        if did is not False:                                # a step that found nothing to do leaves the later ones as they are
            redo = True
            _run["ran"].add(stage)
        log.info(f"{tag}: done in {rec['seconds']:.0f} s")


def ran():
    """Stages that have made something in this command."""
    return set(_run["ran"])


def forced():
    """Was --force given? (A step that keeps the part of its output that is still valid redoes all of it then.)"""
    return _run["force"]


def repairing():
    """Was --repair given? Then runs that do not belong to the present test set are made again (and only those, where a step keeps
    what is valid). Without it a step that meets such runs stops and says so: the cause can be a wrong setting, and then nothing
    should be made again."""
    return _run["repair"]


def keeps(*stages):
    """May a step that runs although its files exist keep the runs in them that are still valid? Yes with --repair - unless --force
    is given, or one of the named stages (those the runs are made from) has run in this command: then every run is out of date.
    The ablation asks this for its two files: after stage validate has been repaired its steps run again, but only the versions
    that do not belong to the present test set are made again; the versions that do are kept."""
    return bool(_run["repair"] and not _run["force"] and not (_run["ran"] & set(stages)))


def failure():
    """Log the current exception and return one line about it."""
    log.info(traceback.format_exc())
    return traceback.format_exc().strip().splitlines()[-1]


def parallel(fn, tasks, workers, name, beat=60):
    """Run fn over the tasks in processes, with the progress of the count (progress()): on the screen one bar whose clock moves
    every 2 s, so a long task never looks like a stop; in the log file one line each time a task finishes, and one line every
    'beat' seconds while nothing finishes. The results come back in the order of the tasks. The processes are started fresh
    ('spawn') on every system."""
    t0, n, out, done, last = time.time(), len(tasks), [None] * len(tasks), 0, time.time()
    tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    with ProcessPoolExecutor(min(workers, max(n, 1)), mp_context=multiprocessing.get_context("spawn")) as ex:
        index = {ex.submit(fn, t): i for i, t in enumerate(tasks)}
        left = set(index)
        progress(name, 0, n, t0, record=False)
        while left:
            ready, left = wait(left, timeout=2 if tty else beat, return_when=FIRST_COMPLETED)
            running = f"{min(workers, len(left))} tasks running"
            if not ready and time.time() - last >= beat:      # nothing finished for a while: the record says that the tasks are still running
                _to(_run.get("file"), f"   {name}  {done}/{n}   elapsed {time.time() - t0:5.0f} s   {running}")
                if not tty:
                    _to(_run.get("screen"), f"   {name}  {done}/{n}   elapsed {time.time() - t0:5.0f} s   {running}")
                last = time.time()
            for f in ready:
                out[index[f]] = f.result()
                done += 1
                last = time.time()
                progress(name, done, n, t0, note=running if left else "")
            if not ready:
                progress(name, done, n, t0, note=running, record=False)
    yield from out


def read(name, **kw):
    return pd.read_parquet(OUT / f"{name}.parquet", **kw)


def write(df, name):
    df.to_parquet(OUT / f"{name}.parquet", index=False)
    log.info(f"   saved {name}.parquet: {len(df)} rows")


def clean(v):
    """Plain Python values for JSON: numpy types converted, nan and inf replaced by None."""
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def write_json(obj, name):
    (OUT / f"{name}.json").write_text(json.dumps(clean(obj), separators=(",", ":"), default=str), encoding="utf-8")
    log.info(f"   saved {name}.json")


def read_json(name):
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def quant(x, qs=(.25, .5, .75)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, qs)] if len(x) else [np.nan] * len(qs)
