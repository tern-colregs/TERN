"""
Stage 5 - validate the agent on the validation days (data the tables have never seen).

Test set (tern.agent.test_set):   A     the crew's first change is an opening turn inside the band
                                 Nin   the origin enters the predicted band, the crew changed nothing
                                 Nout  a sample of encounters without conflict and without action
Steps:
    replay    every encounter, 5 draws per agent version; the other ships follow their recorded tracks  -> replay.parquet
              (with the passing class towards every conflict ship and the summed turn of every run)
    multi     the encounters that enter the band, as multi-ship scenes: world 0 (nobody decides) and
              world M (every cargo ship and tanker of the scene runs the agent)                         -> multi.parquet,
                                                                                                           multi_pairs.parquet
    summary   safe passage and likeness to the crews, per version, each number with a 95 % interval
              from drawing the validation days again; how often the plane check set a step             -> validate.json

    tern evaluate [--workers 2] [--only validate:replay validate:multi validate:summary] [--force]
"""
import json

import pandas as pd

from tern.config import CHOICES, CLOSED, KINDS, N_DRAWS, VERSIONS
from tern import agent
from tern import metrics
from tern import closed_loop as worlds
from tern.util import log, parallel, repairing, write, write_json


def choices(k):
    """The four choices that make version k what it is (configs/method.json, with the first value for a choice left out)."""
    return {c: VERSIONS[k][c] for c in CHOICES}


def same(note, k):
    """Were the runs noted as 'note' made by version k as it is defined now? A note written by an earlier version of the code holds further keys (plane,
    speed, tables, late, check); they are parts of the design that every version shares now. It names the return only where the
    return is not table B."""
    return note is not None and all(note.get(c, CHOICES[c][0]) == v for c, v in choices(k).items())


def _made(name):
    """The choices every version of <name>.parquet was run with, noted beside the file when it is written. None: there is no note."""
    f = agent.OUT / f"{name}_versions.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _note(name, who):
    (agent.OUT / f"{name}_versions.json").write_text(json.dumps({k: choices(k) for k in sorted(who) if k in VERSIONS}, indent=1), encoding="utf-8")


SHARED = {"crew", "none"}                                   # rows every version of a file shares: the crews (replay), the runs without any action (multi-ship world)


def _missing(kinds, name, keep):
    """keep: a version already in <name>.parquet is not run again if its choices are still the same; a version whose choices have
    changed, or that is no longer listed, is taken out of the file. Returns (versions to run, rows kept, were shared rows taken out).
    The runs that are kept must belong to the present test set: if they do not, the command stops and says so (new runs would be of
    other encounters); with --repair these versions are run again, and the versions that do belong are kept. The rows every version
    shares are read the same way: with --repair, shared rows of another test set are taken out, and the runs made now write them
    again (every run of a day writes them for the encounters of the present test set)."""
    f = agent.OUT / f"{name}.parquet"
    if not (keep and f.exists()):
        return list(kinds), None, False
    old, made = pd.read_parquet(f), _made(name)
    have = set(old["who"]) - SHARED
    if made is None:
        log.info(f"   {name}.parquet: the choices its versions were run with are not on record; they are taken as unchanged")
    kept = {k for k in have if k in kinds and (made is None or same(made.get(k), k))}
    shared = SHARED & set(old["who"])
    ok = metrics.keep_fit(agent.test_set()[0], [name], kept | shared, f"{name}.parquet, versions that would be kept", log)      # kept runs and new runs must be of the same encounters
    gone = shared - ok                                       # --repair: shared rows of another test set
    kept &= ok
    todo = [k for k in kinds if k not in kept]
    log.info(f"   {name}.parquet holds {sorted(have)}; kept as they are: {sorted(kept)}" + (f"; run again or dropped (changed, of another test set, or no longer listed): {sorted(have - kept)}" if have - kept else ""))
    if gone:
        log.info(f"   {name}.parquet: its rows {sorted(gone)}, which every version shares, are of another test set: they are taken out" + (" and written again by the runs made now" if todo else ""))
    return todo, old[old["who"].isin(kept | (shared - gone))], bool(gone)


def replay_versions(kinds, name, workers, keep=False):
    """Replay of the versions 'kinds' on the test set -> <name>.parquet (also used by the extra study 'ablation')."""
    kinds, old, cut = _missing(kinds, name, keep)
    if not kinds:
        if cut:                                              # only the shared rows were of another test set: the file is written without them
            write(old, name)
        log.info("   no version is missing: nothing to run")
        return None if cut else False                        # False: nothing was made (tern.util.run_steps)
    E, _ = agent.test_set()
    log.info(f"   test set: {E['group'].value_counts().to_dict()}; versions {kinds}; {N_DRAWS} draws each")
    rows = []
    for _, r, _ in parallel(agent.replay_day, [(d, g.to_dict("records"), N_DRAWS, list(kinds)) for d, g in E.groupby("date")], workers, "replay"):
        rows += r
    new = pd.DataFrame(rows)
    if old is not None and "crew" in set(old["who"]):        # the rows of the crews are in the file already
        new = new[new["who"] != "crew"]
    out = new if old is None else pd.concat([old, new], ignore_index=True)
    write(out, name)
    _note(name, set(out["who"]))


def multi_versions(kinds, name, name_pairs, workers, keep=False):
    """Multi-ship closed loop of the versions 'kinds' -> <name>.parquet, <name_pairs>.parquet."""
    kinds, old, cut = _missing(kinds, name, keep)
    if not kinds and not cut:
        log.info("   no version is missing: nothing to run")
        return False                                         # nothing was made (tern.util.run_steps)
    old_p = None if old is None else pd.read_parquet(agent.OUT / f"{name_pairs}.parquet")
    if old_p is not None:
        old_p = old_p[old_p["who"].isin(set(old["who"]))]         # the pairs of the versions that are kept
    if not kinds:                                            # only the shared rows were of another test set: both files are written without them
        write(old, name)
        write(old_p, name_pairs)
        return log.info("   no version is missing: nothing to run")
    E, _ = agent.test_set()
    E = E[E["group"].isin(CLOSED)]
    log.info(f"   test set, encounters that enter the band: {E['group'].value_counts().to_dict()}; versions {kinds}; {N_DRAWS} draws each")
    rows, pairs = [], []
    for _, r, p, _ in parallel(worlds.day_runs, [(d, g.to_dict("records"), N_DRAWS, list(kinds)) for d, g in E.groupby("date")], workers, "multi"):
        rows += r
        pairs += p
    new, new_p = pd.DataFrame(rows), pd.DataFrame(pairs)
    if old is not None:
        if "none" in set(old["who"]):                        # the runs without any action ('none') are in the file already
            new, new_p = new[new["who"] != "none"], new_p[new_p["who"] != "none"]
        new, new_p = pd.concat([old, new], ignore_index=True), pd.concat([old_p, new_p], ignore_index=True)
    write(new, name)
    write(new_p, name_pairs)
    _note(name, set(new["who"]))


def replay(workers):
    replay_versions(KINDS, "replay", workers)


def multi(workers):
    multi_versions(KINDS, "multi", "multi_pairs", workers)


def summary(workers):
    out = metrics.compare(("crew",) + KINDS)
    metrics.show(out, log)
    write_json(out, "validate")


def off(*files):
    """For STALE: with --repair, a reason to run a step whose results exist, if runs in its files do not belong to the present test set."""
    def reason():
        bad = metrics.off_test_set(agent.test_set()[0], files=files) if repairing() else []
        return f"--repair: the runs of {sorted({p['who'] for p in bad})} do not belong to the present test set" if bad else ""
    return reason


STEPS = [("replay", replay, ["replay.parquet"], "the agent on recorded encounters"),
         ("multi", multi, ["multi.parquet", "multi_pairs.parquet"], "the agent against itself, multi-ship closed loop"),
         ("summary", summary, ["validate.json"], "safe passage and likeness to the crews")]
STALE = dict(replay=off("replay"), multi=off("multi"))
