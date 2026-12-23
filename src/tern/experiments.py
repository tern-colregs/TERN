"""
Stage checks (part of 'tern experiments'): the checks of the paper beside the ablation. Each step runs one script of experiments/
(its docstring says which part of the paper it backs) in its own process, with the run of this command (TERN_RUN).

Two steps make a second run beside the run, from a copy of its results (without the whole-scene measures and the logs):
    causal   results/<run>_causal: stage validate again with the causal observation of the other ships' velocity
             (TERN_OBS=causal), its whole-scene measures, and the comparison with the run          (Section 6.4.4)
    dec30    results/<run>_dec30: the four published planners deciding every 30 s (TERN_DEC_S=30), their whole-scene
             measures, and the comparison with the run                                              (Table 17)
"""
import os
import shutil
import subprocess
import sys
import time

from tern import config
from tern.config import OUT, PKG
from tern.util import log

FOLDER = PKG.parents[1] / "experiments"
PLANNERS = ["kvo", "zvo", "ism", "hbpvo", "hbpvo_pub"]


def _env(**extra):
    e = {k: v for k, v in os.environ.items() if k not in ("TERN_OBS", "TERN_DEC_S", "TERN_SCENE_METHODS")}
    e.update(TERN_RUN=config.RUN, **extra)
    return e


def _call(cmd, workers, keep=None, **extra):
    """Run a command; keep: file of the run that receives what it prints (for a script that writes no file of its own)."""
    log.info("   " + " ".join(str(c) for c in cmd) + "".join(f"   [{k}={v}]" for k, v in extra.items()))
    out = open(OUT / keep, "w", encoding="utf-8") if keep else None
    r = subprocess.run([str(c) for c in cmd], cwd=FOLDER, env=_env(TERN_WORKERS=str(workers), **extra), stdout=out)
    if out:
        out.close()
        log.info((OUT / keep).read_text(encoding="utf-8"))
    if r.returncode:
        raise SystemExit(f"failed (return code {r.returncode}): {' '.join(str(c) for c in cmd)}")


def script(file, *args, keep=None):
    def run(workers):
        _call([sys.executable, FOLDER / file, *args], workers, keep)
    return run


def _copy(name):
    """results/<run>_<name>: a copy of the results of the run without the whole-scene measures, the showcase and the logs."""
    dst = OUT.parent / f"{config.RUN}_{name}"
    if dst.exists():
        old = dst.with_name(f"{dst.name}_old_{time.strftime('%Y%m%d-%H%M%S')}")
        dst.rename(old)
        log.info(f"   {dst.name} -> {old.name}")
    shutil.copytree(OUT, dst, ignore=lambda d, names: [n for n in names if os.path.samefile(d, OUT) and n in ("scene_metrics", "showcase", "logs", "figures")])
    return dst.name


def tern_cmd(run, *args):
    return [sys.executable, "-m", "tern", *args, "--run", run]


def causal(workers):
    run = _copy("causal")
    w = ["--workers", workers]
    _call(tern_cmd(run, "evaluate", "--only", "validate:replay", "validate:multi", "validate:summary", "--force", *w), workers, TERN_OBS="causal")
    _call(tern_cmd(run, "evaluate", "--only", "scene", "--force", *w), workers, TERN_OBS="causal",
          TERN_SCENE_METHODS="crew,keep,agent,agent_like,net")
    _call([sys.executable, FOLDER / "causal_compare.py"], workers)


def dec30(workers):
    run = _copy("dec30")
    w = ["--workers", workers]
    _call(tern_cmd(run, "evaluate", "--only", "compare:replay", "compare:multi", "--force", *w), workers, TERN_DEC_S="30")
    _call(tern_cmd(run, "evaluate", "--only", "scene", "--force", *w), workers, TERN_DEC_S="30",
          TERN_SCENE_METHODS=",".join(["crew", "keep", *PLANNERS]))
    _call([sys.executable, FOLDER / "decision_period_compare.py"], workers)


# (step, function, output files of the run, what it backs)
STEPS = [("response", script("response_constants.py"), ["response_constants.json"], "constants of the ship-response model (Section 4.2)"),
         ("onset", script("onset_simulation.py"), ["onset_simulation.json"], "manoeuvre onset on simulated tracks (Section 4.2)"),
         ("noise", script("noise_check.py"), ["noise_check_all.json"], "noise of the command reconstruction (Section 4.2)"),
         ("merge", script("merge_sensitivity.py"), ["merge_sensitivity.json"], "sensitivity to the merge thresholds (Table 2)"),
         ("limiting", script("limiting_target.py", "--part", "fit"), ["limiting_check_fit.json"], "does the limiting target hide a more urgent one?"),
         ("concurrent", script("concurrent_targets.py", keep="concurrent_targets.txt"), ["concurrent_targets.txt"], "table H with several pressing targets"),
         ("crew_ck", script("crew_directional.py"), ["crew_ck.json"], "directional condition of the crews' commands (Table 8)"),
         ("roles", script("outcomes_by_role.py"), ["role_outcomes.json"], "passing outcomes by role (Tables 10 and 12)"),
         ("close", script("close_passages.py"), ["close_noact_summary.json"], "close passages of TERN without a command"),
         ("review", script("review_numbers.py"), ["review_recheck.json", "scene_metrics/pairs_eq18.json"], "fixed conflict pairs (Eq. 18) and other counts"),
         ("hbpvo", script("hbpvo_original.py", "--json", str(OUT / "hbpvo_original.json")), ["hbpvo_original.json"], "HB-PVO on the scenarios of its paper"),
         ("lookahead", script("causal_velocity.py"), ["obs_lookahead.json"], "information after the decision step in the observed velocity"),
         ("causal", causal, ["causal_scene_check.json"], "causal observation of the velocity (Section 6.4.4)"),
         ("dec30", dec30, [f"../{config.RUN}_dec30/dec30_compare.csv"], "published planners deciding every 30 s (Table 17)")]
