"""
Settings. Everything a user may change is in four files: configs/data.json (data extraction), configs/method.json (the
method), configs/baselines.json (the other methods) and configs/run.json (data folder, output, size of the run). Each value
has a description under the same key with a leading underscore. This module reads them once and gives them names.

    TERN_CONFIGS   folder with the four files (default: ./configs if present, else the configs/ of the repository)
    TERN_SET       values that replace those of the files for one command, as JSON: {"method": {"gain_min_nm": 0.1}, "baselines": {...}}.
                   Used by the additional tests (experiments/sensitivity.py, tune_planners.py); noted in env.json of the record
    TERN_RUN       name of the run = sub-folder of the output folder (set by the command line option --run)
"""
import json
import os
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent


def config_dir():
    if os.environ.get("TERN_CONFIGS"):
        return Path(os.environ["TERN_CONFIGS"]).resolve()
    here = Path.cwd() / "configs"
    return here if (here / "method.json").exists() else PKG.parents[1] / "configs"


def merged(old, new, where):
    """old with the values of new in place; a key that old does not hold is an error (a misspelt setting must not pass unseen)."""
    out = dict(old)
    for k, v in new.items():
        if k not in old:
            raise SystemExit(f"TERN_SET: {where}.{k} is not a setting")
        out[k] = merged(old[k], v, f"{where}.{k}") if isinstance(old[k], dict) and isinstance(v, dict) else v
    return out


def load(name):
    """A configuration file without its description keys, with the values of TERN_SET in place."""
    raw = json.loads((config_dir() / f"{name}.json").read_text(encoding="utf-8"))
    return merged({k: v for k, v in raw.items() if not k.startswith("_")}, json.loads(os.environ.get("TERN_SET") or "{}").get(name, {}), name)


M, R, B, D = load("method"), load("run"), load("baselines"), load("data")
BASE = config_dir().parent
DATA = (BASE / R["data_dir"]).resolve()                    # the data folder (made by 'tern data')
ROOT = DATA / "days"                                       # one sub-folder per day
RUN = os.environ.get("TERN_RUN", "default")
OUT = (BASE / R["output_dir"]).resolve() / RUN             # everything this run writes
LOG = OUT / "logs"
FIT_END = R["fit_end"]


def days(part="all"):
    """Days found in the data folder: 'fit' (up to FIT_END), 'val' (after it) or 'all'."""
    if not ROOT.is_dir():
        raise SystemExit(f"data folder not found: {ROOT}  (run 'tern data', or set data_dir in {config_dir() / 'run.json'}; see data/README.md)")
    d = sorted(x.name for x in ROOT.iterdir() if (x / "encounters.parquet").exists())
    return [x for x in d if part == "all" or (x <= FIT_END) == (part == "fit")]


# ---------------------------------------------------------------- fixed by the data format
NM, KN = 1852.0, 1852.0 / 3600.0          # metres per nautical mile; m/s per knot
DT = 10.0                                 # s, time step of the tracks
EVENTS = ["avoid", "free", "adjust", "switch", "return", "post"]         # kinds of command change found upstream
GIVE = {"HEADON": 1, "CROSS_GIVEWAY": 1, "OVERTAKING": 1, "CROSS_STANDON": 0, "OVERTAKEN": 0}      # role class [rule]
ROLE_N = {"HEADON": 0, "CROSS_GIVEWAY": 1, "CROSS_STANDON": 2, "OVERTAKING": 3, "OVERTAKEN": 4}

# ---------------------------------------------------------------- configs/method.json
OWN_TYPES, OWN_LEN, BIG, PILOT_DIST = tuple(M["own_types"]), float(M["own_len_m"]), tuple(M["big_types"]), M["pilot_dist_nm"]
STEP, OBS, R_SCENE, WIN = M["step"], M["obs_steps"], M["scene_radius_nm"] * NM, float(M["window_s"])
T_HEAD, K_RATE, T_SPEED = M["response"]["t_head"], M["response"]["k_rate"], M["response"]["t_speed"]
DELAY, SIM_DT = float(M["response"]["delay_s"]), float(M["response"]["sim_dt_s"])
BAND, LEVEL = M["band_nm"], M["level_nm"]
TURN_MIN, DU_MIN, GAIN_MIN = float(M["turn_min_deg"]), M["du_min"], M["gain_min_nm"]
AMPLE_Q = float(M["ample_quantile"])                      # study ablation, step need: the quantile of the crews' opening turns that the trigger examined there waits for
DB, TB, SB, RB = M["bins"]["dcpa_pred"], M["bins"]["tcpa_min"], M["bins"]["dist_real"], M["bins"]["dcpa_plan"]
SHRINK = M["shrink"]
GUARD_D, GUARD_T = M["guard"]["dcpa_nm"], M["guard"]["tcpa_min"]
SKIP_PASSED = bool(M.get("skip_passed", False))           # m_t(c) leaves out the ships whose TCPA under the command c is 0
OT_START = float(os.environ.get("TERN_OT_START_NM", M.get("overtaking", {}).get("start_nm", 0)))      # n mile; 0: no overtaking relation is kept
PLANT, WARM = dict(M["plant"]), int(round(M["warm_start_min"] * 60 / DT))        # response of the simulated ships; steps of 10 s
EXTEND, CUM_LEVEL, NET_SEEDS = int(round(M["extend_min"] * 60 / DT)), float(M["cum_level"]), tuple(M["net_seeds"])
if PLANT["delay_s"] < STEP * DT or PLANT["delay_s"] % (STEP * DT):
    raise SystemExit(f"configs/method.json: plant.delay_s must be a multiple of {STEP * DT:g} s, at least one")
TEST_KIND, TEST_BAND, TEST_GAIN, TEST_N = M["test_set"]["kind"], float(M["test_set"]["band_nm"]), float(M["test_set"]["gain_nm"]), int(M["test_set"]["n"])
if TEST_KIND not in ("main", "random", "tune"):
    raise SystemExit(f"configs/method.json: test_set.kind '{TEST_KIND}' is not known (main, random, tune)")
CLOSED = ("A", "Nin", "R")                                # groups of the test set that are run in the multi-ship closed loop
OT_END = float(os.environ.get("TERN_OT_END_NM", M.get("overtaking", {}).get("end_nm", 1)))            # n mile
CHOICES = dict(when=("table", "now", "net", "const", "dcpa", "cum"), take=("plane", "net"), open=("crews", "band", "all"), back=("table", "now", "passed"),
               rules=("on", "off"), guard=("set", 0.1, 0.3), scale=(1, 0.5, 2, 4), seed=(0, 1, 2))      # a version = these choices; the first value of each is the agent of the paper
VERSIONS = {k: {**{c: v[0] for c, v in CHOICES.items()}, **x} for k, x in M["versions"].items()}                      # a choice a version leaves out takes the first value
MAIN, KINDS, ABLATION = M["main"], tuple(os.environ["TERN_KINDS"].split(",") if os.environ.get("TERN_KINDS") else M["kinds"]), tuple(M["ablation"])
PAIRS = tuple(tuple(p) for p in M.get("pairs", []))           # (with, without, part): versions that differ in one choice
LABEL = {"crew": "Crews (AIS record)", "kvo": "COLREGs-VO (Kuwata 2014)", "zvo": "VO primitives (Zhang 2025)", "ism": "Rule predicates (Krasowski 2025)",
         "hbpvo": "HB-PVO, curve fitted here (Yuan 2026)", "hbpvo_pub": "HB-PVO, published curve (Yuan 2026)", "sbmpc": "SB-MPC (Johansen 2016)",
         "keep": "Keep the plan", **{k: v["label"] for k, v in VERSIONS.items()}}
for _k, _v in VERSIONS.items():
    _bad = [c for c in _v if c not in CHOICES and c not in ("label", "short")] + [f"{c}: {_v[c]}" for c in CHOICES if _v[c] not in CHOICES[c]]
    if _bad:
        raise SystemExit(f"configs/method.json: version '{_k}': {_bad} is not known. A version is four choices: " + "; ".join(f"{c} ({', '.join(map(str, v))})" for c, v in CHOICES.items())
                         + ". A file written for an earlier version of the code holds other keys: take the configs/method.json of this version")
if MAIN not in KINDS:
    raise SystemExit("configs/method.json: 'main' must be one of 'kinds'")
for _k in (MAIN,) + KINDS + ABLATION + tuple(x for p in PAIRS for x in p[:2]):
    if _k not in VERSIONS:
        raise SystemExit(f"configs/method.json: '{_k}' is listed but not defined in versions")
DELTA = np.arange(-60, 61, 1.0)           # course row around the command in force (deg)
USET = np.round(np.arange(0.2, 1.2001, 0.05), 2)                          # speed column (ratio to the plan speed)
PS, US = np.arange(-90, 91, 3.0), USET    # the whole plane, as drawn and as searched by the other methods

# ---------------------------------------------------------------- configs/run.json
WORKERS, N_DRAWS, N_NONE = R["workers"], R["n_draws"], R["n_none"]
BASELINES, CASES_PER_KIND, N_TIMING = tuple(R["baselines"]), R["cases_per_kind"], R["n_timing"]
for _k in BASELINES:
    if _k not in ("kvo", "zvo", "ism", "hbpvo", "hbpvo_pub", "sbmpc", "keep"):
        raise SystemExit(f"configs/run.json: unknown method '{_k}' in baselines (kvo, zvo, ism, hbpvo, hbpvo_pub, sbmpc, keep)")
