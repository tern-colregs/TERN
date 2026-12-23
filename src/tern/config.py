"""
Settings. Everything a user may change is in four files: configs/data.json (data extraction), configs/method.json (the
method), configs/baselines.json (the other methods) and configs/run.json (data folder, output, size of the run). Each value
has a description under the same key with a leading underscore. This module reads them once and gives them names.

    TERN_CONFIGS   folder with the four files (default: ./configs if present, else the configs/ of the repository)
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


def load(name):
    """A configuration file without its description keys."""
    raw = json.loads((config_dir() / f"{name}.json").read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_")}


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
CHOICES = dict(when=("table", "now", "net"), take=("plane", "net"), open=("crews", "band", "all"), back=("table", "now"))      # a version = four choices; the first value of each is the agent of the paper
VERSIONS = {k: {**{c: v[0] for c, v in CHOICES.items()}, **x} for k, x in M["versions"].items()}                      # a choice a version leaves out takes the first value
MAIN, KINDS, ABLATION = M["main"], tuple(M["kinds"]), tuple(M["ablation"])
PAIRS = tuple(tuple(p) for p in M.get("pairs", []))           # (with, without, part): versions that differ in one choice
LABEL = {"crew": "Crews (AIS record)", "kvo": "COLREGs-VO (Kuwata 2014)", "zvo": "VO primitives (Zhang 2025)", "ism": "Rule predicates (Krasowski 2025)",
         "hbpvo": "HB-PVO, curve fitted here (Yuan 2026)", "hbpvo_pub": "HB-PVO, published curve (Yuan 2026)",
         "keep": "Keep the plan", **{k: v["label"] for k, v in VERSIONS.items()}}
for _k, _v in VERSIONS.items():
    _bad = [c for c in _v if c not in CHOICES and c not in ("label", "short")] + [f"{c}: {_v[c]}" for c in CHOICES if _v[c] not in CHOICES[c]]
    if _bad:
        raise SystemExit(f"configs/method.json: version '{_k}': {_bad} is not known. A version is four choices: " + "; ".join(f"{c} ({', '.join(v)})" for c, v in CHOICES.items())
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
    if _k not in ("kvo", "zvo", "ism", "hbpvo", "hbpvo_pub", "keep"):
        raise SystemExit(f"configs/run.json: unknown method '{_k}' in baselines (kvo, zvo, ism, hbpvo, hbpvo_pub, keep)")
