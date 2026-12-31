# Where every result of the paper comes from

Every path below is relative to `results/<run>/` (the paper: run `default`); a step is named as in `tern status`.

## Data and processing (Sections 3-4)

| Paper | Step | File | Code |
|---|---|---|---|
| AIS decoding, cleaning, 10 s resampling | `tern data` (download) | `data/days/<date>/tracks.parquet` | `data/download.py`, `data/clean.py` |
| Encounter episodes | `tern data` (episodes) | `data/days/<date>/episodes.json` | `data/encounters.py` |
| Navigation commands: stable segments, merging, onset, decision time (Table 1) | `tern data` (changes) | `data/days/<date>/encounters.parquet`, `changes.parquet` | `data/changes.py`, `data/command_plane.py` |
| Encounters retained (112,568 found, 73,479 kept; 392 days, 322 fitting, 70 held out) | `process` (scan, select) | `collect.json` | `stages/collect.py` |
| Action plane, decision steps, labels, hindsight | `process` (acts ... episodes) | `steps.parquet`, `changes.parquet`, `turns.parquet`, `hind.parquet`, `episodes.parquet` | `stages/process.py`, `core/plane.py` |
| Checks on the crews: in-band steps, episodes and actions, roles (Table 3), response model | `process` (analyze) | `analysis.json` | `stages/analyze.py` |
| Ship-response constants: T median 36 s (29-45 s), 2 deg in 19 s, settles in 58 s (Section 4.2, Table 1 'R') | `experiments` (response) | `response_constants.json` | `experiments/response_constants.py` |
| Onset detection lag 3-14 s; 60 s velocities about 20 s early (Section 4.2, Table 1 'S') | `experiments` (onset) | `onset_simulation.json` | `experiments/onset_simulation.py` |
| Noise of the reconstruction (2.14 deg, 3.28 %, 1.55 deg; Table 1 'N') | `experiments` (noise) | `noise_check_all.json` | `experiments/noise_check.py` |
| Sensitivity to the merge thresholds (Table 2) | `experiments` (merge) | `merge_sensitivity.json` | `experiments/merge_sensitivity.py` |
| Limiting target and more urgent conflicts (Section 4.3.2: 1.91 %, 10,931 encounters); another ship inside the band that asks for another direction (1.08 % of the steps) | `experiments` (limiting) | `limiting_check_fit.json` | `experiments/limiting_target.py` |

## TERN (Section 5)

| Paper | Step | File | Code |
|---|---|---|---|
| Tables H, D, B (Tables 4, Figures 11, 12b); network | `fit` | `tables.json`, `components.json`, `models.pkl` | `agent.py`, `network.py`, `stages/fit.py` |
| Table H with several pressing targets (18,111 steps, ratio 0.89) | `experiments` (concurrent) | `concurrent_targets.txt` | `experiments/concurrent_targets.py` |
| Moment of the first turn of the crews and of TERN; table H on the test days; background turns; distance reached without the cut at the band edge; origin of the test set; group Nin; passages below 0.1 n mile one by one | `experiments` (further) | `further_checks.json`, `further_checks.md`, `further_nin.csv`, `further_close.csv` | `experiments/further_checks.py` |

## Evaluation (Section 6)

| Paper | Step | File | Code |
|---|---|---|---|
| Replay and closed loop of TERN and the network (Table 8) | `evaluate` (validate) | `validate.json`, `replay.parquet`, `multi*.parquet` | `stages/validate.py`, `agent.py`, `closed_loop.py` |
| Published planners; HB-PVO curve (Table 19: 9,559 samples); comparison (Table 10) | `evaluate` (compare) | `compare.json`, `base_*.parquet`, `hbpvo_curve.json`, `timing.json`, `cases.json` | `stages/compare.py`, `baselines/`, `metrics.py` |
| Whole-scene measures (Table 11, L0.10, Frechet, passing side) | `evaluate` (scene) | `scene_metrics/summary.json` | `stages/scene.py`, `scene_metrics.py` |
| Directional condition of the crews, C_K = 72.35 % (Table 10) | `experiments` (crew_ck) | `crew_ck.json` | `experiments/crew_directional.py` |
| Outcomes by role (Tables 12, 14) | `experiments` (roles) | `role_outcomes.json` | `experiments/outcomes_by_role.py` |
| Close passages without a command (Section 6.4.1) | `experiments` (close) | `close_noact_summary.json` | `experiments/close_passages.py` |
| Fixed conflict pairs, Eq. (18) (0.21 % vs 1.81 %), denominators | `experiments` (review) | `review_recheck.json`, `scene_metrics/pairs_eq18.json` | `experiments/review_numbers.py` |
| HB-PVO on the scenarios of its own paper (Section 6.3) | `experiments` (hbpvo) | `hbpvo_original.json` | `experiments/hbpvo_original.py` |
| Velocity observed from past positions only (Section 6.4.4) | `experiments` (lookahead, causal) | `obs_lookahead.json`, `causal_scene_check.json`, run `<run>_causal` | `experiments/causal_velocity.py`, `experiments/causal_compare.py` |
| Published planners deciding every 30 s (Table 17) | `experiments` (dec30) | run `<run>_dec30`: `dec30_compare.csv`, `.md` | `experiments/decision_period_compare.py` |
| Ablations (Table 13, Figure 18; back_A 94.45 %), steps by turn needed | `experiments` (ablation) | `ablation.json`, `need.json` | `stages/ablation.py` |

## Sensitivity (`tern sensitivity`)

| Subject | Step | File | Code |
|---|---|---|---|
| Settings of the published planners, chosen on the fitting days | `sensitivity` (tune) | `tuning.md`, `tuning.csv`, `tuning_choice.json` | `experiments/tune_planners.py` |
| One setting changed at a time; errors of the ship model; longer runs; encounters drawn at random | `sensitivity` (tests) | `sensitivity.md`, `sensitivity.csv`, runs `<run>_<test>` | `experiments/sensitivity.py`, `experiments/sensitivity_compare.py` |
| Range at which an overtaking relation starts | `sensitivity` (overtaking) | `overtaking_sensitivity.md`, runs `<run>_ot2`, `<run>_ot4` | `experiments/overtaking_range.py`, `experiments/overtaking_compare.py` |
| All planners at 0.52 and at 0.30 n mile; emergency check at 0.3 n mile | `sensitivity` (common) | `common_distance.md`, `.csv`, `.json`, runs `<run>_fixed030_replay`, `<run>_guard03` | `experiments/common_distance.py` |
| Hull overlap (size and antenna place of the AIS static data) | `evaluate` (scene) | `scene_metrics/summary.json`, `scene_metrics/pairs.parquet` | `scene_metrics.py` |

## Figures

The plotting scripts are not part of this repository. Every figure is drawn from these files only:

| Paper | Reads |
|---|---|
| Figure 1 | `cases.json` (case 3: encounter 2026-07-23#288, run 2, step 4090), `configs/method.json` |
| Figures 2-6, 10 | nothing (schematic drawings) |
| Figure 7 | `figdata.json` (collect, analysis, density) and a coast line (Natural Earth 1:10m land) |
| Figure 8 | `cases.json` |
| Figure 9 | `figdata.json` (analysis, components), `ablation.json` |
| Figure 11 | `figdata.json` (analysis, tables: table H) |
| Figure 12 | (a) D by encounter type: `tables.json` -> reach; (b) recovery table B: `figdata.json` (tables) |
| Figure 13 | `cases.json`, `configs/method.json` |
| Figure 14 | `cases.json` |
| Figures 15-17 | `compare.json`, `scene_metrics/summary.json`, `scene_metrics/replay_A_closest.json`, `scene_metrics/pairs_eq18.json` |
| Figure 18 | `ablation.json` |
| New figures: moment of acting, distance reached, safety against effort | `new_figures.json` (acting, distance, effort) |
| Appendix, Cases 01-06 | `showcase/package/data/<case>/` (step cases: encounters 2026-09-16#257, 2026-08-29#252, 2026-09-01#406, 2026-08-03#53, 2026-08-25#354, 2026-09-20#152) |

`figdata.json` is written by `tern figures --only data` from `collect.json`, `analysis.json`, `tables.json`, `components.json`,
`density.parquet` and `turns.parquet`.

## Tables

Tables 5, 6, 7, 9, 15, 16 and 18 hold definitions and settings (`configs/`). The numbers of the other tables are in the files
named above: Table 1 (`response_constants.json`, `onset_simulation.json`, `noise_check_all.json`), Table 2 (`merge_sensitivity.json`),
Table 3 (`analysis.json` -> roles), Table 4 (`tables.json` -> reach), Table 8 (`validate.json`), Tables 10 and 11 (`compare.json`,
`crew_ck.json`, `scene_metrics/summary.json`), Tables 12 and 14 (`role_outcomes.json`), Table 13 (`ablation.json`), Table 17
(`<run>_dec30/dec30_compare.md`), Table 19 (`hbpvo_curve.json`).
