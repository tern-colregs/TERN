# TERN

Code of the paper

> Zhichen Lu, Matthew Stephenson, Thomas Chaffre, Benoit Clement, Adriana Tapus.
> *TERN: Learning Human Interaction Behaviour for Rule-Governed Social Navigation at Sea*.
> The International Journal of Robotics Research, 2026.

Interactive demo: https://tern-colregs.github.io/

TERN learns from AIS records how mariners act in encounters (when they act, how far they open, when they return) and
reproduces it as a white-box policy on the action plane. This repository holds everything behind the results of the paper:
the extraction of the encounters from the raw AIS archive of the Danish Maritime Authority, the processing of the crews'
manoeuvres, the fitting of TERN and of its learned (network) variant, the comparison with five published planners, the
ablations and checks, and the data the figures are drawn from.

## Install

Python 3.10 or later.

```
git clone https://github.com/tern-colregs/TERN.git
cd TERN
pip install -e .
```

This installs the command `tern` and its libraries (numpy, scipy, pandas, pyarrow, scikit-learn, pyproj, torch (CPU is
enough), pillow). `pip install -e ".[test]"` adds pytest.

## Reproduce the paper

```
tern all --workers 16
```

runs everything in order. The same, part by part:

| Command | What it does | Main results (in `results/default/`) |
|---|---|---|
| `tern data` | downloads the DMA AIS archive of the 392 days of the study, cleans and resamples the tracks, finds the encounter episodes and the crews' command changes | `data/days/<date>/` (see `data/README.md`) |
| `tern process` | selects the encounters (cargo ships and tankers of 100 m or more, no pilot transfers), puts every encounter on the action plane, runs the checks on the crews' behaviour (Section 4) | `collect.json`, `analysis.json`, `steps.parquet`, ... |
| `tern fit` | the tables H, D and B of TERN and the network of the learned variant, from the fitting days (to 22 July 2026) | `tables.json`, `models.pkl` |
| `tern evaluate` | TERN, its variants and the other methods (COLREGs-VO, SB-MPC, VO primitives, ISM, HB-PVO, keep the plan) on the 70 held-out days, in replay and in closed loop; whole-scene measures | `compare.json`, `validate.json`, `scene_metrics/summary.json` |
| `tern experiments` | the ablations and the checks of the paper (one script each in `experiments/`), including the two sensitivity runs `default_causal` and `default_dec30` | `ablation.json`, `crew_ck.json`, `role_outcomes.json`, ... |
| `tern figures` | what the figures are drawn from: dataset counts, tables, traffic density; the six scenes of the appendix replayed in full | `figdata.json`, `showcase/package/data/` |
| `tern sensitivity` | not part of `tern all`: the settings of the published planners chosen on fitting days, one setting of the study changed at a time, the range of an overtaking relation, all planners at one safety distance (see below) | `tuning.md`, `sensitivity.md`, `overtaking_sensitivity.md`, `common_distance.md`, `new_figures.json` |
| `tern status` | what the run holds so far | |

Options of every command:

```
--run NAME         sub-folder of results/ (default: default)
--workers N        processes for the steps that go day by day (default: configs/run.json)
--only STEP ...    only these steps ('tern status' lists them; stage:step where two stages share a name)
--force            make again what exists
--verbose          every log line on the screen
```

A step whose results exist is skipped, so a run that stopped goes on where it stopped; once a step has run, the later steps
that read its results run again. Every command keeps a record (log, settings, versions) in `results/<run>/logs/`.

The download reads one archive of several hundred MB per day and deletes it after reading (`keep_raw` in `configs/data.json`).
The whole run takes many hours on a desktop; most of it goes to `tern evaluate` and `tern experiments`.

### Sensitivity to single settings

```
tern sensitivity --workers 16                                  everything, after 'tern all'
python experiments/sensitivity.py --list                       the tests, one line each
python experiments/sensitivity.py --only gain010 delay60       some of them
```

`tern sensitivity` takes about as long as `tern process` to `tern experiments` together. It only reads the finished run; every test is a run of its own
beside it (`results/default_<test>/`, two draws per encounter), and a test that is complete is skipped when the command is started again.

| Step | What it does |
|---|---|
| `tune` | 12 settings of each published planner on 200 encounters of the fitting days, one rule of choice for all of them |
| `tests` | smallest opening of a turn, edge of the conflict band, smoothing of the tables, table H scaled, emergency check at 0.1 and 0.3 n mile, longer runs, errors of the ship model (delay, slower and faster response, current), encounters drawn at random, planners at 0.30 n mile |
| `overtaking` | an overtaking relation that starts at 2 or 4 n mile in place of 3 |
| `common` | TERN and the planners at 0.52 and at 0.30 n mile, with their likeness to the crews; TERN with the emergency check at 0.3 n mile |
| `new_figures` | data of three figures: moment of acting, distance reached, safety against effort |

In the main run every planner that reads a safety distance has 0.52 n mile, the median distance the crews' turns open to
(`configs/baselines.json`); VO primitives works out its own region.

The results are the same in every run, down to the last digit, with one condition: the weights of the network depend on the number of
threads PyTorch uses (the number of workers, at most 8). The paper was made with 8 or more workers.

`docs/provenance.md` says, for every figure, table and number of the paper, which step makes it and in which file it is.
The plotting scripts of the figures are not part of this repository; every number they show is in those files.

## Settings

Everything that can be changed is in `configs/`; every value has a description under the same key with a leading underscore.

| File | Holds |
|---|---|
| `configs/data.json` | days, study area, cleaning, encounter screening, reconstruction of the commands |
| `configs/method.json` | the method: own ships studied, scene, ship response, band and levels, the versions of TERN |
| `configs/baselines.json` | the published planners |
| `configs/run.json` | data and results folders, last fitting day, processes, draws per encounter |

Some checks are made with environment variables, which `tern experiments` and `tern sensitivity` set themselves: `TERN_SET` (values
that replace those of `configs/` for one command, as JSON), `TERN_OBS=causal` (the
other ships' velocity from their past positions only, Section 6.4.4) and `TERN_DEC_S=30` (the published planners decide every
30 s, Table 17).

## Layout

```
configs/                 settings
src/tern/
  data/                  AIS download (download.py), cleaning (clean.py), encounter episodes (encounters.py),
                         ship sizes (ships.py), command changes (changes.py, command_plane.py), the stage (run.py)
  core/                  ship response (dynamics.py), COLREGs roles (colregs.py), tracks (tracks.py), action plane (plane.py)
  agent.py               TERN: tables, policy, decision loop, replay
  network.py             the learned variant
  closed_loop.py         multi-ship closed loop
  baselines/             published planners (published.py) and how they are run (runner.py)
  metrics.py             comparison of methods (paired day bootstrap)
  scene_metrics.py       whole-scene measures
  scenes.py              replay of single scenes with full records (appendix cases)
  stages/                the stages: collect, process, analyze, fit, validate, compare, scene, ablation, cases
  experiments.py, sensitivity.py, figures.py, cli.py, config.py, util.py
experiments/             one script per check of the paper
data/                    the data (made by 'tern data'; not in the repository)
results/                 the results (not in the repository)
docs/                    provenance of every result; formats of the data
tests/                   tests (pytest)
```

## Data

The AIS records are those of the Danish Maritime Authority (http://aisdata.ais.dk), downloaded by `tern data`. They are not
redistributed here; see the terms of use of the Danish Maritime Authority.

## Citation

If you use this code, please cite the paper above (`CITATION.cff` holds the reference; GitHub shows it under "Cite this
repository").

## Licence

MIT, see `LICENSE`.
