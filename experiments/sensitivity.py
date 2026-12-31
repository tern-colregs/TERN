"""How much the results depend on single settings: each test is a run of its own beside the finished run.

    python experiments/sensitivity.py --list                      what there is (nothing is run)
    python experiments/sensitivity.py --only gain010 delay60      these tests
    tern sensitivity --only tests                                 all of them, one after the other
    python experiments/sensitivity.py --compare                   only the tables, from the runs that exist

The run of the command (TERN_RUN, default 'default') is the base run and is only read. Test <x> is written to results/<run>_<x>/. The
settings of a test are given to the commands in TERN_SET (tern/config.py); configs/ is not changed. Seeds are those of the base run, and
so are the encounters, except for the tests 'random' (other encounters) and 'extend60' (longer runs). The range at which overtaking
starts has a script of its own: overtaking_range.py. A test that is complete is skipped (--redo makes it again; the earlier folder is
put aside, nothing is deleted). Tables: results/<run>/sensitivity.md and .csv (sensitivity_compare.py).
"""
import argparse
import subprocess
import sys
from pathlib import Path

from _common import RESULTS, RUN, WORKERS
from _runs import DRAWS, base_ready, complete, environment, play

HERE = Path(__file__).resolve().parent
PLANNERS = ["kvo", "zvo", "ism", "hbpvo", "sbmpc"]
fixed = lambda nm: {"baselines": {**{m: {"d_safe": {"mode": "fixed", "nm": nm}} for m in ("kvo", "hbpvo", "sbmpc")}, "ism": {"r_fixed_nm": nm}}}      # zvo works out its own region
plant = lambda **k: {"method": {"plant": k}}

# refit: the tables of the agent are counted again (process: turns; fit); curve: the response curve of HB-PVO is fitted again
TESTS = {
    "gain010": dict(set={"method": {"gain_min_nm": 0.1}}, refit=True, methods=["agent"], what="an avoidance turn must raise the DCPA by more than 0.10 n mile (base: 0.02)"),
    "band025": dict(set={"method": {"band_nm": 0.25}}, refit=True, methods=["agent"], what="edge of the conflict band at 0.25 n mile (base: 0.30); test set unchanged"),
    "band040": dict(set={"method": {"band_nm": 0.4}}, refit=True, methods=["agent"], what="edge of the conflict band at 0.40 n mile; test set unchanged"),
    "shrink25": dict(set={"method": {"shrink": 25}}, refit=True, methods=["agent"], what="smoothing of the tables with 25 steps (base: 50)"),
    "shrink100": dict(set={"method": {"shrink": 100}}, refit=True, methods=["agent"], what="smoothing of the tables with 100 steps"),
    "curve": dict(set={}, methods=["agent", "h_x05", "h_x2", "h_x4", "act_now", "guard01", "guard03"], what="safety against effort: table H times 0.5, 2, 4; emergency check at 0.1 and 0.3 n mile (base: 0.2)"),
    "extend60": dict(set={"method": {"extend_min": 60}}, methods=["agent", "return_now", "back_passed"], what="every run 60 min longer, so that the ships can come back to the plan"),
    "delay60": dict(set=plant(delay_s=60), methods=["agent", "net", "kvo", "sbmpc"], what="orders take effect after 60 s; every method expects 30 s"),
    "slow": dict(set=plant(lag=1.5, rate=0.5), methods=["agent", "net", "kvo", "sbmpc"], what="time constants x 1.5, largest rate of turn x 0.5"),
    "fast": dict(set=plant(lag=0.5, rate=1.5), methods=["agent", "net", "kvo", "sbmpc"], what="time constants x 0.5, largest rate of turn x 1.5"),
    "current": dict(set=plant(current_ms=0.6, current_deg=0), methods=["agent", "net", "kvo", "sbmpc"], what="a current of 0.6 m/s to the north that no method knows of"),
    "random": dict(set={"method": {"test_set": {"kind": "random"}}}, methods=["agent", "net", *PLANNERS], what="500 encounters drawn whatever the crew did (left out: command changed before the start)"),
    "fixed030": dict(set=fixed(0.3), curve=True, methods=PLANNERS, what="planners with a safety distance of 0.30 n mile, the edge of the band (base: 0.52, the pooled distance D of the agent); zvo works out its own region"),
}

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--only", nargs="*", default=[], choices=list(TESTS), metavar="TEST")
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--draws", type=int, default=DRAWS, help="runs per encounter; the table compares them with the same draws of the base run")
    for o in ("--list", "--compare", "--redo"):
        a.add_argument(o, action="store_true")
    o = a.parse_args()
    if o.list:
        for k, t in TESTS.items():
            print(f"{k:<10} {t['what']}\n{'':<10}    methods: {' '.join(t['methods'])}" + ("; tables counted again" if t.get("refit") else ""))
        return
    base_ready()
    names = o.only or list(TESTS)
    for k in [] if o.compare else names:
        t, run = TESTS[k], f"{RUN}_{k}"
        if complete(run, t["set"], t["methods"]) and not o.redo:
            print(f"{run}: complete, skipped")
            continue
        print(f"{run}: {t['what']}")
        play(run, t["set"], t["methods"], o.workers, t.get("refit", False), t.get("curve", False), o.draws)
    have = [k for k in names if complete(f"{RUN}_{k}", TESTS[k]["set"], TESTS[k]["methods"])]
    if not have:
        return print("no test is complete yet: no table")
    cmd = [sys.executable, HERE / "sensitivity_compare.py", "--tests", *have]
    sys.exit(subprocess.run([str(c) for c in cmd], env=environment(TERN_RUN=RUN)).returncode)


if __name__ == "__main__":
    main()
