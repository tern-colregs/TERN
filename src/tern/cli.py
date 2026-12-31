"""
TERN command line.

    tern data          AIS record of the study: download, cleaning, encounter episodes, command changes
    tern process       encounters of the study, every encounter on the action plane, checks on the crews' behaviour
    tern fit           the tables of TERN (and the network of the learned variant)
    tern evaluate      TERN, its variants and the other methods on the validation days (replay and closed loop), whole-scene measures
    tern experiments   ablations and the checks of the paper (robustness, closer looks)
    tern figures       what the figures of the paper and its appendix cases are drawn from
    tern all           all of the above in this order
    tern sensitivity   after 'tern all': tuning of the published planners, one setting changed at a time, one safety distance for all
                       planners. Takes many hours; each part can be run alone (--only)
    tern status        what a run holds so far

Options
    --run NAME       sub-folder of results/ (default 'default'); the paper uses 'default'
    --workers N      processes for the steps that go day by day (default: configs/run.json)
    --only STEP ...  only these steps (a step name, or stage:step where two stages share a name; 'tern status' lists them)
    --force          make again what exists
    --repair         make again only the runs that do not belong to the present test set
    --verbose        every log line on the screen

A step whose results exist is skipped. Once a step has run, the later steps that read its results run too.
"""
import argparse
import importlib
import os
import sys
import time

# command -> stages, in order. A stage is a module with STEPS = [(name, function(workers), [output files], what it does)].
STAGES = {"data": "tern.data.run", "collect": "tern.stages.collect", "process": "tern.stages.process",
          "analyze": "tern.stages.analyze", "fit": "tern.stages.fit", "validate": "tern.stages.validate",
          "compare": "tern.stages.compare", "scene": "tern.stages.scene", "ablation": "tern.stages.ablation", "checks": "tern.experiments", "further": "tern.sensitivity",
          "figures": "tern.figures"}
COMMANDS = {"data": ["data"], "process": ["collect", "process", "analyze"], "fit": ["fit"],
            "evaluate": ["validate", "compare", "scene"], "experiments": ["ablation", "checks"], "figures": ["figures"], "sensitivity": ["further"]}
ORDER = ["data", "process", "fit", "evaluate", "experiments", "figures"]      # tern all
NEEDS = {"ablation": ("collect", "process", "analyze", "fit", "validate")}       # stages a stage reads from (default: all before it)


def _module(stage):
    return importlib.import_module(STAGES[stage])


def _only_for(stage, steps, only):
    """The names of --only that belong to this stage ('step' or 'stage:step')."""
    names = [s[0] for s in steps]
    return [x.split(":", 1)[-1] for x in only if (":" in x and x.split(":", 1)[0] == stage and x.split(":", 1)[1] in names)
            or (":" not in x and x in names)]


def status(config):
    print(f"run '{config.RUN}'   {config.OUT}")
    for cmd in COMMANDS:
        for stage in COMMANDS[cmd]:
            for step, _, outputs, what in _module(stage).STEPS:
                if not outputs:
                    print(f"   {cmd:<11} {stage:<9} {step:<10} -    {what}")
                    continue
                have = [f for f in outputs if (config.OUT / f).exists()]
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(max((config.OUT / f).stat().st_mtime for f in have))) if have else ""
                mark = "done" if len(have) == len(outputs) else "-   "
                print(f"   {cmd:<11} {stage:<9} {step:<10} {mark} {when}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(prog="tern", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=list(COMMANDS) + ["all", "status"])
    ap.add_argument("--run", default="default", help="name of the run = sub-folder of the results folder (default: default)")
    ap.add_argument("--workers", type=int, help="processes for the steps that go day by day (default: configs/run.json)")
    ap.add_argument("--only", nargs="+", default=[], metavar="STEP", help="names of the steps to run (step or stage:step)")
    ap.add_argument("--force", action="store_true", help="make again what exists")
    ap.add_argument("--repair", action="store_true", help="make again the runs that do not belong to the present test set, and only those")
    ap.add_argument("--verbose", action="store_true", help="print every log line on the screen")
    o = ap.parse_args(argv)
    os.environ["TERN_RUN"] = o.run                          # read by tern.config, also in the worker processes
    if o.verbose:
        os.environ["TERN_VERBOSE"] = "1"
    from tern import config, util
    if o.command == "status":
        return status(config)
    stages = [s for c in (ORDER if o.command == "all" else [o.command]) for s in COMMANDS[c]]
    only = [x for part in o.only for x in part.split(",") if x]          # 'a,b' and 'a b' both work
    known = {x for s in stages for x in [st[0] for st in _module(s).STEPS] + [f"{s}:{st[0]}" for st in _module(s).STEPS]}
    if set(only) - known:
        ap.error(f"unknown step {sorted(set(only) - known)}; steps: {' '.join(sorted(x for x in known if ':' not in x))}")
    config.OUT.mkdir(parents=True, exist_ok=True)
    util.start_run(o.command, argv)
    try:
        for stage in stages:
            mod = _module(stage)
            mine = _only_for(stage, mod.STEPS, only)
            if only and not mine:
                continue
            util.run_steps(stage, mod.STEPS, o.workers or config.WORKERS, mine, o.force, getattr(mod, "STALE", None),
                           NEEDS.get(stage, getattr(mod, "NEEDS", None)), o.repair)
    except SystemExit as e:                                  # a message for the user (wrong step name, no data folder)
        util.log.info(f"STOPPED  {e}")
        util.end_run(error=str(e))
        raise SystemExit(1)
    except Exception:                                        # anything else: the traceback goes to the log
        util.end_run(error=util.failure())
        raise SystemExit(1)
    util.end_run()


if __name__ == "__main__":
    main()
