"""The settings of the five published planners, chosen the same way for all of them, on days the tests never use.

    python experiments/tune_planners.py --list          the settings that are tried (nothing is run)
    tern sensitivity --only tune                        all of it   (python experiments/tune_planners.py [--n 200] [--workers N])
    python experiments/tune_planners.py --compare       only the table, from the runs that exist

Same conditions for every planner: the same --n encounters of the FIT days (groups A and Nin, configs/method.json test_set.kind 'tune'), the
same ship response, the same number of settings (12) and the same rule of choice. The 12 settings are 4 values of the one setting that decides
how early the planner reacts, times 3 safety distances: the length rule (d_safe of configs/baselines.json, ism: r_factor), 0.30 n mile (the edge of the band) and
0.52 n mile (the pooled distance D of the agent).
Rule of choice: in the closed loop, the smallest share of encounters with a passage below 0.3 n mile; among the settings within --margin
percentage points of it, the one with the fewest command changes per ship. The whole table is written too: the choice can be checked, and
the trade between safety and effort can be shown. The agent is played on the same encounters for reference; its tables were counted on the
fit days, so its numbers here are not a test.

Writes results/<run>/tuning.md, tuning.csv and tuning_choice.json. configs/ is not changed: it holds the chosen values of the setting that
decides how early a planner reacts already. The main table of the paper compares all planners at one safety distance, 0.52 n mile (configs/
baselines.json); the results at 0.30 n mile are made by common_distance.py.
"""
import argparse
import json
import sys

import pandas as pd

from _common import OUT, RESULTS, RUN, WORKERS
from _runs import complete, play

EARLY = {"kvo": [{"kvo": {"t_max_min": v}} for v in (12, 18, 24, 30)],                        # time within which a rule applies; horizon of the velocity obstacle
         "zvo": [{"zvo": {"sigma_delta": v}} for v in (1.0, 1.5, 2.0, 3.0)],                  # time of the rule action / time of the emergency action
         "ism": [{"ism": {"t_horizon_s": v}} for v in (420, 720, 1080, 1440)],                # horizon of 'collision possible'
         "hbpvo": [{"hbpvo": {"t_horizon_min": v}} for v in (None, 12, 18, 24)],              # closest approaches later than this do not count
         "sbmpc": [{"sbmpc": {"t_horizon_min": v}} for v in (10, 15, 20, 30)]}                # prediction horizon
DISTANCE = [("length", None), ("0.30", 0.30), ("0.52", 0.52)]


def grid():
    """[(planner, number, name of the setting, settings of configs/baselines.json, is the response curve to be fitted again)]"""
    out = []
    for m, values in EARLY.items():
        for i, v in enumerate(values):
            for j, (name, nm) in enumerate(DISTANCE):
                s = {m: dict(v[m])}                          # everything is in the block of the planner: the choice can be copied there
                s[m].update({"r_fixed_nm": nm} if m == "ism" else {"d_safe": {"mode": "fixed", "nm": nm} if nm else None})      # None: the length rule
                (key, val), = v[m].items()
                out.append((m, len(DISTANCE) * i + j, f"{key} {'none' if val is None else val}, distance {name}", s, m == "hbpvo"))
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--margin", type=float, default=1.0)
    a.add_argument("--methods", nargs="*", default=list(EARLY), choices=list(EARLY))
    a.add_argument("--workers", type=int, default=WORKERS)
    for o in ("--list", "--compare", "--redo"):
        a.add_argument(o, action="store_true")
    o = a.parse_args()
    G = [g for g in grid() if g[0] in o.methods]
    if o.list:
        return print("\n".join(f"{m:<6} {i:>2}  {name}" for m, i, name, _, _ in G))
    folder = lambda m, i: f"{RUN}_tune_{m}{i:02d}"
    test = {"method": {"test_set": {"kind": "tune", "n": o.n}}}
    jobs = [("agent", 0, "for reference (its tables were counted on these days)", {}, False)] + G
    for m, i, name, s, curve in [] if o.compare else jobs:
        run, change = folder(m, i), {**test, **({"baselines": s} if s else {})}
        if complete(run, change, [m]) and not o.redo:
            print(f"{run}: complete, skipped")
            continue
        print(f"{run}: {m}, {name}")
        play(run, change, [m], o.workers, curve=curve)
    rows = []
    for m, i, name, s, _ in jobs:
        f = RESULTS / folder(m, i) / "scene_metrics" / "runs.parquet"
        if not f.exists():
            print(f"{folder(m, i)}: not there, left out of the table")
            continue
        R = pd.read_parquet(f)
        R = R[(R["who"] == m) & (R["mode"] == "closed") & (R["error"].fillna("") == "")]
        E = R.groupby(["date", "enc"])[["contact", "below_0.1", "below_0.2", "below_0.3", "commands_per_ship", "progress_ratio", "cross_track_nm"]].mean()
        v = E.mean()
        rows.append(dict(method=m, number=i, setting=name, encounters=len(E), settings=json.dumps(s), **{k: 100 * v[k] for k in ("contact", "below_0.1", "below_0.2", "below_0.3", "progress_ratio")},
                         commands_per_ship=v["commands_per_ship"], cross_track_nm=v["cross_track_nm"]))
    if not rows:
        sys.exit("no run is complete: no table")
    T = pd.DataFrame(rows)
    if T["encounters"].nunique() > 1:
        print("WARNING  the runs do not have the same number of encounters: runs made with another --n are among them (--redo)")
    choice = {}
    for m, g in T[T["method"] != "agent"].groupby("method", sort=False):
        near = g[g["below_0.3"] <= g["below_0.3"].min() + o.margin]
        best = near.sort_values(["commands_per_ship", "below_0.3"]).iloc[0]
        choice[m] = dict(number=int(best["number"]), setting=best["setting"], settings=json.loads(best["settings"]), tried=int(len(g)))
    T["chosen"] = [m in choice and choice[m]["number"] == i for m, i in zip(T["method"], T["number"])]
    L = ["# Settings of the planners, chosen on the fit days", "", f"{o.n} encounters asked for; closed loop; rule: fewest command changes among the settings within {o.margin:g} points of the smallest share below 0.3 n mile.", "",
         "| method | setting | hulls overlap (%) | < 0.1 (%) | < 0.2 (%) | < 0.3 (%) | commands per ship | progress (%) | offset (n mile) | chosen |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.to_dict("records"):
        L.append(f"| {r['method']} | {r['setting']} | {r['contact']:.2f} | {r['below_0.1']:.2f} | {r['below_0.2']:.2f} | {r['below_0.3']:.2f} | {r['commands_per_ship']:.3f} | "
                 f"{r['progress_ratio']:.2f} | {r['cross_track_nm']:.3f} | {'yes' if r['chosen'] else ''} |")
    (OUT / "tuning.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    T.to_csv(OUT / "tuning.csv", index=False)
    (OUT / "tuning_choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print("\n".join(L))
    print(f"\nwritten: {OUT / 'tuning.md'}")


if __name__ == "__main__":
    main()
