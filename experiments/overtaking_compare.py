"""The table of the overtaking sensitivity: TERN with several start (and end) ranges of an overtaking relation, side by side.
Called by overtaking_range.py, which makes the runs:

    python experiments/overtaking_compare.py --runs default:3:1 default_ot2:2:1 default_ot4:4:1

Per run: the value of every measure and its difference to the base run with a 95 % interval. Whole-scene measures: means over the
encounters (first over the runs of an encounter), the days drawn again with replacement (2000 draws, seed 0, the same for every run),
as in the step scene of 'tern evaluate'. Commands that satisfy the directional condition: validate.json, with its own interval.
Writes results/<run>/overtaking_sensitivity.md and .csv.
"""
import argparse
import json

import numpy as np
import pandas as pd

from _common import OUT, RESULTS, RUN

ROWS = [("closed", "below_0.2", "Closed loop: encounters with a passage below 0.2 n mile (%)", 100, 2),
        ("closed", "below_0.3", "Closed loop: encounters with a passage below 0.3 n mile (%)", 100, 2),
        ("closed", "commands_per_ship", "Closed loop: command changes per ship", 1, 3),
        ("closed", "avoid_per_ship", "Closed loop: avoidance commands per ship", 1, 3),
        ("closed", "repeat_share", "Closed loop: ships that leave the plan again after a return (%)", 100, 2),
        ("closed", "progress_ratio", "Closed loop: progress (%)", 100, 2),
        ("closed", "cross_track_nm", "Closed loop: cross-track offset (n mile)", 1, 3),
        ("replay_A", "below_0.2", "Replay, group A: passages below 0.2 n mile (%)", 100, 2),
        ("replay_A", "below_0.3", "Replay, group A: passages below 0.3 n mile (%)", 100, 2),
        ("replay", "commands_per_ship", "Replay: command changes of the own ship", 1, 3)]
TYPES = ("HEADON", "CROSS_GIVEWAY", "CROSS_STANDON", "OVERTAKING", "OVERTAKEN")


def sets(R):
    return dict(replay=R["mode"] == "replay", replay_A=(R["mode"] == "replay") & (R["group"] == "A"), closed=R["mode"] == "closed")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--runs", nargs="+", required=True, help="run:start:end")
    a.add_argument("--boot", type=int, default=2000)
    o = a.parse_args()
    runs = [(r, float(s), float(e)) for r, s, e in (x.rsplit(":", 2) for x in o.runs)]
    end0 = next(e for r, _, e in runs if r == RUN)
    runs.sort(key=lambda x: (x[2] != end0, x[2], x[1]))      # the starts first (the base run among them), then the other ends
    R = {}
    for r, _, _ in runs:
        q = pd.read_parquet(RESULTS / r / "scene_metrics" / "runs.parquet")
        R[r] = q[(q["who"] == "agent") & (q["error"].fillna("") == "")]
    days = sorted(R[RUN]["date"].unique())
    n = len(days)
    W = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=o.boot)]).astype(float)
    pos = {d: i for i, d in enumerate(days)}

    def boot(s):
        d = np.array([pos[x] for x in s.index.get_level_values(0)])
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ np.bincount(d, s.to_numpy(float), n)) / (W @ np.bincount(d, minlength=n).astype(float))

    rows = []
    for g, k, label, f, nd in ROWS:
        base = R[RUN][sets(R[RUN])[g]].groupby(["date", "enc"])[k].mean().dropna()
        for r, s, e in runs:
            x = R[r][sets(R[r])[g]].groupby(["date", "enc"])[k].mean().dropna()
            if set(x.index) != set(base.index):
                raise SystemExit(f"{r}: its encounters ({g}, {k}: {len(x)}) are not those of {RUN} ({len(base)})")
            b, d = boot(x), boot(x) - boot(base)
            rows.append(dict(run=r, start_nm=s, end_nm=e, measure=label, digits=nd, n=len(x), value=f * b[0], diff=f * d[0],
                             lo=f * np.nanpercentile(d[1:], 2.5), hi=f * np.nanpercentile(d[1:], 97.5)))
    V = {r: json.loads((RESULTS / r / "validate.json").read_text(encoding="utf-8"))["rows"]["agent"] for r, _, _ in runs}
    P = {r: pd.read_parquet(RESULTS / r / "replay.parquet", columns=["date", "enc", "who", "draw", "evs"]).query("who == 'agent'").set_index(["date", "enc", "draw"])["evs"] for r, _, _ in runs}
    M = {r: json.loads((RESULTS / r / "tables.json").read_text(encoding="utf-8")) for r, _, _ in runs}

    head = [f"start {s:g}, end {e:g}" + (" (base)" if r == RUN else "") for r, s, e in runs]
    line = lambda c: "| " + " | ".join(c) + " |"
    L = ["# Sensitivity to the range at which an overtaking relation starts and ends (n mile)", "",
         f"TERN; base run {RUN}. Brackets: difference to the base run with its 95 % interval (days drawn again, {o.boot} draws).", "",
         line(["Measure"] + head), line(["---"] * (len(runs) + 1))]
    T = pd.DataFrame(rows)
    for _, _, label, _, _ in ROWS:
        c = []
        for r, _, _ in runs:
            x = T[(T["run"] == r) & (T["measure"] == label)].iloc[0]
            v = f"{x['value']:.{x['digits']}f}"
            c.append(v if r == RUN else v + f" ({x['diff']:+.{x['digits']}f} [{x['lo']:+.{x['digits']}f}, {x['hi']:+.{x['digits']}f}])")
        L.append(line([label] + c))
    ok = []
    for r, s, e in runs:
        v, ci = V[r].get("cmd_ok"), V[r].get("ci", {}).get("cmd_ok")
        ok.append("-" if v is None else f"{100 * v:.2f}" + (f" [{100 * ci[0]:.2f}, {100 * ci[1]:.2f}]" if ci else "") + f", n {V[r].get('cmd_ok_n')}")
        T.loc[len(T)] = dict(run=r, start_nm=s, end_nm=e, measure="Replay: commands that satisfy the directional condition (%)", digits=2, n=V[r].get("cmd_ok_n"), value=None if v is None else 100 * v)
    L.append(line(["Replay: commands that satisfy the directional condition (%), its own interval, number of commands"] + ok))
    diff = {r: int((P[r].reindex(P[RUN].index) != P[RUN]).sum()) for r, _, _ in runs}
    L.append(line([f"Replay: runs with other commands than the base run, of {len(P[RUN])}"] + ["-" if r == RUN else str(diff[r]) for r, _, _ in runs]))
    L += ["", "Desired passing distance D by type of encounter (n mile; number of turns)", "", line(["Type"] + head), line(["---"] * (len(runs) + 1))]
    for q in TYPES:
        L.append(line([q] + [f"{M[r]['reach']['med'].get(q, float('nan')):.4f} ({M[r]['reach']['n'].get(q, 0)})" for r, _, _ in runs]))
    (OUT / "overtaking_sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    T.drop(columns="digits").to_csv(OUT / "overtaking_sensitivity.csv", index=False)
    print("\n".join(L))
    print(f"\nwritten: {OUT / 'overtaking_sensitivity.md'}")


if __name__ == "__main__":
    main()
