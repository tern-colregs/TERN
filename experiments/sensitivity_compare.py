"""The tables of the additional tests (sensitivity.py calls this script):

    python experiments/sensitivity_compare.py --tests gain010 delay60

For every test and method: the value of each measure, and its difference to the same method in the base run with a 95 % interval. Means over
the encounters (first over the runs of an encounter); the days are drawn again with replacement (2000 draws, seed 0, the same for both
runs), as in the step scene of 'tern evaluate'. The test 'random' has other encounters than the base run, 'extend60' longer runs: 'random' has no
difference, and the difference of 'extend60' holds what happens after the window of the base run. A method that the base run does not hold has none either.
Writes results/<run>/sensitivity.md and .csv.
"""
import argparse

import numpy as np
import pandas as pd

from _common import OUT, RESULTS, RUN
from sensitivity import TESTS

COLS = [("contact", "hulls overlap (%)", 100, 2), ("below_0.1", "< 0.1 (%)", 100, 2), ("below_0.2", "< 0.2 (%)", 100, 2), ("below_0.3", "< 0.3 (%)", 100, 2),
        ("commands_per_ship", "commands per ship", 1, 3), ("avoid_per_ship", "avoidance commands per ship", 1, 3), ("returned_share", "returned (%)", 100, 2),
        ("repeat_share", "left again (%)", 100, 2), ("off_end_share", "off the plan at the end (%)", 100, 2), ("progress_ratio", "progress (%)", 100, 2),
        ("cross_track_nm", "offset (n mile)", 1, 3)]
SETS = [("closed", "Closed loop", lambda R: R["mode"] == "closed"), ("replay_A", "Replay, group A", lambda R: (R["mode"] == "replay") & (R["group"] == "A")),
        ("replay", "Replay, all encounters", lambda R: R["mode"] == "replay")]


def load(folder):
    R = pd.read_parquet(folder / "scene_metrics" / "runs.parquet")
    return R[R["error"].fillna("") == ""]


def means(R, mask, who, k):
    if k not in R:
        return pd.Series(dtype=float)
    return R[mask & (R["who"] == who)].groupby(["date", "enc"])[k].mean().dropna()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--tests", nargs="+", required=True)
    a.add_argument("--boot", type=int, default=2000)
    o = a.parse_args()
    B = load(OUT)

    def boot(s, days):
        n = len(days)
        W = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=o.boot)]).astype(float)
        d = np.array([days.index(x) for x in s.index.get_level_values(0)])
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ np.bincount(d, s.to_numpy(float), n)) / (W @ np.bincount(d, minlength=n).astype(float))

    L, rows = ["# Additional tests", "", f"Base run {RUN}. In brackets: difference to the same method in the base run and its 95 % interval ({o.boot} draws of the days)."], []
    for t in o.tests:
        R = load(RESULTS / f"{RUN}_{t}")
        L += ["", f"## {t}", "", TESTS[t]["what"]]
        for key, title, pick in SETS:
            mR, mB = pick(R), pick(B)
            if not mR.any():
                continue
            days = sorted(R.loc[mR, "date"].unique())
            who = [m for m in ("crew", "keep", *TESTS[t]["methods"]) if (R.loc[mR, "who"] == m).any()]
            L += ["", f"### {title}", "", "| method | encounters | " + " | ".join(c[1] for c in COLS) + " |", "|---" * (len(COLS) + 2) + "|"]
            for m in who:
                cells, n = [], 0
                for k, label, f, nd in COLS:
                    x, y = means(R, mR, m, k), means(B, mB & B["draw"].isin(R.loc[R["who"] == m, "draw"].unique()), m, k)      # the same draws on both sides
                    if not len(x):
                        cells.append("-")
                        continue
                    n, v = max(n, len(x)), boot(x, days)
                    row, cell = dict(test=t, setting=key, method=m, measure=k, n=len(x), value=f * v[0]), f"{f * v[0]:.{nd}f}"
                    if len(y) == len(x) and set(y.index) == set(x.index):
                        d = f * (v - boot(y, days))
                        lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                        row.update(diff=d[0], lo=lo, hi=hi)
                        cell += f" ({d[0]:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}])"
                    rows.append(row)
                    cells.append(cell)
                L.append(f"| {m} | {n} | " + " | ".join(cells) + " |")
    (OUT / "sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv", index=False)
    print("\n".join(L))
    print(f"\nwritten: {OUT / 'sensitivity.md'}")


if __name__ == "__main__":
    main()
