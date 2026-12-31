"""TERN and the planners at one safety distance: 0.52 n mile (the main table) and 0.30 n mile (the edge of the band); and TERN with the
emergency check at 0.3 n mile.

    tern sensitivity --only common            needs the tests fixed030 and curve of sensitivity.py
    python experiments/common_distance.py --compare       only the tables, from the runs that exist

    1  replays of the planners at 0.30 n mile -> results/<run>_fixed030_replay/: their difference from the crews' behaviour (energy
       distance, as in stage compare) and the share of stand-on and overtaken ships that keep course and speed (outcomes_by_role.py).
       Only the methods whose settings differ from those of the run are played. Checks: TERN has the values of the run; every planner
       gives as many avoidance commands in every encounter as in the test fixed030.
    2  the same two measures of TERN with the emergency check at 0.3 n mile (version guard03) -> results/<run>_guard03/. The main method
       keeps its 0.2 n mile. Check: TERN itself has the values of the run.
    3  the tables of the closed loop and of the replay (group A): each method, and the difference TERN minus the method with its 95 %
       interval (days drawn again, 2000 draws, seed 0) -> results/<run>/common_distance.md, .csv and .json
zvo works out its own region and does not read the distance: its results are the same in every table.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from _common import OUT, RESULTS, RUN, WORKERS
from _runs import DONE, base_ready, call, environment, prepare, tern

HERE = Path(__file__).resolve().parent
WHO = ("kvo", "sbmpc", "zvo", "ism", "hbpvo")
COPY = ("encounters.parquet", "exclude.parquet", "steps.parquet", "changes.parquet", "rows.pkl", "turns.parquet", "hind.parquet", "models.pkl", "tables.json",
        "replay.parquet", "replay_versions.json", "multi_pairs.parquet", "base_replay.parquet")
TEST, CURVE = f"{RUN}_fixed030", f"{RUN}_curve"
REPLAY, GUARD = f"{TEST}_replay", f"{RUN}_guard03"
read = lambda f: json.loads(f.read_text(encoding="utf-8"))
KEEP = ("SO maintain", "OV maintain")


def kept(T, w):
    """Share of stand-on and overtaken ships that keep course and speed (role_outcomes.csv)."""
    return {m: {k: float(v[k]) for k in ("value", "lo", "hi")} for m in KEEP for _, v in T[(T["measure"] == m) & (T["method"] == w)].iterrows()}


def equal(a, b):
    """The same number (or, in a run too small for it, no number on both sides)."""
    return a is None and b is None or a is not None and b is not None and abs(a - b) < 1e-9


def number(v, ci):
    return "-" if v is None else f"{v:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci and None not in ci else "")


def energies():
    """In a process of its own (TERN_RUN = the replay run): the methods at 0.30 n mile, the same methods as in the run (<name>_base), and the pairs."""
    from tern import metrics
    from tern.util import write_json
    names = ("crew", "agent", "agent_like", "net") + WHO + tuple(f"{w}_base" for w in WHO)
    pairs = [(a, w, f"{a} minus {w}") for a in ("agent", "agent_like") for w in WHO] + [(w, f"{w}_base", f"{w}: 0.30 minus the main table") for w in WHO]
    write_json(metrics.compare(names, pairs=pairs), "energies")


def behaviour(workers):
    ref = RESULTS / TEST
    if not (ref / DONE).exists():
        sys.exit("the test fixed030 is missing: python experiments/sensitivity.py --only fixed030")
    dst = prepare(REPLAY, COPY + ("base_methods.json", "hbpvo_curve.json"))
    (dst / "hbpvo_curve.json").write_bytes((ref / "hbpvo_curve.json").read_bytes())      # HB-PVO: the curve fitted at this distance, as in the test
    sets = {k: v for k, v in read(ref / DONE)["asked"]["baselines"].items() if k != "zvo"}
    env = environment(TERN_SET=json.dumps({"baselines": sets}))
    call(tern(REPLAY, workers, "evaluate", "--only", "compare:replay"), env)
    call([sys.executable, HERE / "outcomes_by_role.py", "--run", REPLAY], {**env, "TERN_RUN": REPLAY})
    N, B = pd.read_parquet(dst / "base_replay.parquet"), pd.read_parquet(OUT / "base_replay.parquet")
    S = pd.read_parquet(ref / "scene_metrics" / "runs.parquet")
    S = S[S["mode"] == "replay"]
    steps = lambda X, w, k: X[X["who"] == w].set_index(["date", "enc"])[k].astype(float).sort_index()
    check = {}
    for w in WHO:
        x, y = steps(N, w, "n_steps"), steps(S, w, "avoid_per_ship")
        check[w] = dict(encounters=len(x), errors=int((N.loc[N["who"] == w, "error"] != "").sum()), same_encounters=bool(x.index.equals(y.index)),
                        other_number_of_commands=int((np.abs(x - y.reindex(x.index)) > 1e-9).sum()), changed_against_the_run=int((x != steps(B, w, "n_steps").reindex(x.index)).sum()))
    old = B[B["who"].isin(WHO)].assign(who=lambda X: X["who"] + "_base")
    pd.concat([N, old], ignore_index=True).to_parquet(dst / "base_replay.parquet")       # only now: the step above must not see these rows
    call([sys.executable, HERE / "common_distance.py", "--energies"], {**env, "TERN_RUN": REPLAY})
    C, main_run = read(dst / "energies.json"), read(OUT / "compare.json")
    T, T0 = pd.read_csv(dst / "role_outcomes.csv"), pd.read_csv(OUT / "role_outcomes.csv")
    same = all(equal(C["rows"][n]["energy"], main_run["rows"][w]["energy"]) for w, n in [("agent", "agent")] + [(w, f"{w}_base") for w in WHO]) and json.dumps(kept(T, "agent")) == json.dumps(kept(T0, "agent"))
    res = dict(nm=0.30, same_as_the_run=bool(same), check=check, energy={w: dict(value=x["energy"], ci=x["ci"].get("energy")) for w, x in C["rows"].items() if w != "crew"},
               difference=[dict(what=p.get("part"), value=p["diff"].get("energy"), ci=p["ci"].get("energy")) for p in C["pairs"]],
               keep={w: kept(T, w) for w in ("crew", "agent", "agent_like", *WHO)})
    (dst / "behaviour.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    ok = same and all(c["same_encounters"] and not c["errors"] and not c["other_number_of_commands"] for c in check.values())
    print("planners at 0.30 n mile: " + ("checks passed" if ok else "WARNING  a check failed: do not use these numbers before it is explained"))


def guard(workers):
    dst = prepare(GUARD, COPY)
    env = environment(TERN_SET=json.dumps({"method": {"ablation": ["guard03"], "pairs": [["agent", "guard03", "emergency check at 0.2 n mile in place of 0.3 n mile"]]}}))
    call(tern(GUARD, workers, "experiments", "--only", "ablation:replay", "ablation:summary"), env)
    call([sys.executable, HERE / "outcomes_by_role.py", "--run", GUARD], {**env, "TERN_RUN": GUARD})
    new, old = read(dst / "ablation.json"), read(OUT / "compare.json")["rows"]
    T, T0 = pd.read_csv(dst / "role_outcomes.csv"), pd.read_csv(OUT / "role_outcomes.csv")
    same = equal(new["rows"]["agent"]["energy"], old["agent"]["energy"]) and json.dumps(kept(T, "agent")) == json.dumps(kept(T0, "agent"))
    d = new["pairs"][0]
    res = dict(same_as_the_run=bool(same), energy={w: dict(value=new["rows"][w]["energy"], ci=new["rows"][w]["ci"].get("energy")) for w in ("agent", "guard03")},
               energy_difference=dict(what="TERN (0.2) minus this version (0.3)", value=d["diff"].get("energy"), ci=d["ci"].get("energy")), keep={w: kept(T, w) for w in ("crew", "agent", "guard03", "kvo")})
    (dst / "behaviour.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("emergency check at 0.3 n mile: " + ("TERN itself has the values of the run" if same else "WARNING  TERN itself does not have the values of the run: do not use these numbers"))


COLS = [("contact", "hulls overlap (%)", 100, 2), ("below_0.1", "< 0.1 (%)", 100, 2), ("below_0.2", "< 0.2 (%)", 100, 2), ("below_0.3", "< 0.3 (%)", 100, 2),
        ("commands_per_ship", "commands per ship", 1, 3), ("cross_track_nm", "offset (n mile)", 1, 3)]


def tables():
    def load(run):
        f = RESULTS / run / "scene_metrics" / "runs.parquet"
        if not f.exists():
            sys.exit(f"{f} is missing: python experiments/sensitivity.py --only fixed030 curve")
        R = pd.read_parquet(f)
        return R[R["error"].fillna("") == ""]
    B, A, G = load(RUN), load(TEST), load(CURVE)

    def values(R, w, k, closed):
        m = (R["mode"] == "closed") if closed else (R["mode"] == "replay") & (R["group"] == "A")
        return R[m & (R["who"] == w)].groupby(["date", "enc"])[k].mean().dropna()

    L, rows = ["# TERN and the planners at one safety distance", "", "In brackets: the first method of the table minus this method, with the 95 % interval (days drawn again, 2000 draws); * = the interval leaves out 0."], []
    for closed, title in ((True, "Closed loop"), (False, "Replay, group A")):
        days = sorted(values(B, "agent", "below_0.1", closed).index.get_level_values(0).unique())
        n = len(days)
        W = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000)]).astype(float)

        def boot(x):
            d = np.array([days.index(q) for q in x.index.get_level_values(0)])
            with np.errstate(invalid="ignore", divide="ignore"):
                return (W @ np.bincount(d, x.to_numpy(float), n)) / (W @ np.bincount(d, minlength=n))
        parts = [("planners at 0.52 n mile, TERN", (B, "agent"), [(w, B, w) for w in WHO]),
                 ("planners at 0.30 n mile, TERN with the edge of the band (0.3 n mile) in place of D", (B, "agent_like"), [(w, A, w) for w in WHO]),
                 ("planners at 0.30 n mile, TERN", (B, "agent"), [(w, A, w) for w in WHO] + [("net", B, "net"), ("crew", B, "crew")])]
        if closed:
            parts.append(("TERN with the emergency check at 0.3 n mile (2 runs per encounter)", (G, "guard03"), [("kvo, 0.52", B, "kvo"), ("kvo, 0.30", A, "kvo"), ("sbmpc, 0.52", B, "sbmpc"), ("act_now", G, "act_now")]))
        for what, (R0, w0), items in parts:
            ref = {k: boot(values(R0, w0, k, closed)) for k, *_ in COLS if len(values(R0, w0, k, closed))}
            if not ref:
                continue
            L += ["", f"## {title}: {what}", "", "| method | " + " | ".join(c[1] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|",
                  f"| {w0} | " + " | ".join(f"{f * ref[k][0]:.{nd}f}" if k in ref else "-" for k, _, f, nd in COLS) + " |"]
            for name, R, w in items:
                cells = []
                for k, _, f, nd in COLS:
                    x = values(R, w, k, closed)
                    if not len(x) or k not in ref:
                        cells.append("-")
                        continue
                    v = boot(x)
                    d = f * (ref[k] - v)
                    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                    rows.append(dict(setting="closed" if closed else "replay_A", table=what, reference=w0, method=name, measure=k, n=len(x), value=f * v[0], diff=d[0], lo=lo, hi=hi))
                    cells.append(f"{f * v[0]:.{nd}f} ({d[0]:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]{'*' if lo * hi > 0 else ''})")
                L.append(f"| {name} | " + " | ".join(cells) + " |")
    have = {k: read(RESULTS / r / "behaviour.json") for k, r in (("planners_030", REPLAY), ("guard03", GUARD)) if (RESULTS / r / "behaviour.json").exists()}
    if "planners_030" in have:
        J = have["planners_030"]
        L += ["", "## Planners at 0.30 n mile: likeness to the crews", "", "| method | energy distance to the crews | stand-on ships that keep course and speed (%) | overtaken ships that keep course and speed (%) |", "|---|---|---|---|"]
        for w in ("agent", "agent_like", *WHO):
            e, k = J["energy"][w], J["keep"][w]
            L.append(f"| {w} | {number(e['value'], e['ci'])} | " + " | ".join(f"{k[m]['value']:.1f}" if m in k else "-" for m in KEEP) + " |")
    (OUT / "common_distance.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "common_distance.csv", index=False)
    (OUT / "common_distance.json").write_text(json.dumps(have, indent=1), encoding="utf-8")
    print("\n".join(L))
    print(f"\nwritten: {OUT / 'common_distance.md'}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--workers", type=int, default=WORKERS)
    a.add_argument("--compare", action="store_true")
    a.add_argument("--energies", action="store_true", help=argparse.SUPPRESS)
    o = a.parse_args()
    if o.energies:
        return energies()
    if not o.compare:
        base_ready()
        if not (OUT / "role_outcomes.csv").exists():
            sys.exit("role_outcomes.csv is missing: tern experiments --only roles")
        behaviour(o.workers)
        guard(o.workers)
    tables()


if __name__ == "__main__":
    main()
