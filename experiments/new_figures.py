"""The numbers behind three figures of the paper -> results/<run>/new_figures.json. Nothing is simulated: result files are read.

    acting     when the crews and TERN first act, and table H against the crews on the test days     (further_checks.py, check timing)
    distance   the distance the crews' turns open to, without the cut at the edge of the band        (further_checks.py, check distance)
    effort     safety against effort in the closed loop: the versions of the test 'curve' and the planners at 0.30 and 0.52 n mile
                                                                                                    (sensitivity.py, tests curve and fixed030)
    tern sensitivity --only new_figures        after the step further of 'tern experiments' and the step tests

Intervals: the days drawn again with replacement, 2000 times, seed 0, as everywhere in the paper.
"""
import json
import pickle
import sys

import numpy as np
import pandas as pd

import further_checks as FC
from _common import OUT as B
from _common import RESULTS, RUN
from tern import agent
from tern.config import BAND, FIT_END, GAIN_MIN, TURN_MIN

KEY, N = ["date", "enc"], 2000
if not (B / "further_checks.json").exists():
    sys.exit("run 'tern experiments --only further' first")
OLD = json.loads((B / "further_checks.json").read_text(encoding="utf-8"))


def weights(n):
    return np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=N)]).astype(float)


def band(x):
    """Row 0 = all days once; the interval from the other rows."""
    return dict(v=x[0].tolist(), lo=np.nanpercentile(x[1:], 2.5, axis=0).tolist(), hi=np.nanpercentile(x[1:], 97.5, axis=0).tolist())


# ------------------------------------------------------------------ acting: when the crews and TERN first act; table H on the test days
def km(day, time, event, days, last=360):
    """Kaplan-Meier on the 10 s steps 0 ... last, for every draw of the days: share that has acted."""
    d, t = np.searchsorted(days, day), np.minimum(np.asarray(time, int), last + 1)
    ev, out = np.zeros((len(days), last + 2)), np.zeros((len(days), last + 2))
    np.add.at(ev, (d[event], t[event]), 1)
    np.add.at(out, (d, t), 1)
    W = weights(len(days))
    e, o = W @ ev, W @ out
    risk = np.cumsum(o[:, ::-1], axis=1)[:, ::-1]            # still observed and not acted at the start of the step
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.cumprod(np.where(risk > 0, 1 - e / risk, 1.0), axis=1)
    return 1 - s[:, :last + 1], risk[0, :last + 1]


E, _ = agent.test_set()
E = E[E["group"].isin(["A", "Nin"])]
R = pd.read_parquet(B / "replay.parquet", columns=["date", "enc", "draw", "who", "acted", "k_first"]).merge(E[KEY + ["k_start", "k_end"]], on=KEY)
days = np.array(sorted(R["date"].unique()))
act = dict(minutes=(np.arange(0, 361, 3) / 6).tolist(), encounters=len(E), at_risk={}, acted={})
for who in ("crew", "agent"):
    g = R[R["who"] == who]
    a = ((g["acted"] == 1) & (g["k_first"] >= 0) & (g["k_first"] <= g["k_end"])).to_numpy()
    F, risk = km(g["date"].to_numpy(), np.where(a, g["k_first"] - g["k_start"], g["k_end"] - g["k_start"]), a, days)
    act["acted"][who] = band(F[:, ::3])
    act["at_risk"][who] = [int(round(risk[k] / g["draw"].nunique())) for k in (0, 60, 120, 180, 240, 300, 360)]
    old = 1 - np.array(OLD["timing"][f"no_turn_yet_{who}"])
    assert np.abs(F[0, ::12] - old).max() < 1e-9, (who, np.abs(F[0, ::12] - old).max())      # the numbers of further_checks.py

M, S = pickle.load(open(B / "models.pkl", "rb")), FC.data(B)
V = S[(S["date"] > FIT_END) & (S["mn"] < BAND) & (S["tau"] > 0)].sort_values(KEY + ["k"]).copy()
V["p"] = FC.table_h(M, V)
V["n"] = V.groupby(KEY).cumcount() + 1
V["first"] = V.groupby(KEY)["y"].cumsum() - V["y"] == 0
vd = np.array(sorted(V["date"].unique()))
W = weights(len(vd))


def by_day(G, col, val):
    """days x groups: the sum of val over the rows of every day and group."""
    X = np.zeros((len(vd), int(G[col].max()) + 1))
    np.add.at(X, (np.searchsorted(vd, G["date"]), G[col].to_numpy(int)), np.asarray(val, float))
    return X


F = V[V["first"] & (V["n"] <= 60)].assign(n=lambda x: x["n"] - 1)
risk, turn, pr, net = (W @ by_day(F, "n", v) for v in (np.ones(len(F)), F["y"], F["p"], (F["p"] - M["when_bg"]).clip(lower=0)))
act["in_band"] = dict(minutes=[(i + 1) / 2 for i in range(60)], crew=band(1 - np.cumprod(1 - turn / risk, axis=1)), H=band(1 - np.cumprod(1 - pr / risk, axis=1)), H_less_background=band(1 - np.cumprod(1 - net / risk, axis=1)),
                     at_risk=risk[0].astype(int).tolist())
for k, o in (("crew", "crews"), ("H", "table_H"), ("H_less_background", "table_H_less_background")):
    assert np.abs(1 - np.array(act["in_band"][k]["v"]) - np.array(OLD["timing"]["in_band"][o])).max() < 1e-9, k
V["q"] = pd.qcut(V["p"], 10, duplicates="drop").cat.codes
n, y, p = (W @ by_day(V, "q", v) for v in (np.ones(len(V)), V["y"], V["p"]))
act["calibration"] = dict(steps=n[0].astype(int).tolist(), predicted=band(100 * p / n), observed=band(100 * y / n))
act["calibration"]["ratio_all"] = band((y.sum(1) / p.sum(1))[:, None])
assert np.allclose(act["calibration"]["observed"]["v"], [r["observed_per100"] for r in OLD["timing"]["calibration"]])

# ------------------------------------------------------------------ distance: the distance the crews' turns open to, with no cut
C = pd.read_parquet(B / "changes.parquet", columns=["date", "turn", "gain_j", "m_old", "m_new"])
C = C[(C["date"].astype(str) <= FIT_END) & (C["turn"].abs() >= TURN_MIN) & (C["gain_j"] > GAIN_MIN) & np.isfinite(C["m_new"])]
T = C[C["m_old"] < BAND]
assert len(T) == OLD["distance"]["no_cut"]["all"]["n"]
edges = np.arange(0, 1.5001, 0.05)
fd = np.array(sorted(C["date"].unique()))
wf = weights(len(fd))


def medians(X):
    """The median of m_new for every draw of the days (weighted by how often a day was drawn)."""
    X = X.sort_values("m_new")
    v, d = X["m_new"].to_numpy(), np.searchsorted(fd, X["date"])
    out = np.empty(N + 1)
    for i in range(N + 1):
        c = np.cumsum(wf[i, d])
        out[i] = 0.5 * (v[np.searchsorted(c, c[-1] / 2, "left")] + v[np.searchsorted(c, c[-1] / 2, "right")])
    return out[:, None]


dist = dict(edges=edges.tolist(), n=np.histogram(T["m_new"], edges)[0].tolist(), beyond=int((T["m_new"] >= edges[-1]).sum()), turns=len(T), inside=int((T["m_new"] < BAND).sum()), median_all=band(medians(T)),
          median_leaving=band(medians(T[T["m_new"] >= BAND])), by_edge=[])
for b in (0.20, 0.25, 0.30, 0.35, 0.40):
    X = C[(C["m_old"] < b) & (C["m_new"] >= b)]
    dist["by_edge"].append(dict(edge=b, turns=len(X), D=band(medians(X))))

# ------------------------------------------------------------------ effort: safety against effort, closed loop
def closed(run, who):
    X = pd.read_parquet(RESULTS / run / "scene_metrics" / "runs.parquet")
    X = X[(X["mode"] == "closed") & (X["who"] == who) & (X["error"].fillna("") == "")]
    g = X.groupby(KEY)[["below_0.1", "below_0.2", "below_0.3", "commands_per_ship"]].mean()
    d = np.array(sorted(X["date"].unique()))
    w, out = weights(len(d)), dict(encounters=len(g), runs=int(X["draw"].nunique()))
    for k, f in (("below_0.1", 100), ("below_0.2", 100), ("below_0.3", 100), ("commands_per_ship", 1)):
        s = g[k].groupby(level=0).agg(["sum", "size"]).reindex(d).to_numpy(float)
        out[k] = band((f * (w @ s[:, 0]) / (w @ s[:, 1]))[:, None])
    return out


eff = {w: closed(f"{RUN}_curve", w) for w in ("h_x05", "agent", "h_x2", "h_x4", "act_now", "guard01", "guard03")}
eff.update({f"{w}_{nm}": closed(r, w) for w in ("kvo", "sbmpc") for nm, r in (("30", f"{RUN}_fixed030"), ("52", RUN))})
(B / "new_figures.json").write_text(json.dumps(dict(acting=act, distance=dist, effort=eff)), encoding="utf-8")

one = lambda b, i=0, f=1: f"{f * b['v'][i]:.3f} [{f * b['lo'][i]:.3f}, {f * b['hi'][i]:.3f}]"
print("acted after 10/20/30/60 min:", {w: [one(act["acted"][w], 2 * t, 100) for t in (10, 20, 30, 60)] for w in act["acted"]}, act["at_risk"])
print("   in band after 10/30 min:", {k: [one(act["in_band"][k], i, 100) for i in (19, 59)] for k in ("crew", "H", "H_less_background")}, "observed / predicted", one(act["calibration"]["ratio_all"]))
print("distance", dist["turns"], dist["inside"], dist["beyond"], one(dist["median_all"]), one(dist["median_leaving"]), [(r["edge"], r["turns"], one(r["D"])) for r in dist["by_edge"]])
print("effort", {k: (r["runs"], one(r["commands_per_ship"]), one(r["below_0.2"]), one(r["below_0.3"])) for k, r in eff.items()})
