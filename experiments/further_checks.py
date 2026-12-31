"""Closer looks at the record and at the results that need no new simulation: they read the tables of a finished run.

    python experiments/further_checks.py [--only timing turns placebo distance testset nin close edge ships] [--workers N]

    timing     When is the first avoidance turn made? Share of encounters still without one, by minutes since the start of the run, for the
               crews and for the agent (replay, groups A and Nin); and by steps spent inside the band on the crews' record, beside what table H
               gives for the same steps. Table H on the test days: predicted against observed rate. Do ships differ beyond table H?
    turns      Rate of ALL turns, of the turns that open the distance, and of their mirror images, by DCPA; the background rate if a turn
               that has nothing to do with the other ships goes to either side with the same probability.
    placebo    The same rates when the other ships are those of the same place 2 h later: what is left cannot be avoidance.
    distance   The distance the turns reach without the cut at the band edge, and D for band edges of 0.20 to 0.40 n mile.
    testset    Where every encounter of the test days goes: in a group of the test, or left out, and why.
    nin        Group Nin (the crew changed nothing): did the other ship change course or speed before the closest approach, and did the
               predicted distance grow because of it?
    close      Every pair that came below 0.1 n mile with the agent: ships, sizes, distance, the same pair with the plan kept and on the
               crews' record, hull overlap. One row per encounter and pair, to be explained one by one.
    edge       Commands against the directional condition although a compliant command came within 0.05 n mile of the band edge.
    ships      Differences of the agent to the other methods with intervals from drawing the own SHIPS again, beside the days.

Run by 'tern experiments' (step further). Writes results/<run>/further_checks.json and .md.
"""
import argparse
import json

import numpy as np
import pandas as pd

from _common import OUT, WORKERS

KEY = ["date", "enc"]
SHIFT, EVERY = 720, 25                                         # placebo: steps of 10 s (2 h); one of so many steps without a turn is read
EDGES = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5]


def data(OUT):
    """The steps with the change of command made at each of them; opening turn = y."""
    from tern.config import DB, GAIN_MIN, NM, TB, TURN_MIN
    S = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "ego", "k", "acted", "ev_i", "m", "tau", "role", "cmd_dpsi", "cmd_u"])
    C = pd.read_parquet(OUT / "changes.parquet", columns=["date", "enc", "i", "turn", "gain_j", "m_old", "d_mir", "dpsi", "u"])
    S = S.merge(C.rename(columns={"i": "ev_i"}), on=["date", "enc", "ev_i"], how="left")
    S["mn"], S["tm"] = (S["m"] / NM).fillna(9.0), (S["tau"] / 60).fillna(40.0)
    S["turned"] = (S["acted"] == 1) & (S["turn"].abs() >= TURN_MIN)
    S["y"] = S["turned"] & (S["gain_j"] > GAIN_MIN)
    S["mirror"] = S["turned"] & (S["d_mir"] / NM - S["m_old"] > GAIN_MIN)
    S["d"], S["t"] = np.digitize(S["mn"], DB) - 1, np.digitize(S["tm"], TB) - 1
    return S


def table_h(M, S):
    from tern.config import GIVE
    pool = [M["when_pool"].get(k, M["when_base"]) for k in zip(S["d"], S["t"])]
    return np.array([M["when_type"].get((d, t, r), p) if r in GIVE else p for d, t, r, p in zip(S["d"], S["t"], S["role"], pool)])


def survival(time, event, grid):
    """Kaplan-Meier: share without the event after each time of the grid. time = of the event, or of the end of the observation."""
    time, event = np.asarray(time, float), np.asarray(event, bool)
    s, out, last = 1.0, [], -np.inf
    for g in grid:
        for t in np.unique(time[event & (time > last) & (time <= g)]):
            s *= 1 - (event & (time == t)).sum() / (time >= t).sum()
        out.append(float(s))
        last = g
    return out


def timing(OUT, workers):
    import pickle
    from tern import agent
    from tern.config import BAND, FIT_END
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln
    M, S = pickle.load(open(OUT / "models.pkl", "rb")), data(OUT)
    E, _ = agent.test_set()
    E = E[E["group"].isin(["A", "Nin"])]
    R = pd.read_parquet(OUT / "replay.parquet", columns=["date", "enc", "who", "acted", "k_first"]).merge(E[KEY + ["k_start", "k_end"]], on=KEY)
    grid, out = list(range(0, 61, 2)), dict(minutes=None)
    out["minutes"] = grid
    for who in ("crew", "agent"):
        g = R[R["who"] == who]
        a = (g["acted"] == 1) & (g["k_first"] >= 0) & (g["k_first"] <= g["k_end"])
        out[f"no_turn_yet_{who}"] = survival(np.where(a, g["k_first"] - g["k_start"], g["k_end"] - g["k_start"]) / 6.0, a, grid)
    V = S[(S["date"] > FIT_END) & (S["mn"] < BAND) & (S["tau"] > 0)].sort_values(KEY + ["k"]).copy()
    V["p"] = table_h(M, V)
    V["n"] = V.groupby(KEY).cumcount() + 1                    # steps inside the band so far
    V["before"] = V.groupby(KEY)["y"].cumsum() - V["y"]
    F = V[V["before"] == 0]                                  # up to and with the first opening turn
    h = F.groupby("n").agg(at_risk=("y", "size"), turns=("y", "sum"), p=("p", "mean"))
    h = h[h.index <= 60]
    net_p = F.assign(q=(F["p"] - M["when_bg"]).clip(lower=0)).groupby("n")["q"].mean().reindex(h.index)
    out["in_band"] = dict(steps=h.index.tolist(), at_risk=h["at_risk"].tolist(), crews=np.cumprod(1 - h["turns"] / h["at_risk"]).tolist(), table_H=np.cumprod(1 - h["p"]).tolist(),
                          table_H_less_background=np.cumprod(1 - net_p).tolist())
    b = pd.qcut(V["p"], 10, duplicates="drop")
    out["calibration"] = [dict(steps=int(len(g)), predicted_per100=100 * float(g["p"].mean()), observed_per100=100 * float(g["y"].mean())) for _, g in V.groupby(b, observed=True)]
    # Do ships differ beyond table H? Turns of a ship: Poisson with mean (what H expects) x (a factor of the ship, gamma, mean 1, variance v). v = 0: no difference.
    q = V.groupby("ego").agg(o=("y", "sum"), e=("p", "sum"))
    o, e = q["o"].to_numpy(float), q["e"].to_numpy(float)
    e = e * o.sum() / e.sum()
    ll0 = float((o * np.log(e) - e - gammaln(o + 1)).sum())
    ll = lambda v: float((gammaln(o + 1 / v) - gammaln(1 / v) - gammaln(o + 1) + o * np.log(e * v / (1 + e * v)) - np.log1p(e * v) / v).sum())
    r = minimize_scalar(lambda x: -ll(np.exp(x)), bounds=(-8, 3), method="bounded")
    out["ships"] = dict(ships=int(len(q)), turns=int(o.sum()), variance_of_the_factor=float(np.exp(r.x)), likelihood_ratio=float(max(2 * (-r.fun - ll0), 0.0)),
                        note="likelihood ratio above 2.71: the ships differ (5 %, the variance cannot be negative)")
    return out


def turns(OUT, workers):
    from tern.config import BAND, FIT_END
    S = data(OUT)
    S = S[S["date"] <= FIT_END]
    g = S.groupby(pd.cut(S["mn"], EDGES, right=False), observed=True)
    T = g.agg(steps=("y", "size"), turned=("turned", "mean"), opens=("y", "mean"), mirror=("mirror", "mean"))
    T["share_random"] = (T["opens"] + T["mirror"]) / 2 / T["turned"]              # a turn to a side drawn at random opens the distance with this probability
    ref, band = S["mn"].between(0.5, 1.0, inclusive="left"), (S["mn"] < BAND) & (S["tau"] > 0)
    rate = float(S.loc[ref, "turned"].mean())                 # turns that have nothing to do with ships: at most all turns of the reference steps
    share = float((S.loc[band, "y"].sum() + S.loc[band, "mirror"].sum()) / 2 / S.loc[band, "turned"].sum())
    return dict(by_dcpa=[dict(dcpa=str(k), **{c: float(v) for c, v in r.items()}) for k, r in T.iterrows()], background_paper_per100=100 * float(S.loc[ref, "y"].mean()),
                background_corrected_per100=100 * rate * share, in_band_per100=100 * float(S.loc[band, "y"].mean()),
                note="background_corrected = (all turns between 0.5 and 1 n mile) x (chance that a turn to a random side opens the distance inside the band)")


def placebo_day(args):
    from tern.core import plane as ap
    from tern.config import DT, KN, NM, ROOT
    day, rows = args
    D, E, out = ap.Day(day), pd.read_parquet(ROOT / day / "encounters.parquet").set_index("enc"), []
    for enc, ego, k, turned, dp0, u0, dp1, u1 in rows:
        e, o = E.loc[enc], D.own(ego, k)
        k2 = k + SHIFT if k + SHIFT < 24 * 3600 / DT else k - SHIFT
        tg = [t for t in D.targets(ego, k2, o[0]) if t[0] != ego] if o is not None else []
        if not tg:
            continue
        cmds = [(dp0, u0)] + ([(dp1, u1), (2 * dp0 - dp1, max(2 * u0 - u1, 0.05))] if turned else [])
        _, sim = ap.cpa(D, ego, k, float(e["L_own"]), np.radians(e["psi_plan"]), e["U_plan_kn"] * KN, (dp0, u0), cmds, own=o, tg=tg)
        app = np.flatnonzero(sim["tmin"][:, 0] > 0)
        if len(app):
            d = sim["dmin"][app[np.argmin(sim["dmin"][app, 0])]] / NM
            out.append((bool(turned), float(d[0]), float(d[1] - d[0]) if turned else np.nan, float(d[2] - d[0]) if turned else np.nan))
    return day, out


def placebo(OUT, workers):
    from tern.config import FIT_END, GAIN_MIN
    from tern.util import parallel
    S = data(OUT)
    S = S[S["date"] <= FIT_END].reset_index(drop=True)
    S = S[S["turned"] | (np.random.default_rng(0).random(len(S)) < 1 / EVERY)]
    cols = ["enc", "ego", "k", "turned", "cmd_dpsi", "cmd_u", "dpsi", "u"]
    tasks = [(d, [tuple(r) for r in g[cols].itertuples(index=False)]) for d, g in S.groupby("date")]
    X = pd.DataFrame([r for _, rr in parallel(placebo_day, tasks, workers, "placebo") for r in rr], columns=["turned", "mn", "gain", "mirror"])
    X["w"] = np.where(X["turned"], 1.0, EVERY)               # a step without a turn stands for the ones that were not read
    rows = []
    for b, g in X.groupby(pd.cut(X["mn"], EDGES, right=False), observed=True):
        n = float(g["w"].sum())
        rows.append(dict(dcpa=str(b), steps=n, turned_per100=100 * float(g["turned"].sum()) / n, opens_per100=100 * float((g["gain"] > GAIN_MIN).sum()) / n,
                         mirror_per100=100 * float((g["mirror"] > GAIN_MIN).sum()) / n))
    return dict(shift_h=SHIFT * 10 / 3600, by_dcpa=rows, note="other ships taken from the same place 2 h later: a rate that still rises towards 0 comes from the geometry, not from avoidance")


def distance(OUT, workers):
    T = pd.read_parquet(OUT / "turns.parquet")
    T = T[T["fit"] & T["opens"] & np.isfinite(T["m_new"])]
    q = lambda x: dict(n=int(len(x)), **{f"q{p}": float(np.percentile(x, p)) for p in (5, 10, 25, 50, 75, 90, 95)}) if len(x) else dict(n=0)
    edges = [0.20, 0.25, 0.30]                               # turns.parquet holds the turns made below the band edge of the run: a wider band needs changes.parquet
    out = dict(no_cut={"all": q(T["m_new"]), **{r: q(g["m_new"]) for r, g in T.groupby("role")}}, still_inside_the_band=float((T["m_new"] < 0.3).mean()),
               histogram=dict(edges=np.arange(0, 2.01, 0.05).round(2).tolist(), n=np.histogram(T["m_new"], np.arange(0, 2.01, 0.05))[0].tolist()), by_edge=[])
    from tern.config import FIT_END, GAIN_MIN, TURN_MIN
    C = pd.read_parquet(OUT / "changes.parquet", columns=["date", "enc", "i", "turn", "gain_j", "m_old", "m_new"])
    S = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "ev_i", "acted", "role"])
    C = C.merge(S[S["acted"] == 1].rename(columns={"ev_i": "i"})[["date", "enc", "i", "role"]], on=["date", "enc", "i"])
    C = C[(C["date"] <= FIT_END) & (C["turn"].abs() >= TURN_MIN) & (C["gain_j"] > GAIN_MIN) & np.isfinite(C["m_new"])]
    for b in edges + [0.35, 0.40]:
        x = C[(C["m_old"] < b) & (C["m_new"] >= b)]
        out["by_edge"].append(dict(edge=b, n=int(len(x)), D=float(x["m_new"].median()), D_by_type={r: float(g["m_new"].median()) for r, g in x.groupby("role")}))
    return out


def testset(OUT, workers):
    from tern import agent, config
    from tern.config import DU_MIN, ROOT, TEST_BAND, TEST_GAIN, TURN_MIN
    days = config.days("val")
    W = pd.concat([pd.read_parquet(ROOT / d / "encounters.parquet", columns=["enc", "k_start", "k_end"]).assign(date=d) for d in days])
    C = pd.read_parquet(OUT / "changes.parquet")
    S = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "k", "seg", "acted", "m", "tau"])
    C, S = C[C["date"].isin(days)], S[S["date"].isin(days)]
    A, Nin, Nout = agent.groups(W, C, S)
    W = W.merge(S[KEY].drop_duplicates(), on=KEY)
    X = C.merge(W, on=KEY)
    early = X[X["k_d"] < X["k_start"]][KEY].drop_duplicates()
    f = X[(X["k_d"] >= X["k_start"]) & (X["k_d"] <= X["k_end"])].sort_values(KEY + ["i"]).groupby(KEY).first().reset_index()
    f = f.merge(early.assign(early=1), on=KEY, how="left").query("early != 1")
    turn, slow, band, opens = f["turn"].abs() >= TURN_MIN, f["du"].abs() >= DU_MIN, f["m_old"] < TEST_BAND, f["gain_j"] > TEST_GAIN
    kind = np.select([turn & band & opens, turn & band, turn & opens & (f["m_old"] < 1.0), turn, slow & band, slow],
                     ["group A", "first change: a turn inside the band that does not open the distance", "first change: an opening turn before the band, DCPA up to 1 n mile (early action)",
                      "first change: another turn outside the band", "first change: speed alone, inside the band", "first change: speed alone, outside the band"], "first change: below the thresholds")
    n = pd.Series(kind).value_counts().to_dict()
    left = int(len(W) - len(early) - len(f) - len(Nin) - len(Nout))
    return dict(encounters=int(len(W)), group_Nin=int(len(Nin)), group_Nout_all=int(len(Nout)), group_Nout_drawn=int(min(config.N_NONE, len(Nout))), command_changed_before_the_start=int(len(early)),
                by_first_change={k: int(v) for k, v in n.items()}, not_explained=left)


def nin_day(args):
    from tern.core import plane as ap
    from tern.config import DT, KN, NM
    day, rows = args
    D, out = ap.Day(day), []
    for enc, ego, tgt, L, psi, U, k0, k1 in rows:
        o = D.own(ego, k0)
        if o is None:
            continue
        T = [(k, D.own(ego, k), D.own(tgt, k)) for k in range(k0, k1 + 1)]
        T = [(k, a, b) for k, a, b in T if a is not None and b is not None]
        first = [t for t in D.targets(ego, k0, o[0]) if t[0] == tgt]
        if len(T) < 12 or not first:
            continue
        _, sim = ap.cpa(D, ego, k0, L, np.radians(psi), U * KN, (0.0, 1.0), [(0.0, 1.0)], own=o, tg=first)
        d = np.array([np.hypot(*(b[0] - a[0])) for _, a, b in T])
        i = int(d.argmin())
        v = np.array([b[1] for _, _, b in T[:max(i + 1, 12)]])
        v = np.array([v[max(0, n - 5):n + 1].mean(axis=0) for n in range(5, len(v))])      # mean velocity over 60 s
        c, s = np.degrees(np.arctan2(v[:, 0], v[:, 1])), np.hypot(v[:, 0], v[:, 1])
        turn = float(np.abs((c - c[0] + 180) % 360 - 180).max())
        out.append(dict(date=day, enc=int(enc), target=int(tgt), type=str(D.typ.get(tgt) or ""), turn_deg=turn, speed_change=float(np.abs(s / max(s[0], 0.1) - 1).max()),
                        predicted_nm=float(sim["dmin"][0, 0] / NM), recorded_nm=float(d[i] / NM), minutes_to_cpa=(T[i][0] - k0) * DT / 60))
    return day, out


def nin(OUT, workers):
    """The other ship of a Nin encounter = the one that comes closest to the own ship if the plan is kept (replay, scene_metrics)."""
    from tern import agent
    from tern.config import DU_MIN, TURN_MIN
    from tern.util import parallel
    E, _ = agent.test_set()
    E = E[E["group"] == "Nin"]
    P = pd.read_parquet(OUT / "scene_metrics" / "pairs.parquet", columns=["date", "enc", "mode", "who", "a", "b", "d_m"])
    P = P[(P["mode"] == "replay") & (P["who"] == "keep")].sort_values("d_m").drop_duplicates(KEY)
    E = E.merge(P[KEY + ["b"]], on=KEY)
    cols = ["enc", "ego", "b", "L_own", "psi_plan", "U_plan_kn", "k_start", "k_end"]
    X = pd.DataFrame([r for _, rr in parallel(nin_day, [(d, [tuple(r) for r in g[cols].itertuples(index=False)]) for d, g in E.groupby("date")], workers, "nin") for r in rr])
    X["moved"] = (X["turn_deg"] >= TURN_MIN) | (X["speed_change"] >= DU_MIN)
    X["opened"] = X["recorded_nm"] - X["predicted_nm"]
    q = lambda g: dict(n=int(len(g)), predicted_median_nm=float(g["predicted_nm"].median()), recorded_median_nm=float(g["recorded_nm"].median()),
                       opened_by_more_than_005=float((g["opened"] > 0.05).mean()), recorded_below_03=float((g["recorded_nm"] < 0.3).mean())) if len(g) else dict(n=0)
    X.to_csv(OUT / "further_nin.csv", index=False)
    return dict(encounters=int(len(E)), read=int(len(X)), other_ship_changed_course_or_speed=float(X["moved"].mean()), moved=q(X[X["moved"]]), did_not=q(X[~X["moved"]]),
                note="moved: course by 5 deg or speed by 10 % or more, mean over 60 s, before the closest approach; it says that the other ship moved, not why")


def close(OUT, workers):
    P = pd.read_parquet(OUT / "scene_metrics" / "pairs.parquet")
    P = P[P["who"].isin(["agent", "crew"])]
    near = P[(P["who"] == "agent") & (P["d_m"] < 185.2)]
    crew = P[P["who"] == "crew"].groupby(KEY + ["mode", "a", "b"])["d_m"].min().rename("crew_m")
    runs = P[P["who"] == "agent"].groupby(KEY + ["mode"])["draw"].nunique().rename("runs")
    g = near.groupby(KEY + ["group", "mode", "a", "b"]).agg(runs_below=("draw", "nunique"), closest_m=("d_m", "min"), plan_kept_m=("keep_m", "min"), hulls=("contact", "sum"), service=("service", "first"),
                                                            size_known=("size_known", "first"), both_controlled=("ctrl", "first")).reset_index()
    g = g.merge(crew.reset_index(), on=KEY + ["mode", "a", "b"], how="left").merge(runs.reset_index(), on=KEY + ["mode"], how="left").sort_values(["mode", "closest_m"])
    from tern.config import ROOT
    S = {d: pd.read_parquet(ROOT / d / "static.parquet", columns=["mmsi", "length", "width", "ship_type"]).drop_duplicates("mmsi").set_index("mmsi") for d in g["date"].unique()}
    for s in ("a", "b"):
        for c in ("ship_type", "length", "width"):
            g[f"{s}_{c}"] = [S[d][c].get(m) for d, m in zip(g["date"], g[s])]
    g.to_csv(OUT / "further_close.csv", index=False)
    return dict(below_nm=0.1, rows=int(len(g)), encounters={m: int(x[KEY].drop_duplicates().shape[0]) for m, x in g.groupby("mode")},
                with_hull_overlap={m: int(x.loc[(x["hulls"] > 0) & ~x["service"].astype(bool), KEY].drop_duplicates().shape[0]) for m, x in g.groupby("mode")},
                no_closer_than_with_the_plan_kept=int((g["closest_m"] >= g["plan_kept_m"] - 1.0).sum()), table="further_close.csv")


def edge(OUT, workers):
    out = {}
    for name in ("replay", "abl_replay"):
        if (OUT / f"{name}.parquet").exists():
            R = pd.read_parquet(OUT / f"{name}.parquet")
            if "near_edge" not in R:
                raise SystemExit(f"{name}.parquet was made by an earlier version of the code: run stage validate again")
            for w, g in R[R["who"] != "crew"].groupby("who"):
                t = [c for x in g["taken"].dropna() for c in json.loads(x)]
                out[w] = dict(commands=len(t), not_compliant=int(sum(1 - c[2] for c in t)), near_edge=int(g["near_edge"].fillna(0).sum()))
    return dict(within_nm=0.05, by_version=out)


def ships(OUT, workers):
    E = pd.read_parquet(OUT / "encounters.parquet", columns=["date", "enc", "ego"])
    E["date"] = E["date"].astype(str)
    R = pd.read_parquet(OUT / "scene_metrics" / "runs.parquet")
    R = R[(R["mode"] == "closed") & (R["error"].fillna("") == "")]
    ks, rng, out = ["below_0.2", "below_0.3", "commands_per_ship"], np.random.default_rng(0), {}
    base = R[R["who"] == "agent"].groupby(KEY)[ks].mean()
    for m in [w for w in R["who"].unique() if w not in ("agent", "crew")]:
        d = (base - R[R["who"] == m].groupby(KEY)[ks].mean()).dropna().reset_index().merge(E, on=KEY)
        out[m] = {}
        for k in ks:
            r = dict(diff=float(d[k].mean()))
            for unit in ("date", "ego"):
                g = d.groupby(unit)[k].agg(["sum", "size"])
                i = rng.integers(0, len(g), (2000, len(g)))
                b = g["sum"].to_numpy()[i].sum(1) / g["size"].to_numpy()[i].sum(1)
                r["ci_days" if unit == "date" else "ci_ships"] = [float(v) for v in np.percentile(b, [2.5, 97.5])]
            out[m][k] = r
    return dict(encounters=int(len(base)), ships=int(E.merge(base.reset_index()[KEY], on=KEY)["ego"].nunique()), agent_minus=out)


CHECKS = dict(timing=timing, turns=turns, placebo=placebo, distance=distance, testset=testset, nin=nin, close=close, edge=edge, ships=ships)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--only", nargs="*", default=list(CHECKS), choices=list(CHECKS))
    a.add_argument("--workers", type=int, default=WORKERS)
    o = a.parse_args()
    from tern import util
    f = OUT / "further_checks.json"
    J = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for k in o.only:
        print(f"{k} ...", flush=True)
        J[k] = util.clean(CHECKS[k](OUT, o.workers))
        f.write_text(json.dumps(J, indent=1), encoding="utf-8")
    (OUT / "further_checks.md").write_text("# Further checks\n\n" + "\n".join(f"## {k}\n\n```json\n{json.dumps(J[k], indent=1)}\n```\n" for k in CHECKS if k in J), encoding="utf-8")
    print(f"written: {f}")


if __name__ == "__main__":
    main()
