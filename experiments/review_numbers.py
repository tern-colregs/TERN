"""Counts of the paper that its main tables do not hold, from the result files of a run. No new simulation runs.

  1  fixed controlled-ship conflict pairs measured as Eq. (18): the 30 s grid with linear interpolation (scene_metrics/pairs.parquet),
     pairs whose Keep-plan closest distance is below 0.3 nmi and whose recorded (crew) distance exists
     -> results/<run>/scene_metrics/pairs_eq18.json (read by Figures 15b, 17a and 18 of the manuscript)
  2  the same own ships in replay and in the closed loop (the 1,888 encounters with at least two controlled ships)
  3  group A of the replay: TERN against the human mariners (median, < 0.2 nmi, lower-tail mean), closed loop against the record
  4  denominators: C_K, stand-on counts, conditional recovery in group A, first actions from the urgent check, same first step
  5  the 224 crossings ahead without action in GW: completed passages
  6  executed changes below 5 deg / 0.10 (Level 9 fine adjustments): command updates minus command changes
Usage: tern experiments --only review   (needs the step scene of 'tern evaluate')
Writes results/<run>/review_recheck.json and prints a report.
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NM, BAND, B = 1852.0, 0.3, 2000
import outcomes_by_role as RO                                   # noqa: E402

KEY = ["date", "enc", "a", "b"]
METHODS = ["crew", "agent", "agent_like", "net", "kvo", "zvo", "ism", "hbpvo", "hbpvo_pub", "keep", "act_now", "return_now", "agent_global",
           "sbmpc", "net_when", "no_rules", "net_s1", "net_s2", "when_const", "when_dcpa", "when_cum", "back_passed", "guard01"]


# ---------------------------------------------------------------- day-cluster bootstrap (the same draws for every quantity)
class Boot:
    """Draws of the test days. Every quantity draws all 70 test days (test_days()), also where some days hold no unit: the same draws as the
    summaries of scene_metrics. A day without a unit adds nothing to the sums of a draw."""
    def __init__(self, dates, n=B, seed=0):
        self.days = test_days()
        left = set(dates) - set(self.days)
        assert not left, f"dates outside the test days: {sorted(left)[:3]}"
        idx = np.random.default_rng(seed).integers(0, len(self.days), (n, len(self.days)))
        self.M = np.stack([np.bincount(r, minlength=len(self.days)) for r in idx]).astype(float)     # (n draws, days) multiplicities
        self.pos = {d: i for i, d in enumerate(self.days)}

    def sums(self, date, value):
        """per-day sums of value and of the number of units"""
        i = np.array([self.pos[d] for d in date])
        v = np.asarray(value, float)
        return np.bincount(i, weights=v, minlength=len(self.days)), np.bincount(i, minlength=len(self.days)).astype(float)

    def rate(self, date, value):
        s, n = self.sums(date, value)
        return s.sum() / n.sum(), (self.M @ s) / (self.M @ n)


def test_days(cache=[]):
    """The test days: every date of the replay runs of scene_metrics (70)."""
    if not cache:
        R = pd.read_parquet(OUT / "scene_metrics" / "runs.parquet", columns=["date", "mode"])
        cache.append(sorted(R.loc[R["mode"] == "replay", "date"].unique()))
    return cache[0]


def ci(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def per_unit(df, keys, col):
    """mean over the runs of every unit (pair or encounter): stochastic methods have five runs, the others one"""
    return df.groupby(keys, as_index=False)[col].mean()


# ---------------------------------------------------------------- 1 fixed pairs, Eq. (18)
def fixed_pairs():
    P = pd.read_parquet(OUT / "scene_metrics" / "pairs.parquet", columns=["date", "enc", "mode", "who", "draw", "a", "b", "ctrl", "d_m", "keep_m"])
    C = P[(P["mode"] == "closed") & P["ctrl"]]
    crew = C.loc[C["who"] == "crew", KEY + ["d_m"]]
    keep = C.loc[C["who"] == "keep", KEY + ["keep_m"]].drop_duplicates(KEY)
    F = crew[np.isfinite(crew["d_m"])][KEY].merge(keep, on=KEY)
    F = F[F["keep_m"] < BAND * NM][KEY].drop_duplicates()
    bt = Boot(F["date"])
    res = dict(rule="closed loop, both ships controlled, Keep-plan closest distance < 0.3 nmi on the 30 s grid with linear interpolation, "
                    "recorded distance exists; shares are means over pair runs (every pair weighs the same)",
               n_pairs=int(len(F)), n_enc=int(F[["date", "enc"]].drop_duplicates().shape[0]), methods={})
    draws = {}
    for w in METHODS:
        X = C[C["who"] == w].merge(F, on=KEY)
        if not len(X):
            continue
        X = X.assign(lt02=(X["d_m"] < 0.2 * NM).astype(float), lt01=(X["d_m"] < 0.1 * NM).astype(float))
        u2, u1 = per_unit(X, KEY, "lt02"), per_unit(X, KEY, "lt01")
        r2, b2 = bt.rate(u2["date"], u2["lt02"])
        r1, b1 = bt.rate(u1["date"], u1["lt01"])
        d = np.sort(X["d_m"].to_numpy() / NM)
        draws[w] = dict(lt02=b2, lt01=b1)
        res["methods"][w] = dict(runs=int(len(X)), n_lt02=int(X["lt02"].sum()), n_lt01=int(X["lt01"].sum()), lt02=float(r2), lt02_ci=ci(b2),
                                 lt01=float(r1), lt01_ci=ci(b1), median=float(np.median(d)), values=np.round(d, 5).tolist())
    for w, m in res["methods"].items():                       # TERN minus w, on the same draws of days
        if w != "agent":
            A = res["methods"]["agent"]
            m["vs_agent"] = {k: dict(diff=float(A[k] - m[k]), ci=ci(draws["agent"][k] - draws[w][k])) for k in ("lt02", "lt01")}
    (OUT / "scene_metrics" / "pairs_eq18.json").write_text(json.dumps(res), encoding="utf-8")
    return res


# ---------------------------------------------------------------- 2 the same own ships in replay and in the closed loop
def encounters_ego():
    """(date, enc, ego) of every encounter of the test days, from results/<run>/encounters.parquet."""
    E = pd.read_parquet(OUT / "encounters.parquet", columns=["date", "enc", "ego"])
    return E.assign(date=E["date"].astype(str), enc=E["enc"].astype(int), ego=E["ego"].astype(int)).drop_duplicates(["date", "enc"])


def same_own_ship():
    R = pd.read_parquet(OUT / "scene_metrics" / "runs.parquet", columns=["date", "enc", "mode", "who", "draw", "n_ctrl", "system_min_nm"])
    multi = R[(R["mode"] == "closed") & (R["n_ctrl"] >= 2)][["date", "enc"]].drop_duplicates()
    P = pd.read_parquet(OUT / "scene_metrics" / "pairs.parquet", columns=["date", "enc", "mode", "who", "draw", "a", "b", "d_m"])
    own = encounters_ego().rename(columns={"ego": "own"})          # the own ship of every encounter, from the encounter tables (not from the pairs:
                                                                    # an encounter without a pair within 1 nmi in replay would have none)
    miss = multi.merge(own, on=["date", "enc"], how="left")["own"].isna().sum()
    assert miss == 0, f"{miss} encounters without own ship"
    out, bt, vals = {}, Boot(multi["date"]), {}
    for w in ("agent", "net"):
        rp = R[(R["mode"] == "replay") & (R["who"] == w)].merge(multi, on=["date", "enc"])
        rp = rp.assign(x=(rp["system_min_nm"] < 0.2).astype(float))
        cl = P[(P["mode"] == "closed") & (P["who"] == w)].merge(own, on=["date", "enc"])
        cl = cl[(cl["a"] == cl["own"]) | (cl["b"] == cl["own"])].groupby(["date", "enc", "draw"])["d_m"].min().reset_index()   # every pair of the own ship
                                                                    # (it can be a or b); pairs of 1 nmi and more are not stored
        runs = R[(R["mode"] == "closed") & (R["who"] == w)][["date", "enc", "draw"]].merge(multi, on=["date", "enc"])
        cl = runs.merge(cl, on=["date", "enc", "draw"], how="left")
        cl = cl.assign(x=(cl["d_m"].fillna(np.inf) < 0.2 * NM).astype(float))
        e_r, e_c = per_unit(rp, ["date", "enc"], "x"), per_unit(cl, ["date", "enc"], "x")
        e = e_r.merge(e_c, on=["date", "enc"], suffixes=("_r", "_c"))
        vals[w] = e
    E = vals["agent"].merge(vals["net"], on=["date", "enc"], suffixes=("_a", "_n"))
    rows = {}
    for lab, col in (("replay, TERN", "x_r_a"), ("closed, TERN", "x_c_a"), ("replay, Network", "x_r_n"), ("closed, Network", "x_c_n")):
        r, b = bt.rate(E["date"], E[col]); rows[lab] = (r, b)
    dr = rows["replay, TERN"][1] - rows["replay, Network"][1]
    dc = rows["closed, TERN"][1] - rows["closed, Network"][1]
    out = dict(encounters=int(len(E)), **{k: float(v[0]) for k, v in rows.items()},
               diff_replay=float(rows["replay, TERN"][0] - rows["replay, Network"][0]), diff_replay_ci=ci(dr),
               diff_closed=float(rows["closed, TERN"][0] - rows["closed, Network"][0]), diff_closed_ci=ci(dc),
               closed_minus_replay=float((rows["closed, TERN"][0] - rows["closed, Network"][0]) - (rows["replay, TERN"][0] - rows["replay, Network"][0])),
               closed_minus_replay_ci=ci(dc - dr))
    S = json.loads((OUT / "scene_metrics" / "summary.json").read_text(encoding="utf-8"))["sets"]
    c2 = S["closed2"]["methods"]
    out["closed2_full_scene_lt02"] = dict(agent=c2["agent"]["below_0.2"]["v"], net=c2["net"]["below_0.2"]["v"], n_enc=S["closed2"]["encounters"])
    return out


# ---------------------------------------------------------------- 3 group A against the record, closed loop against the record
def against_record():
    S = json.loads((OUT / "scene_metrics" / "summary.json").read_text(encoding="utf-8"))["sets"]
    out = {}
    for s in ("replay_A", "closed"):
        m, d = S[s]["methods"], S[s]["diff"]["crew"]
        out[s] = {k: dict(tern=m["agent"][k]["v"], crew=m["crew"][k]["v"], diff=d[k]["v"], ci=[d[k]["lo"], d[k]["hi"]])
                  for k in ("system_min_median", "below_0.1", "below_0.2", "system_min_tail10") if k in d}
    return out


# ---------------------------------------------------------------- 4 denominators
def denominators():
    C = json.loads((OUT / "compare.json").read_text(encoding="utf-8"))["rows"]
    ck = json.loads((OUT / "crew_ck.json").read_text(encoding="utf-8"))
    ck = json.loads(ck["methods_rule"].replace("'", '"')) if isinstance(ck["methods_rule"], str) else ck["methods_rule"]
    out = dict(C_K={"crew": [round(ck["ck"] * ck["n"]), ck["n"]]})
    for w in ("agent", "net"):
        if "cmd_ok" in C[w]:                                  # (absent only when the method gave no command where a rule names the side)
            out["C_K"][w] = [round(C[w]["cmd_ok"] * C[w]["cmd_ok_n"]), C[w]["cmd_ok_n"]]
    R = pd.read_parquet(OUT / "replay.parquet")
    A = pd.read_parquet(OUT / "abl_replay.parquet")
    R = pd.concat([R, A[(A["who"] != "crew") & ~A["who"].isin(R["who"].unique())]], ignore_index=True)
    rec = {}
    for w in ("agent", "return_now", "act_now", "agent_like"):
        x = R[(R["who"] == w) & (R["group"] == "A")]
        act = x[x["acted"] == 1]
        rec[w] = dict(returned=int((act["back"] > 0).sum()), acted=int(len(act)), all_runs=int(len(x)),
                      conditional=float((act["back"] > 0).mean()), of_all_runs=float((x["back"] > 0).sum() / len(x)))
    out["recovery_A"] = rec
    x = R[R["who"] == "agent"]                                # first counted command from the urgent check
    late = []
    for g, tk in zip(x["group"], x["taken"]):
        t = json.loads(tk) if isinstance(tk, str) else []
        if t:
            late.append((g, int(t[0][3] == 1)))
    L = pd.DataFrame(late, columns=["group", "late"])
    out["first_from_urgent"] = dict(runs_with_command=int(len(L)), urgent=int(L["late"].sum()), by_group=L.groupby("group")["late"].sum().astype(int).to_dict())
    same = {}
    for w in ("return_now", "agent_like"):
        a, b = (R.loc[R["who"] == v, ["date", "enc", "draw", "acted", "k_first"]] for v in ("agent", w))
        m = a.merge(b, on=["date", "enc", "draw"], suffixes=("_a", "_b"))
        both = (m["acted_a"] == 1) & (m["acted_b"] == 1)
        same[w] = dict(paired=int(len(m)), both_acted_same_step=int((both & (m["k_first_a"] == m["k_first_b"])).sum()),
                       neither_acted=int(((m["acted_a"] == 0) & (m["acted_b"] == 0)).sum()))
    out["same_first"] = same
    Rr = RO.load_runs(OUT)                                    # stand-on: maintain and first turn to port, with counts
    X = RO.run_rows(Rr, RO.reference(Rr), RO.crew_changes(OUT, Rr, 5.0, 0.1), 5.0)
    so = X[X["role"] == "CROSS_STANDON"]
    out["stand_on"] = {w: dict(runs=int(len(g)), maintain=int(g["keep"].sum()), turned=int(g["turned"].sum()), first_port=int(g["first_port"].sum()))
                       for w, g in so.groupby("who") if w in ("crew", "agent", "net")}
    return out


# ---------------------------------------------------------------- 5 GW crossings ahead without action
def gw_crossings():
    Rr = RO.load_runs(OUT)
    ref = RO.reference(Rr)
    P = pd.read_parquet(OUT / "scene_metrics" / "pairs.parquet", columns=["date", "enc", "mode", "who", "draw", "a", "b", "completed"])
    P = P[(P["mode"] == "replay") & (P["who"] == "agent")]
    rows = []
    for r in Rr[Rr["who"] == "agent"].itertuples():
        key = (r.date, int(r.enc))
        if key not in ref or not isinstance(r.wind, str):
            continue
        m, role, _ = ref[key]
        w = json.loads(r.wind).get(m)
        if role != "CROSS_GIVEWAY" or w is None or w[0] < 0 or int(r.acted) == 1:
            continue
        rows.append(dict(date=r.date, enc=int(r.enc), draw=int(r.draw), b=int(m)))
    X = pd.DataFrame(rows, columns=["date", "enc", "draw", "b"])                 # (no row in a small test run)
    X = X.merge(P, on=["date", "enc", "draw", "b"], how="left")
    return dict(crossings_without_action=int(len(X)), encounters=int(X[["date", "enc"]].drop_duplicates().shape[0]),
                completed=int((X["completed"] == True).sum()), not_completed=int((X["completed"] == False).sum()),  # noqa: E712
                no_pair_row=int(X["completed"].isna().sum()))


# ---------------------------------------------------------------- 6 Level 9 fine adjustments
def fine_adjustments():
    S = json.loads((OUT / "scene_metrics" / "summary.json").read_text(encoding="utf-8"))["sets"]
    return {s: dict(commands=S[s]["methods"]["agent"]["commands_per_ship"]["v"], updates=S[s]["methods"]["agent"]["updates_per_ship"]["v"],
                    updates_minus_commands=S[s]["methods"]["agent"]["updates_per_ship"]["v"] - S[s]["methods"]["agent"]["commands_per_ship"]["v"])
            for s in ("replay", "closed")}


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    res = dict(fixed_pairs=fixed_pairs())
    res.update(same_own_ship=same_own_ship(), against_record=against_record(), denominators=denominators(), gw_crossings=gw_crossings(),
               fine_adjustments=fine_adjustments())
    fp = res["fixed_pairs"]
    small = {k: v for k, v in fp.items() if k != "methods"}
    small["methods"] = {w: {k: v for k, v in m.items() if k != "values"} for w, m in fp["methods"].items()}
    rep = dict(res, fixed_pairs=small)
    (OUT / "review_recheck.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    pc = lambda v: f"{100 * v:.2f}"
    print(f"1 fixed pairs (Eq. 18): {fp['n_pairs']} pairs in {fp['n_enc']} encounters")
    for w in ("agent", "net", "crew", "keep", "agent_like", "act_now", "return_now"):
        m = fp["methods"].get(w)
        if m:
            vs = m.get("vs_agent", {}).get("lt02")
            print(f"   {w:<11} < 0.2: {m['n_lt02']}/{m['runs']} = {pc(m['lt02'])} %   < 0.1: {m['n_lt01']}   median {m['median']:.3f}"
                  + (f"   TERN - {w}: {100 * vs['diff']:+.2f} pp [{100 * vs['ci'][0]:+.2f}, {100 * vs['ci'][1]:+.2f}]" if vs else ""))
    s = res["same_own_ship"]
    print(f"2 same own ships, {s['encounters']} encounters, < 0.2 nmi: replay TERN {pc(s['replay, TERN'])} / Network {pc(s['replay, Network'])} "
          f"(diff {100 * s['diff_replay']:+.2f} {[round(100 * x, 2) for x in s['diff_replay_ci']]}); closed TERN {pc(s['closed, TERN'])} / Network {pc(s['closed, Network'])} "
          f"(diff {100 * s['diff_closed']:+.2f} {[round(100 * x, 2) for x in s['diff_closed_ci']]}); closed minus replay {100 * s['closed_minus_replay']:+.2f} "
          f"{[round(100 * x, 2) for x in s['closed_minus_replay_ci']]};  full scene without single-ship encounters: {s['closed2_full_scene_lt02']}")
    for k, v in res["against_record"].items():
        print(f"3 {k}: " + "; ".join(f"{q}: TERN {x['tern']:.4f}, record {x['crew']:.4f}, diff {x['diff']:+.4f} [{x['ci'][0]:+.4f}, {x['ci'][1]:+.4f}]" for q, x in v.items()))
    print("4 denominators:", json.dumps(res["denominators"]))
    print("5 GW crossings ahead without action:", res["gw_crossings"])
    print("6 TERN updates minus commands per ship:", {k: round(v["updates_minus_commands"], 5) for k, v in res["fine_adjustments"].items()})


if __name__ == "__main__":
    main()
