"""
The two questions of the validation, for any method, against the crews on the same encounters:
    safe passage           closest distance to any ship (replay) and of the conflict pairs (multi-ship world)
    behaviour like a crew  steps made inside the band as points (course offset of the new command, TCPA at the step);
                           energy distance (Szekely & Rizzo 2013) between the points of the method and of the crews,
                           axes divided by the crews' interquartile range; split-half reference = two halves of the crews' points
and one reading of every command: is it compliant towards the limiting ship at the moment it is given (taken()).
Every share and the energy distance come with a 95 % interval from drawing the validation days again (compare()).
"""
import json
import pickle

import numpy as np
import pandas as pd

from tern.core import plane as ap
from tern.config import BAND, CLOSED, DELTA, DU_MIN, MAIN, NM, OUT, TURN_MIN
from tern.util import quant, read

KEY = ["date", "enc"]
NAMED = ("HEADON", "CROSS_GIVEWAY", "CROSS_STANDON")       # types of encounter in which a rule names the side (Rules 14, 15, 17 c)


def runs():
    """Replay runs of the crews, the agent versions and, if they have run, the versions of the ablation study and the other methods."""
    R = read("replay")
    if (OUT / "abl_replay.parquet").exists():
        A = read("abl_replay")
        R = pd.concat([R, A[(A["who"] != "crew") & ~A["who"].isin(R["who"].unique())]], ignore_index=True)
    if (OUT / "base_replay.parquet").exists():
        B = read("base_replay")
        R = pd.concat([R, B[B["error"] == ""] if "error" in B else B], ignore_index=True)
    R["mr"] = R["min_rng"] / NM
    return R


# ------------------------------------------------------------------ do the runs belong to the test set?
RUN_FILES = dict(replay="replay", abl_replay="replay", base_replay="replay",       # file -> world of its runs
                 multi="multi", abl_multi="multi", base_multi="multi")
STAGE_OF = dict(replay="validate", multi="validate", base_replay="compare", base_multi="compare",
                abl_replay="ablation", abl_multi="ablation")                                             # file -> the stage that writes it


def off_test_set(E, files=None, who=None, gaps=True):
    """Do the runs in the result files belong to the test set E (agent.test_set()[0])? The test set follows from the settings
    (fit_end, n_none, the band), the data folder and the tables of stage process. A file written under other settings, or by a
    version of the code with another test set, holds runs of other encounters; numbers made from such a file and from a new one
    would describe different encounters.
    Returns one entry per file and version or method (column 'who') with a problem:
        outside   encounters with runs in the file that are not in the test set
        missing   encounters of the test set without a run; reported if more than 2 % are missing and gaps is set (a few runs can
                  be missing by themselves: a ship without a state at the start of the window)
    Replay files hold all groups of the test set, multi-ship files the groups A and Nin.
    files, who: only these files / these names in column 'who'."""
    key = lambda X: set(zip(X["date"].astype(str), X["enc"].astype(int)))
    keys = dict(replay=key(E), multi=key(E[E["group"].isin(CLOSED)]))
    days_now, out = set(E["date"].astype(str)), []
    for name, world in RUN_FILES.items():
        if (files is not None and name not in files) or not (OUT / f"{name}.parquet").exists():
            continue
        X = read(name, columns=["date", "enc", "who", "group"]).drop_duplicates(["date", "enc", "who"])
        for w, g in X.groupby("who"):
            if who is not None and w not in who:
                continue
            have = key(g)
            outside, missing = len(have - keys[world]), len(keys[world] - have)
            if outside or (gaps and missing > 0.02 * len(keys[world])):
                off = g[[k not in keys[world] for k in zip(g["date"].astype(str), g["enc"].astype(int))]]      # what kind of encounters are outside: whole days, or one group
                days = sorted(set(off["date"].astype(str)) - days_now)
                out.append(dict(file=name, stage=STAGE_OF[name], who=w, world=world, encounters=len(have), outside=outside, missing=missing, test_set=len(keys[world]),
                                by_group=off["group"].value_counts().to_dict(), days_off=len(days), day_first=days[0] if days else None, day_last=days[-1] if days else None,
                                days_file=int(g["date"].nunique())))
    return out


def off_text(problems, run="NAME"):
    """The entries of off_test_set() as lines for the log, with what to do."""
    if not problems:
        return ["   every run in the result files belongs to the present test set"]
    L = ["   runs that do not fit the present test set (encounters: with runs / not in the test set / of the test set without a run / in the test set):"]
    for f in dict.fromkeys(p["file"] for p in problems):
        P = [p for p in problems if p["file"] == f]
        same = len({(p["encounters"], p["outside"], p["missing"]) for p in P}) == 1
        for p in (P[:1] if same else P):
            names = ", ".join(q["who"] for q in P) if same else p["who"]
            L.append(f"      {f + '.parquet':<22} {p['encounters']:>5} / {p['outside']:>5} / {p['missing']:>5} / {p['test_set']:>5}   {names}")
            if p["outside"]:
                L.append(f"      {'':<22} not in the test set, by group: {p['by_group']}; the file has runs on {p['days_file']} days"
                         + (f", {p['days_off']} of them are not days of the test set now ({p['day_first']} to {p['day_last']})" if p["days_off"] else ", all of them days of the test set"))
    stages = [s for s in ("validate", "compare", "ablation") if any(p["stage"] == s for p in problems)]
    L.append(f"   the files of stage {', '.join(stages)} were made on another test set than the one the present settings give.")
    L.append(f"   make them again for this test set: tern evaluate --run {run} --repair (and tern experiments --run {run} --repair).")
    return L


def must_fit(E, files, who, what, shared=True):
    """Stop if runs that are about to be kept, or read for a summary, do not belong to the test set E (off_test_set).
    shared=False: the rows 'crew' and 'none' of the ablation files are not looked at (a summary reads them from the files of stage
    validate)."""
    bad = [p for p in off_test_set(E, files=files, who=who) if shared or not (p["file"].startswith("abl_") and p["who"] in ("crew", "none"))]
    if bad:
        from tern import config
        raise SystemExit("\n".join([f"{what}: the result files do not fit the present test set."] + off_text(bad, config.RUN)
                                   + ["   If the present settings are the right ones, --repair makes these runs again (and only these)."]))


def keep_fit(E, files, who, what, log=None):
    """For a step that keeps runs it finds in its files: the names among `who` whose runs belong to the test set E.
    Without --repair, runs that do not belong stop the command (must_fit). With --repair their names are left out, so the step
    makes them again."""
    from tern.util import repairing
    bad = off_test_set(E, files=files, who=who)
    if bad and not repairing():
        must_fit(E, files, who, what)
    off = {p["who"] for p in bad}
    if off and log is not None:
        log.info(f"   --repair: the runs of {sorted(off)} in {', '.join(f + '.parquet' for f in dict.fromkeys(p['file'] for p in bad))} do not belong to the present test set: they are made again")
    return set(who) - off


def crew_points(R, dates=False):
    """Actions of the crews inside the window of the run, read in the replayed world as agent.world_point reads the actions of a
    method: (new course offset, time until the ship that limits the predicted plane is closest on its recorded track, that
    distance, new speed ratio). An action is a change of 5 deg or more, or of DU_MIN in speed ratio, that does not lead back to
    the plan; it is kept if that distance is below the band (the conflict is real). With dates: also the day of every point."""
    S, C, H = read("steps", columns=KEY + ["k", "acted", "ev_i"]), read("changes"), read("hind")
    X = S[S["acted"] == 1].merge(C[KEY + ["i", "turn", "dpsi", "dp0", "u", "du", "gain_j"]].rename(columns={"i": "ev_i"}), on=KEY + ["ev_i"])
    X = X.merge(H, on=KEY + ["k"], how="left").merge(R.loc[R["who"] == "crew", KEY], on=KEY)
    X = X.merge(read("encounters", columns=KEY + ["k_start", "k_end"]), on=KEY)
    X = X[(X["k"] >= X["k_start"]) & (X["k"] <= X["k_end"])]                        # the window the runs of the methods cover
    X = X[((X["turn"].abs() >= TURN_MIN - 1e-9) | (X["du"].abs() >= DU_MIN - 1e-9)) & (X["dpsi"].abs() > X["dp0"].abs() - 1)]
    P = np.c_[X["dpsi"], X["tau_hj"] / 60, X["m_hj"] / NM, X["u"]]
    ok = np.isfinite(P).all(axis=1) & (P[:, 2] < BAND)
    return (P[ok], X["date"].to_numpy()[ok]) if dates else P[ok]


def points(R, who, dates=False):
    """Actions of one method in real conflicts, same four values as crew_points (agent.world_point wrote them into 'evs')."""
    G = R.loc[(R["who"] == who) & R["evs"].notna(), ["date", "evs"]]
    P = [(c, tm, mn, u, d) for d, evs in zip(G["date"], G["evs"]) for k, c, tm, mn, dev, u in json.loads(evs)]
    day = np.array([p[4] for p in P], dtype=object)
    P = np.array([p[:4] for p in P], float).reshape(-1, 4)
    ok = np.isfinite(P).all(axis=1) & (P[:, 2] < BAND)
    return (P[ok], day[ok]) if dates else P[ok]


def taken(R, who):
    """Every command of one method in the groups A and Nin, as the plane read it when it was given: date, type of encounter towards
    the limiting ship, reading ('level, compliant', ... of plane.take; 'net'; 'check, ...'), compliant towards that ship
    (plane.comply_row), at the last moment (emergency check). For the crews: their opening turns on the same encounters (rows.pkl of stage process)."""
    cols = ["date", "role", "how", "ok", "late"]
    if who == "crew" and (OUT / "crew_ck_commands.csv").exists():
        # The crews' commands counted as the methods' commands are counted (experiments/crew_directional.py): every rebuilt set-point change in
        # the run window that changes the course by TURN_MIN or the speed ratio by DU_MIN and moves further from the plan, read
        # towards the limiting ship (plane.comply_cmd on its passing class under the crew's new command). Without that file:
        # the crews' effective avoidance turns (y_t = 1), as in the first draft.
        X = pd.read_csv(OUT / "crew_ck_commands.csv")
        X = X.merge(R.loc[(R["who"] == "crew") & R["group"].isin(["A", "Nin"]), KEY], on=KEY)
        return pd.DataFrame(dict(date=X["date"].to_numpy(), role=X["role"].fillna("").to_numpy(), how="crew",
                                 ok=X["ok"].astype(bool).to_numpy(), late=False), columns=cols)
    if who == "crew":
        if not (OUT / "rows.pkl").exists():
            return pd.DataFrame(columns=cols)
        T = read("turns")
        X = T[T["opens"]].merge(R.loc[(R["who"] == "crew") & R["group"].isin(["A", "Nin"]), KEY], on=KEY)
        X = X.merge(pickle.load(open(OUT / "rows.pkl", "rb"))[KEY + ["i", "sj_row"]], on=KEY + ["i"])
        z = len(DELTA) // 2
        ok = [bool(ap.comply_row(r.role, np.asarray(r.sj_row))[z + int(np.clip(round(r.turn), -z, z))]) for r in X.itertuples()]
        return pd.DataFrame(dict(date=X["date"].to_numpy(), role=X["role"].to_numpy(), how="crew", ok=np.array(ok, bool), late=False), columns=cols)
    if "taken" not in R:
        return pd.DataFrame(columns=cols)
    G = R.loc[(R["who"] == who) & R["group"].isin(["A", "Nin"]) & R["taken"].notna(), ["date", "taken"]]
    return pd.DataFrame([(d, role, how, bool(ok), late == 1) for d, t in zip(G["date"], G["taken"]) for role, how, ok, late in json.loads(t)], columns=cols)


def ways(R):
    """Passing class of every replay run towards the limiting ship of its encounter, next to the crew's.
    Passing class = sign of the winding angle (agent.around): which way the two ships went around each other.
    Limiting ship = the conflict ship that comes closest if the own ship keeps its plan.
    One row per run: same = the class of the crew; flip = not the class the kept plan leads to; role = COLREGs role of the own ship
    towards the limiting ship (from the record of the encounter); left = the bearing of the other ship turned anticlockwise
    (winding angle < 0): the ships passed port to port, the own ship did not cross ahead of a ship on its starboard side;
    turn = side of the first change of course away from the plan (+1 starboard, -1 port, 0 none).
    None for runs made before these columns existed."""
    if "wind" not in R or "wind_plan" not in R:
        return None
    lim = {}
    for r in R[R["who"] == "crew"].itertuples():
        if not (isinstance(r.wind_plan, str) and isinstance(r.wind, str)):
            continue
        wp, wc = json.loads(r.wind_plan), json.loads(r.wind)
        m = min((m for m in wp if m in wc), key=lambda m: wp[m][1], default=None)
        if m is not None:
            lim[(r.date, r.enc)] = (m, wc[m][0] >= 0, wp[m][0] >= 0, json.loads(getattr(r, "roles", None) or "{}").get(m, "") if isinstance(getattr(r, "roles", None), str) else "")
    rows = []
    for r in R[R["wind"].notna()].itertuples():
        m, hc, hp, role = lim.get((r.date, r.enc), (None, None, None, ""))
        w = json.loads(r.wind).get(m) if m is not None and isinstance(r.wind, str) else None
        if w is not None:
            t = getattr(r, "turn_first", np.nan)
            rows.append((r.date, r.enc, r.group, r.who, r.draw, (w[0] >= 0) == hc, (w[0] >= 0) != hp, role, w[0] < 0, int(t) if np.isfinite(t) else int(r.side_first)))
    return pd.DataFrame(rows, columns=KEY + ["group", "who", "draw", "same", "flip", "role", "left", "turn"])


RULES = (("rule14", "HEADON", "head-on: passed port to port (Rule 14)"), ("rule15", "CROSS_GIVEWAY", "crossing, give-way: did not cross ahead (Rule 15)"),
         ("rule17", "CROSS_STANDON", "crossing, stand-on, own ship turned: not to port (Rule 17 c)"))


def energy(A, B):
    d = lambda U, V: np.sqrt(((U[:, None, :] - V[None, :, :]) ** 2).sum(-1)).mean()
    return float(2 * d(A, B) - d(A, A) - d(B, B))


def day_sums(A, da, B, db, nd):
    """S[p, q] = sum of the distances between the points of A made on day p and the points of B made on day q (da, db = day numbers).
    With these sums the energy distance of any re-weighting of the days costs one small matrix product."""
    Za, Zb, S = np.eye(nd)[da], np.eye(nd)[db], np.zeros((nd, nd))
    for i in range(0, len(A), 256):
        S += Za[i:i + 256].T @ (np.sqrt(((A[i:i + 256, None, :] - B[None, :, :]) ** 2).sum(-1)) @ Zb)
    return S


def energy_days(W, Sab, Saa, Sbb, na, nb):
    """Energy distance for every row of day weights W (one row of ones = all points as they are)."""
    q = lambda S: np.einsum("bi,ij,bj->b", W, S, W)
    wa, wb = W @ na, W @ nb
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * q(Sab) / (wa * wb) - q(Saa) / wa ** 2 - q(Sbb) / wb ** 2


def ci(v):
    v = v[np.isfinite(v)]
    return [float(x) for x in np.quantile(v, [.025, .975])] if len(v) else [np.nan, np.nan]


def conflict_pairs():
    """Pairs of agents that come below the band if nobody decides (world 0), with the crews' recorded distance."""
    P = read("multi_pairs")
    P0 = P.loc[P["world"] == "0", KEY + ["i", "j", "d", "d_rec"]].rename(columns={"d": "d0"})
    return P0[(P0["d0"] < BAND * NM) & np.isfinite(P0["d_rec"])]


def pairs_of(who, K0):
    for name in ("multi_pairs", "abl_pairs", "base_pairs"):                  # stage validate, the ablation study, stage compare
        if (OUT / f"{name}.parquet").exists() and (read(name, columns=["who"])["who"] == who).any():
            P = read(name)
            P = P[(P["who"] == who) & (P["world"] == "M")].drop(columns=["d_rec"], errors="ignore")
            return P.merge(K0, on=KEY + ["i", "j"])
    return None


def compare(names, n_boot=2000, pairs=()):
    """One row of numbers per method (and 'crew'); the arrays behind every number are kept for the figures.
    Uncertainty: the validation days are drawn again with replacement n_boot times (a day keeps all its encounters);
    'ci' = 2.5 % and 97.5 % of each number over the draws, 'vs_main' = the same for the difference to the main agent.
    pairs = (with, without, part): versions that differ in one choice; out['pairs'] holds the difference with - without."""
    from tern import agent                              # here, not at the top: the plots read this module without the agent
    must_fit(agent.test_set()[0], list(RUN_FILES), set(names) | {"none"}, "summary", shared=False)
    rng = np.random.default_rng(0)
    R, K0 = runs(), conflict_pairs()
    crew = R[R["who"] == "crew"].set_index(KEY)
    days = sorted(crew.index.get_level_values("date").unique())
    num = {d: i for i, d in enumerate(days)}
    nd = len(days)
    per_day = lambda dates, values: np.bincount([num[d] for d in dates], weights=np.asarray(values, float), minlength=nd)
    def rate(dates, hit):                                    # share of hits for every row of W
        with np.errstate(invalid="ignore", divide="ignore"):
            return (W @ per_day(dates, hit)) / (W @ per_day(dates, np.ones(len(hit))))
    Wy = ways(R)
    cp, cd = crew_points(R, dates=True)
    sc = np.array([np.subtract(*np.quantile(cp[:, 0], [.75, .25])), np.subtract(*np.quantile(cp[:, 1], [.75, .25]))])
    cs, cd = cp[:, :2] / sc, np.array([num[d] for d in cd])
    Scc, nc = day_sums(cs, cd, cs, cd, nd), np.bincount(cd, minlength=nd).astype(float)
    floor = [energy(cs[i[:len(cs) // 2]], cs[i[len(cs) // 2:]]) for i in (rng.permutation(len(cs)) for _ in range(200))]
    W = np.vstack([np.ones(nd), rng.multinomial(nd, np.full(nd, 1 / nd), size=n_boot)]).astype(float)       # row 0 = the days as they are
    out = dict(n_enc=len(crew), n_pairs=len(K0), groups=crew["group"].value_counts().to_dict(), scale=sc,
               floor_med=float(np.median(floor)), floor_q95=float(np.quantile(floor, .95)), boot=dict(draws=n_boot, unit="day", days=nd), rows={})
    boots = {}
    for who in names:
        G = R[R["who"] == who]
        if not len(G):
            continue
        A, act, r, bt = G[G["group"] == "A"], G[G["acted"] == 1], {}, {}
        if who == "crew":
            (P, pd_), K = (cp, cd), K0.assign(d=K0["d_rec"])
        else:
            P, pd_ = points(R, who, dates=True)
            pd_ = np.array([num[d] for d in pd_], int)
            K = K0.assign(d=K0["d0"]) if who == "keep" else pairs_of(who, K0)
            J = act.join(crew[["k_first"]], on=KEY, rsuffix="_c")
            dt = ((J["k_first"] - J["k_first_c"]) * 10 / 60)[J["k_first_c"] >= 0]              # min; positive = later than the crew
            r.update(dt=quant(dt), dt_all=np.sort(dt.to_numpy()))
        if K is not None and len(K):
            n_act = (K["acted_i"] + K["acted_j"]) if "acted_i" in K and who not in ("crew", "keep") else None
            r.update(pair=quant(K["d"] / NM, (.1, .25, .5)), pair_lt01=float((K["d"] < 0.1 * NM).mean()), pair_lt02=float((K["d"] < 0.2 * NM).mean()),
                     pair_all=np.sort(K["d"].to_numpy() / NM))
            bt.update(pair_lt01=rate(K["date"], K["d"] < 0.1 * NM), pair_lt02=rate(K["date"], K["d"] < 0.2 * NM))
            if n_act is not None:
                r["who_acts"] = [dict(n=int(a), share=len(x) / len(K), lt01=float((x["d"] < 0.1 * NM).mean())) for a, x in K.groupby(n_act)]
        r.update(runs=len(G), mrA=quant(A["mr"], (.1, .25, .5)), mrA_lt01=float((A["mr"] < 0.1).mean()), mrA_all=np.sort(A["mr"].to_numpy()),
                 act={g: float(G.loc[G["group"] == g, "acted"].mean()) for g in ("A", "Nin", "Nout")},
                 n_steps=float(act["n_steps"].mean()) if len(act) else np.nan, max_dev=quant(act["max_dev"]), max_dev_all=np.sort(act["max_dev"].to_numpy()),
                 pts=len(P), per_run=len(P) / len(G))
        bt["mrA_lt01"] = rate(A["date"], A["mr"] < 0.1)
        for g in ("A", "Nin"):
            x = G[G["group"] == g]
            bt["act_" + g] = rate(x["date"], x["acted"])
        if Wy is not None and "rot" in G and G["rot"].notna().any():
            for g in ("A", "Nin"):                           # manoeuvre economy: changes and summed turn per run, runs without action count as 0
                x = G[G["group"] == g]
                r.update({"n_" + g: float(x["n_steps"].mean()), "n95_" + g: float(x["n_steps"].quantile(.95)), "turn_" + g: float(x["rot"].mean()),
                          "pi_" + g: float((x["rot"] / x["path"].clip(lower=1e-6)).mean())})
                bt["n_" + g], bt["pi_" + g] = rate(x["date"], x["n_steps"]), rate(x["date"], x["rot"] / x["path"].clip(lower=1e-6))
                y = Wy[(Wy["who"] == who) & (Wy["group"] == g)]
                if len(y):                                   # passing class: mean over the runs, and encounters where at least one run has the crew's class
                    c = y.groupby(KEY)["same"].max().reset_index()
                    r.update({"way_" + g: float(y["same"].mean()), "cover_" + g: float(c["same"].mean()), "flip_" + g: float(y["flip"].mean()), "way_n_" + g: len(c)})
                    bt["way_" + g], bt["cover_" + g], bt["flip_" + g] = rate(y["date"], y["same"]), rate(c["date"], c["same"]), rate(y["date"], y["flip"])
            y = Wy[(Wy["who"] == who) & Wy["group"].isin(["A", "Nin"])]                  # compliance: what the rules say in words, counted as yes or no
            for key, role, _ in RULES:
                z = y[y["role"] == role]
                z = z[z["turn"] != 0] if key == "rule17" else z
                if len(z):
                    hit = (z["turn"] > 0) if key == "rule17" else z["left"]
                    r.update({key: float(hit.mean()), key + "_n": int(z.groupby(KEY).ngroups)})
                    bt[key] = rate(z["date"], hit)
            x = G[(G["group"] == "A") & (G["acted"] == 1)]
            t = x["turn_first"] if "turn_first" in x and x["turn_first"].notna().all() else x["side_first"]
            if (t != 0).any():
                r["first_stbd"], bt["first_stbd"] = float((t[t != 0] > 0).mean()), rate(x["date"][t != 0], t[t != 0] > 0)
            if "back" in x and len(x):                       # acting replay runs of group A with a return to the plan (Figure 15)
                r["back_A"], bt["back_A"] = float((x["back"] > 0).mean()), rate(x["date"], x["back"] > 0)
        Tk = taken(R, who)                                   # the commands themselves: compliant towards the limiting ship when they were given?
        if len(Tk):
            x = Tk[Tk["role"].isin(NAMED)]                   # only where a rule names the side
            r.update(cmd_n=len(Tk), cmd_how={k: float(v) for k, v in Tk["how"].value_counts(normalize=True).items()}, cmd_late=float(Tk["late"].mean()),
                     cmd_ok_role={q: [float(g["ok"].mean()), len(g)] for q, g in x.groupby("role")})
            if len(x):
                r.update(cmd_ok=float(x["ok"].mean()), cmd_ok_n=len(x))
                bt["cmd_ok"] = rate(x["date"], x["ok"])
        if "guard" in G and G["guard"].notna().any():        # runs in which the plane check set a step
            r["guard"] = float((G["guard"] > 0).mean())
            bt["guard"] = rate(G["date"], G["guard"] > 0)
        if len(P):
            keep = P[rng.choice(len(P), min(len(P), 1500), replace=False)]
            r.update(tcpa=quant(P[:, 1]), offset=quant(np.abs(P[:, 0])), stbd=float((P[:, 0] > 0).mean()), late=float((P[:, 1] < 6).mean()),
                     u_off=float((np.abs(P[:, 3] - 1) >= DU_MIN - 1e-9).mean()), points=np.round(keep, 3), energy=None)
            if who != "crew" and len(P) >= 20:               # all points of the method against all points of the crews
                ps = P[:, :2] / sc
                bt["energy"] = energy_days(W, day_sums(cs, cd, ps, pd_, nd), Scc, day_sums(ps, pd_, ps, pd_, nd), nc, np.bincount(pd_, minlength=nd).astype(float))
                r["energy"] = float(bt["energy"][0])
        r["ci"] = {k: ci(v[1:]) for k, v in bt.items()}
        boots[who] = bt
        out["rows"][who] = r
    for who, bt in boots.items():                            # difference to the main agent, on the same draws of days
        if who not in ("crew", MAIN) and MAIN in boots:
            out["rows"][who]["vs_main"] = {k: ci((v - boots[MAIN][k])[1:]) for k, v in bt.items() if k in boots[MAIN] and k != "guard"}
    out["pairs"] = [dict(a=a, b=b, part=part, diff={k: float(boots[a][k][0] - boots[b][k][0]) for k in boots[a] if k in boots[b] and k != "guard"},
                         ci={k: ci((boots[a][k] - boots[b][k])[1:]) for k in boots[a] if k in boots[b] and k != "guard"})
                    for a, b, part in pairs if a in boots and b in boots]
    return out


def show(out, log):
    unit = lambda k: 1 if k == "energy" or k[:2] in ("n_", "pi") else 100          # shares are shown in percent
    pc = lambda r, k: f"{100 * r[k]:.1f} [{100 * r['ci'][k][0]:.1f}, {100 * r['ci'][k][1]:.1f}]" if k in r and k in r.get("ci", {}) else "-"
    log.info(f"   {out['n_enc']} encounters {out['groups']}, {out['n_pairs']} conflict pairs; split-half reference of the energy distance (two random halves of the crews): median {out['floor_med']:.3f}, 95 % {out['floor_q95']:.3f}")
    log.info(f"   95 % intervals in brackets: {out['boot']['draws']} draws of the {out['boot']['days']} validation days")
    log.info("   method   | replay A < 0.1 n mile (%) | pairs < 0.1 (%) | pairs < 0.2 (%) | acts A/Nin/Nout | first step - crew (min) | energy | plane check (% of runs)")
    for w, r in out["rows"].items():
        dt = " / ".join(f"{x:.1f}" for x in r["dt"]) if "dt" in r else "-"
        en = "-" if r.get("energy") is None else f"{r['energy']:.3f} [{r['ci']['energy'][0]:.3f}, {r['ci']['energy'][1]:.3f}]"
        gd = f"{100 * r['guard']:.1f}" if "guard" in r else "-"
        log.info(f"   {w:<8} | {pc(r, 'mrA_lt01')} | {pc(r, 'pair_lt01')} | {pc(r, 'pair_lt02')} | {r['act']['A']:.2f} / {r['act']['Nin']:.2f} / {r['act']['Nout']:.2f} | {dt} | {en} | {gd}")
    if any("way_A" in r for r in out["rows"].values()):
        log.info("   likeness in three questions (group A = the crew turned inside the band; Nin = in the band, the crew changed nothing):")
        log.info("   method   | same passing class as the crew, A (%) | at least one run, A (%) | leaves the class of the plan, A (%) | same class, Nin (%) |"
                 " changes per run A: mean, 95th pct | turn per n mile A (deg) | Nin (deg)")
        for w, r in out["rows"].items():
            if "way_A" in r:
                pi = lambda g: f"{r['pi_' + g]:.2f} [{r['ci']['pi_' + g][0]:.2f}, {r['ci']['pi_' + g][1]:.2f}]"
                log.info(f"   {w:<8} | {pc(r, 'way_A')} | {pc(r, 'cover_A')} | {pc(r, 'flip_A')} | {pc(r, 'way_Nin')} | {r['n_A']:.2f}, {r['n95_A']:.0f} | {pi('A')} | {pi('Nin')}")
        log.info("   compliance, groups A and Nin, towards the limiting ship (yes / no from the wording of the rules; no distance or time of our own):")
        log.info("   method   | " + " | ".join(f"{t} (%)" for _, _, t in RULES) + " | first turn to starboard, A (%)")
        for w, r in out["rows"].items():
            if "way_A" in r:
                log.info(f"   {w:<8} | " + " | ".join(f"{pc(r, k)} (n {r.get(k + '_n', 0)})" for k, _, _ in RULES) + f" | {pc(r, 'first_stbd')}")
    if any("cmd_ok" in r for r in out["rows"].values()):
        log.info("   the commands themselves, groups A and Nin: compliant towards the limiting ship when given (types of encounter in which a rule names the side);")
        log.info("   crews = their opening turns on the same encounters. method | compliant (%) (n commands) | by type | at the last moment (%) | reading of the plane (%)")
        for w, r in out["rows"].items():
            if "cmd_ok" in r:
                log.info(f"   {w:<8} | {pc(r, 'cmd_ok')} (n {r['cmd_ok_n']}) | " + ", ".join(f"{q} {100 * v:.0f} (n {n})" for q, (v, n) in r["cmd_ok_role"].items())
                         + f" | {100 * r['cmd_late']:.1f} | " + ", ".join(f"{k}: {100 * v:.1f}" for k, v in r["cmd_how"].items()))
    main = out["rows"].get(MAIN)
    if main:
        log.info(f"   difference to '{MAIN}' (95 % interval; an interval that excludes 0 is a difference beyond the day-to-day variation):")
        for w, r in out["rows"].items():
            if "vs_main" in r:
                log.info("   " + f"{w:<8} | " + " | ".join(f"{k} [{unit(k) * v[0]:+.3g}, {unit(k) * v[1]:+.3g}]" for k, v in r["vs_main"].items()))
