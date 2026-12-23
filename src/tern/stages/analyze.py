"""
Stage 3 - what do the crews do?  Every design choice of the agent is checked here before it is used.

One step, 'analyze', runs the checks below on the tables of stage 2 and writes all results to analysis.json. Each check
is one function; the name of the function is the key in the file.

    data        sizes of the samples
    real        how much of the predicted band is a real conflict, and which of the two the crews' turns follow
    roles       rate of opening turns by the COLREGs role of the own ship
    episodes    what the crews' actions are made of (turn, speed), when they act, how often an episode ends with an action
    silent      close real conflicts by the kind of the other ship; those that passed without a detected action
    follow      the crews correct faster once they are away from the plan
    step_size   the turn of the crews against the turn needed to leave the band (standard step, not level set)
    mirror      does the crew's change open the DCPA, and would its mirror image have done so?
    persist     does the time already spent in the band raise the rate of action?            (no)
    late        are late turns larger?                                                       (no)
    order       feasible blocks of the course row, and what the passing order adds to the side of the turn   (nothing)
    dynamics    the response model of the own ship against the recorded turns and speed changes of the crews

    tern process --only analyze [--workers 2] [--force]
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from tern import config
from tern.config import BAND, BIG, DB, DT, DU_MIN, FIT_END, GAIN_MIN, GIVE, KN, NM, OUT, SHRINK, TB, TURN_MIN
from tern.core import plane as ap
from tern.agent import side_x
from tern.util import log, parallel, quant, read, write_json

TCPA_BINS, TCPA_LABELS = [0, 3, 6, 9, 12, 15, 20, 30.01], ["0-3", "3-6", "6-9", "9-12", "12-15", "15-20", "20-30"]
SMALL = ("fishing", "sailing", "pleasure")


def load():
    """Steps of 30 s with the crew's change (if any) and the hindsight distance; y = the crew makes an opening turn here."""
    S = read("steps").merge(read("changes")[["date", "enc", "i", "turn", "du", "gain_j"]].rename(columns={"i": "ev_i"}),
                            on=["date", "enc", "ev_i"], how="left").merge(read("hind"), on=["date", "enc", "k"], how="left")
    S = S.sort_values(["date", "enc", "k"]).reset_index(drop=True)
    S["y"] = ((S["acted"] == 1) & (S["turn"].abs() >= TURN_MIN) & (S["gain_j"] > GAIN_MIN)).astype(int)
    S["mn"], S["tm"] = (S["m"] / NM).fillna(9.0), (S["tau"] / 60).fillna(40.0)              # predicted plane
    S["hj"] = (S["m_hj"] / NM).fillna(9.0)                                                  # the same ship, where it really went
    S["hn"], S["ht"] = (S["m_h"] / NM).fillna(9.0), (S["tau_h"] / 60).fillna(40.0)          # any ship, where it really went
    S["rc"], S["fit"] = S["role"].map(GIVE).fillna(-1).astype(int), S["date"] <= FIT_END
    S["inb"] = ((S["mn"] < BAND) & (S["tm"] > 0)).astype(int)                               # origin in the predicted band
    g = S.groupby(["date", "enc"])
    new = (S["inb"] == 0) | (g["k"].diff().fillna(99) > 3) | (g["inb"].shift().fillna(0) == 0)
    S["run"] = new.cumsum()                                                                 # consecutive steps in the band
    S["run_n"] = S.groupby("run").cumcount() + 1
    return S


def rate(g, col="y"):
    """Per group: number of steps and opening turns per 100 steps."""
    t = g[col].agg(["size", "mean"])
    return [dict(bin=str(b), n=int(r["size"]), per100=float(r["mean"] * 100)) for b, r in t.iterrows()]


def data(S, w):
    T, E = read("turns"), read("episodes")
    return dict(steps=len(S), fit_steps=int(S["fit"].sum()), val_steps=int((~S["fit"]).sum()), encounters=S.groupby(["date", "enc"]).ngroups,
                opening_fit=int(S.loc[S["fit"], "y"].sum()), opening_band_fit=int((T["fit"] & T["opens"]).sum()),
                opening_band_val=int((~T["fit"] & T["opens"]).sum()), episodes_fit=int(E["fit"].sum()),
                background=float(S.loc[S["fit"] & (S["hj"] >= 0.5) & (S["hj"] < 1.0), "y"].mean()), base=float(S.loc[S["fit"], "y"].mean()))


def real(S, w):
    F, V = S[S["fit"]], S[~S["fit"]].copy()
    B = F[F["inb"] == 1]
    is_real = B["hj"] < BAND
    out = dict(n=len(B), share_real=float(is_real.mean()), per100_real=float(B.loc[is_real, "y"].mean() * 100),
               per100_not=float(B.loc[~is_real, "y"].mean() * 100))
    g = B.assign(real=is_real, tb=pd.cut(B["tm"], TCPA_BINS, right=False, labels=TCPA_LABELS)).groupby("tb", observed=True)
    out["by_tcpa"] = [dict(bin=str(b), n=len(x), real=float(x["real"].mean()), per100=float(x["y"].mean() * 100)) for b, x in g]
    hb = pd.cut(B["hj"], [0, .1, .3, .5, 1, 100], right=False, labels=["< 0.1", "0.1-0.3", "0.3-0.5", "0.5-1.0", ">= 1.0"])
    out["by_hind"] = [dict(r, share=r["n"] / len(B)) for r in rate(B.groupby(hb, observed=True))]
    base, ib = F["y"].mean(), (V["inb"] == 1).to_numpy()     # the same table on the prediction and on hindsight: AUC on the validation days
    out["auc"] = {}
    for name, (dc, tc) in (("predicted", ("mn", "tm")), ("hindsight", ("hn", "ht"))):
        key = lambda X: [np.digitize(X[dc], DB) - 1, np.digitize(X[tc], TB) - 1, X["rc"].to_numpy()]
        g = F.assign(y=F["y"]).groupby(key(F))["y"].agg(["sum", "size"])
        table = ((g["sum"] + SHRINK * base) / (g["size"] + SHRINK)).to_dict()
        p = np.array([table.get(k, base) for k in zip(*key(V))])
        out["auc"][name] = dict(all=float(roc_auc_score(V["y"], p)), band=float(roc_auc_score(V["y"][ib], p[ib])))
    return out


def roles(S, w):
    B = S[S["fit"] & (S["inb"] == 1) & (S["tm"] <= 30) & (S["role"] != "")]
    return sorted(rate(B.groupby("role")), key=lambda r: -r["per100"])


def episodes(S, w):
    E = read("episodes")
    F = E[E["fit"]]
    A, X = F[F["acted"] == 1], F[F["act"] == 1]
    kind = np.select([A["is_turn"] & A["is_speed"], A["is_turn"], A["is_speed"]], ["turn and speed", "turn only", "speed only"], "below the thresholds")
    out = dict(n=len(F), n_change=len(A), n_act=len(X),
               kinds=[dict(kind=k, n=len(x), turn=float(x["turn"].abs().median()), du=float(x["du"].median())) for k, x in A.groupby(kind)],
               du=quant(X["du"], (.05, .25, .5, .75, .95)), slower=float((X["du"] <= -DU_MIN).mean()), faster=float((X["du"] >= DU_MIN).mean()),
               tcpa_plan=quant(X.loc[~X["dev0"], "tm1"], (.1, .25, .5, .75, .9)), tcpa_follow=quant(X.loc[X["dev0"], "tm1"], (.1, .25, .5, .75, .9)))
    L = F[(F["n"] >= 6) | (F["act"] == 1)]                   # episodes of 3 min or more, or ending with an action
    out["acting"] = [dict(dev0=bool(d), c=int(c), big=int(b), n=len(x), share=float(x["act"].mean())) for (d, c, b), x in L.groupby(["dev0", "c", "big"])]
    out["actions"] = X[["tm1", "turn", "du", "c", "big", "dev0", "rc"]].round(3).to_dict("list")       # every crew action (figures)
    return out


def silent_day(args):
    """How close the ships of each run really passed (recorded tracks of both)."""
    day, X = args
    D, out = ap.Day(day), []
    for r in X.itertuples():
        s = D.store
        i0, i1 = s.contiguous_from(r.ego, r.k0)
        n, d = min(i1 - i0, ap.NP + 1), np.inf
        if n > 1:
            op = np.array([s.x[i0], s.y[i0]])
            for m, src, p, v, _ in D.targets(r.ego, r.k0, op):
                Xt, Yt = ap.future(D, m, src, r.k0, p, v, op)
                d = min(d, np.hypot(Xt[:n] - (s.x[i0:i0 + n] - op[0]), Yt[:n] - (s.y[i0:i0 + n] - op[1])).min())
        out.append((r.Index, d / NM if np.isfinite(d) else np.nan))
    return out


def silent(S, w):
    B = S[S["inb"] == 1]                                     # all days
    R = B.groupby("run").agg(date=("date", "first"), ego=("ego", "first"), k0=("k", "first"), n=("k", "size"), sev=("hj", "min"),
                             turn=("y", "max"), any=("acted", "max"), type_j=("type_j", lambda x: x.mode().iloc[0]))
    X = R[(R["sev"] < 0.1) & (R["n"] >= 6)].copy()           # 3 min or more, really below 0.1 n mile under the command in force
    res = dict(sum(parallel(silent_day, [(d, g) for d, g in X.groupby("date")], w, "silent"), []))
    X["passed"] = pd.Series(res)
    X["kind"] = np.select([X["type_j"].isin(BIG), X["type_j"].isin(SMALL)], ["large vessel", "small craft"], "other")
    return dict(n=len(X), kinds=[dict(kind=k, runs=len(x), opening_turn=float(x["turn"].mean()), no_change=float((x["any"] == 0).mean()),
                                      passed_q10=float(x["passed"].quantile(.1)), passed_med=float(x["passed"].median()),
                                      passed_lt01=float((x["passed"] < 0.1).mean())) for k, x in X.groupby("kind")])


def follow(S, w):
    F = S[S["fit"]].copy()
    F["since"] = (F["k"] - F.groupby(["date", "enc", "seg"])["k"].transform("min")) / 6            # minutes since the last change
    B = F[(F["inb"] == 1) & (F["hj"] < BAND)]
    D = B[B["dev"]]
    sb = pd.cut(D["since"], [0, 1, 2, 4, 6, 10, 60], right=False, labels=["0-1", "1-2", "2-4", "4-6", "6-10", "> 10"])
    r = {("away" if a else "plan"): x for a, x in zip(*[[False, True], rate(B.groupby("dev"))])}
    return dict(plan=r["plan"], away=r["away"], since=rate(D.groupby(sb, observed=True)))


def step_size(S, w):
    T = read("turns")
    T = T[T["fit"] & T["opens"]]
    b = pd.cut(T["req"].fillna(99), [0, 2, 4, 6, 8, 10, 15, 20, 60, 100], right=False,
               labels=["< 2", "2-4", "4-6", "6-8", "8-10", "10-15", "15-20", "20-60", "none within 60"])
    rows = [dict(bin=str(k), n=len(x), q25=float(x["aturn"].quantile(.25)), med=float(x["aturn"].median()), q75=float(x["aturn"].quantile(.75)),
                 leaves=float((x["D_act"] >= BAND).mean())) for k, x in T.groupby(b, observed=True)]
    return dict(rows=rows, q=quant(T["aturn"], (.1, .25, .5, .75, .9)), n=len(T), turns=T["aturn"].round(1).tolist(),
                req=T["req"].fillna(-1).round(1).tolist(), stbd=float(T["stbd"].mean()),
                places=T[["x_own", "y_own"]].round(0).dropna().to_numpy().tolist())


def mirror(S, w):
    C = read("changes")
    C = C[C["date"] <= FIT_END].sort_values(["date", "enc", "i"]).groupby(["date", "enc"]).first().reset_index()
    C = C[(C["turn"].abs() >= TURN_MIN) & C["m_old"].notna()]
    b = pd.cut(C["m_old"], [0, .1, .3, .5, .75, 1.0, 100], right=False, labels=["0-0.1", "0.1-0.3", "0.3-0.5", "0.5-0.75", "0.75-1.0", "> 1.0"])
    g = C.assign(crew=C["gain_j"] > GAIN_MIN, mirror=(C["d_mir"] / NM - C["m_old"]) > GAIN_MIN).groupby(b, observed=True)
    return [dict(bin=str(k), n=len(x), crew=float(x["crew"].mean()), mirror=float(x["mirror"].mean())) for k, x in g]


def persist(S, w):
    B = S[S["fit"] & (S["inb"] == 1)]
    pb = pd.cut(B["run_n"], [0, 2, 4, 8, 12, 20, 30, 1000], labels=["0.5-1", "1.5-2", "2.5-4", "4.5-6", "6.5-10", "10.5-15", "> 15"])
    return rate(B.groupby(pb, observed=True))


def late(S, w):
    T = read("turns")
    T = T[T["opens"]]                                        # all days
    tb = pd.cut(T["tau"], TCPA_BINS, labels=TCPA_LABELS)
    return [dict(bin=str(k), n=len(x), q25=float(x["aturn"].quantile(.25)), med=float(x["aturn"].median()), q75=float(x["aturn"].quantile(.75)),
                 need=float(x["req"].median()), leaves=float((x["D_act"] >= BAND).mean())) for k, x in T.groupby(tb, observed=True)]


def order(S, w):
    """A block = consecutive commands of the course row outside the band; inside a block no ship changes its passing side,
    so one block is one passing order of all ships."""
    R, T = pd.read_pickle(OUT / "rows.pkl"), read("turns")
    T = T[T["opens"]].merge(R[["date", "enc", "i", "m_row", "s_near", "t_near"]], on=["date", "enc", "i"])
    z, level, feats = len(config.DELTA) // 2, BAND * NM, []
    for r in T.itertuples():
        m = np.asarray(r.m_row, float)
        ok = np.diff(np.r_[False, m >= level, False].astype(int))
        blocks = list(zip(np.flatnonzero(ok == 1), np.flatnonzero(ok == -1) - 1))
        s = np.asarray(r.s_near)[np.asarray(r.t_near) > 0] if len(r.s_near) else np.zeros((0, 2 * z + 1), int)
        flips = lambda k: int(((s[:, k] != s[:, z]) & (s[:, k] != 0) & (s[:, z] != 0)).sum()) if len(s) else 0     # ships passed on another side
        f = dict(n_near=len(s), n_blocks=len(blocks))
        for side, cand in (("S", [b for b in blocks if b[0] > z]), ("P", [b for b in blocks if b[1] < z][::-1])):
            if cand:                                         # the nearest block on this side: turn to reach it, width, order changes
                a, b = cand[0]
                k = a if side == "S" else b
                f.update({"th" + side: abs(k - z), "w" + side: b - a + 1, "fl" + side: flips(k)})
            else:
                f.update({"th" + side: np.nan, "w" + side: 0, "fl" + side: np.nan})
        k, km = int(np.clip(z + round(r.turn), 0, 2 * z)), int(np.clip(z - round(r.turn), 0, 2 * z))
        feats.append(dict(f, fl_crew=flips(k), fl_mir=flips(km), in_block=bool(m[k] >= level)))
    T = pd.concat([T.reset_index(drop=True), pd.DataFrame(feats)], axis=1)
    out = dict(n=len(T), in_block=float(T["in_block"].mean()))
    g = T.groupby("n_near")["n_blocks"].agg(["size", "mean", "max"])
    out["blocks"] = [dict(ships=int(a), turns=int(r["size"]), mean=float(r["mean"]), max=int(r["max"])) for a, r in g[g["size"] >= 10].iterrows()]
    ng = np.where(T["n_near"] <= 1, "one ship", np.where(T["n_near"] == 2, "two ships", "three or more"))
    out["keep"] = [dict(ships=k, n=len(x), crew=float((x["fl_crew"] == 0).mean()), mirror=float((x["fl_mir"] == 0).mean())) for k, x in T.groupby(ng)]
    D = T.dropna(subset=["flS", "flP"])
    D = D[D["flS"] != D["flP"]]                              # the two sides differ in the number of order changes
    same = np.where(D["flS"] < D["flP"], D["thS"] <= D["thP"], D["thP"] <= D["thS"])              # ... and the side with fewer changes needs the smaller turn
    apart = D[~same]
    out["conflict"] = dict(n=len(D), same=float(same.mean()), n_apart=len(apart),
                           apart_keep=float(np.where(apart["flS"] < apart["flP"], apart["stbd"], ~apart["stbd"]).mean()) if len(apart) else None)
    x_th = np.clip(np.nan_to_num(T["thP"], nan=90) - np.nan_to_num(T["thS"], nan=90), -30, 30) / 10
    x_fl = np.nan_to_num(T["flP"], nan=2) - np.nan_to_num(T["flS"], nan=2)
    x_w = np.log1p(T["wS"]) - np.log1p(T["wP"])
    X1 = np.array([side_x(r) for r in T.to_dict("records")])
    f, y = T["fit"].to_numpy(), T["stbd"].to_numpy().astype(int)
    out["side"] = {}
    for name, X in (("turn needed", np.c_[x_th]), ("turn needed + order changes", np.c_[x_th, x_fl]), ("turn needed + order changes + block width", np.c_[x_th, x_fl, x_w]),
                    ("agent (turn needed, compliance, side kept)", X1), ("agent + order changes + block width", np.c_[X1, x_fl, x_w])):
        p = LogisticRegression(C=1.0).fit(X[f], y[f]).predict_proba(X[~f])[:, 1]
        out["side"][name] = dict(acc=float(((p >= 0.5) == y[~f]).mean()), logloss=float(log_loss(y[~f], np.clip(p, 0.02, 0.98))))
    out["side"]["always starboard"] = dict(acc=float(max(y[~f].mean(), 1 - y[~f].mean())) if y[f].mean() < 0.5 else float(y[~f].mean()))
    return out


# ---------------------------------------------------------------- response model against the record
T_GRID, K_GRID, D_GRID = [0.4, 0.8, 1.16, 1.6, 2.4, 3.2], [1.5, 2.5, 4.0, 6.0, 9.0], [0.0, 30.0, 60.0]
U_GRID = [0.4, 0.8, 1.6, 3.2, 6.4]
HORIZON = 30                                                 # track steps of 10 s: 5 min


def dynamics_day(args):
    """For every clear turn / speed change of a crew: error of the response model along the recorded 5 min, for a grid of its parameters."""
    day, C = args
    D, turn_err, speed_err = ap.Day(day), [], []
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    for r in C.itertuples():
        s = D.store
        i0, i1 = s.contiguous_from(r.ego, int(r.k_d))
        if i1 - i0 <= HORIZON:
            continue
        vx, vy = s.vx[i0:i0 + HORIZON + 1], s.vy[i0:i0 + HORIZON + 1]
        hd, sp = np.arctan2(vx, vy), np.hypot(vx, vy)
        if abs(r.turn) >= 10 and abs(r.du) < DU_MIN and sp[0] > 2.0:
            psi_new, psi_old, err = np.radians(r.psi_plan + r.dpsi), np.radians(r.psi_plan + r.dp0), []
            for tn in T_GRID:
                for kr in K_GRID:
                    for dl in D_GRID:
                        h, e = hd[0], 0.0
                        for n in range(1, HORIZON + 1):
                            for q in range(2):               # two sub-steps of 5 s
                                c = psi_old if ((n - 1) * DT + q * 5.0) < dl else psi_new
                                d = wrap(c - h)
                                h += np.sign(d) * min(abs(d) * (1 - np.exp(-5.0 / max(tn * r.L / sp[0], 1.0))), sp[0] / (kr * r.L) * 5.0)
                            e += abs(wrap(h - hd[n]))
                        err.append(np.degrees(e / HORIZON))
            turn_err.append(err)
        if abs(r.du) >= 0.1 and abs(r.turn) < TURN_MIN:
            U_new, err = r.u * r.U_plan_kn * KN, []
            for c in U_GRID:
                u = sp[0] + (U_new - sp[0]) * (1 - np.exp(-np.arange(HORIZON + 1) * DT / (c * r.L)))
                err.append(float(np.abs(u - sp).mean() / (r.U_plan_kn * KN)))
            speed_err.append(err)
    return turn_err, speed_err


def dynamics(S, w):
    C = read("changes").merge(read("encounters")[["date", "enc", "psi_plan", "U_plan_kn"]], on=["date", "enc"])
    te, se = [], []
    for a, b in parallel(dynamics_day, [(d, g) for d, g in C.groupby("date")], w, "dynamics"):
        te += a
        se += b
    te, se = np.array(te), np.array(se)
    grid = [(t, k, d) for t in T_GRID for k in K_GRID for d in D_GRID]
    med = np.median(te, axis=0)
    best = int(med.argmin())
    used = grid.index((config.T_HEAD, config.K_RATE, config.DELAY))
    smed = np.median(se, axis=0)
    return dict(n_turns=len(te), grid=dict(T_HEAD=T_GRID, K_RATE=K_GRID, DELAY=D_GRID), error_deg=med.reshape(len(T_GRID), len(K_GRID), len(D_GRID)),
                best=dict(T_HEAD=grid[best][0], K_RATE=grid[best][1], DELAY=grid[best][2], error_deg=float(med[best])),
                used=dict(T_HEAD=config.T_HEAD, K_RATE=config.K_RATE, DELAY=config.DELAY, error_deg=float(med[used])),
                n_speed=len(se), speed=dict(grid=U_GRID, error=smed, best=U_GRID[int(smed.argmin())], used=config.T_SPEED,
                                            used_error=float(smed[U_GRID.index(config.T_SPEED)])))


CHECKS = [data, real, roles, episodes, silent, follow, step_size, mirror, persist, late, order, dynamics]


def analyze(workers):
    S, out = load(), {}
    for n, fn in enumerate(CHECKS, 1):
        log.info(f"   check {n}/{len(CHECKS)}: {fn.__name__}")
        out[fn.__name__] = fn(S, workers)
    write_json(out, "analysis")
    r, e = out["real"], out["episodes"]
    log.info(f"   predicted band: {r['share_real']:.0%} of the steps are real conflicts; opening turns per 100 steps {r['per100_real']:.2f} (real) | {r['per100_not']:.2f} (not)")
    log.info(f"   episodes {e['n']}, actions {e['n_act']}; response model: error {out['dynamics']['used']['error_deg']:.1f} deg (used) | {out['dynamics']['best']['error_deg']:.1f} deg (best of the grid {out['dynamics']['best']})")


STEPS = [("analyze", analyze, ["analysis.json"], "all checks on the crews' behaviour")]
