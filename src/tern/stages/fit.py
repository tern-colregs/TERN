"""
Stage 4 - fit the agent on the fit days.

Steps:
    fit      the tables of the agent: H (opening turns per step by predicted DCPA, TCPA and type of encounter), B (returns to
             the plan), D (the distance the crews' opening turns reach); what the records say about the side, the size and the
             time of the crews' opening turns; the network (black box) if a version uses it       -> models.pkl
    tables   the same tables in a readable file                                                  -> tables.json
    check    every part against simpler and richer models on the validation days; how the crews' compliance falls with
             the extra turn it costs (the finding behind the compliance analysis)                -> components.json

    tern fit [--only fit tables check] [--force]
"""
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

import pandas as pd

from tern.config import BAND, DB, DELTA, FIT_END, GAIN_MIN, GIVE, NM, OUT, RB, ROLE_N, TB, TURN_MIN
from tern import agent
from tern import network as net
from tern.core import plane as ap
from tern.agent import side_x
from tern.metrics import NAMED
from tern.util import log, read, write_json


WHEN_AI = ["mn", "tm", "n05", "n_ships", "role_n", "tk"]     # what the boosted trees of the check read at a step
SIDE_AI = ["S0.3", "P0.3", "S0.4", "P0.4", "S0.5", "P0.5", "S0.6", "P0.6", "m_old", "tau", "okS_", "okP_", "keepS_", "keepP_", "sj0",
           "brg_deg", "dcourse_deg"]                          # ... and at an opening turn


def wilson(n, p, z=1.96):
    """95 % interval (Wilson) of a share p counted on n cases."""
    if not n:
        return None
    m, h = (p + z * z / (2 * n)) / (1 + z * z / n), z / (1 + z * z / n) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float(m - h), float(m + h)]


def _tri(x):
    return x.map({True: 1, False: 0}).fillna(-1).astype(float)


def fit(workers):
    agent.fit(workers)


def tables(workers):
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    R = agent.back_steps(*agent.fit_steps())                 # the steps behind table B: counted again here, so that the table shows its numbers of steps
    gb = pd.DataFrame(dict(d=np.digitize(R["mp"], RB) - 1, p=R["passed"], y=R["back"])).groupby(["d", "p"])["y"].agg(["sum", "size"])
    cell = lambda col: [[int(gb[col].get((d, p), 0)) for p in (0, 1)] for d in range(len(RB) - 1)]
    roles = sorted(ROLE_N, key=ROLE_N.get)
    out = dict(when_type=dict(dcpa=DB, tcpa=TB[:8], background=M["when_bg"], base=M["when_base"], roles=roles,       # table H: one table per type of encounter
                              rate={r: [[M["when_type"].get((d, t, r)) for t in range(7)] for d in range(len(DB) - 1)] for r in roles},
                              n={r: [[M["when_type_n"].get((d, t, r)) for t in range(7)] for d in range(len(DB) - 1)] for r in roles}),
               back=dict(dcpa_plan=RB, rate=[[M["back"].get((d, p)) for p in (0, 1)] for d in range(len(RB) - 1)], base=M["back_base"],
                         n=cell("size"), returns=cell("sum"), steps=int(len(R)), encounters=int(R.groupby(["date", "enc"]).ngroups)),
               reach=M["reach"],                             # the distance D
               roles=M["when_role"], side=M["side"], turn_sizes=np.round(M["steps"], 1), act_time=M["act_time"])      # the crews in the band: rate by type, side, size, time
    if "net" in M:
        out["net"] = dict(M["net"]["info"], background=M["net"]["bg"], shift=M["net"]["shift"])
    write_json(out, "tables")


def check(workers):
    """WHEN: area under the ROC curve of each model on the validation steps. SIDE: accuracy on the validation turns."""
    M = pickle.load(open(OUT / "models.pkl", "rb"))
    S = read("steps").merge(read("changes")[["date", "enc", "i", "turn", "gain_j"]].rename(columns={"i": "ev_i"}), on=["date", "enc", "ev_i"], how="left")
    S["mn"], S["tm"] = (S["m"] / NM).fillna(9.0), (S["tau"] / 60).fillna(40.0)
    S["y"] = ((S["acted"] == 1) & (S["turn"].abs() >= TURN_MIN) & (S["gain_j"] > GAIN_MIN)).astype(int)
    S["rc"], S["role_n"], S["tk"] = S["role"].map(GIVE).fillna(-1).astype(int), S["role"].map(ROLE_N).fillna(-1), S["tgt_kn"].fillna(-1)
    F, V = S[S["date"] <= FIT_END], S[S["date"] > FIT_END]
    d, t, base = np.digitize(V["mn"], DB) - 1, np.digitize(V["tm"], TB) - 1, M["when_base"]
    log.info(f"   WHEN: every model on the {len(V)} validation steps (a logistic model and boosted trees are fitted on the {len(F)} fit steps first)")
    feat = lambda X: np.c_[np.log(X["mn"].clip(0.02, 3)), np.log(X["tm"].clip(0.5, 40)), np.log(X["tm"].clip(0.5, 40)) ** 2]
    trees = lambda cols: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0).fit(F[cols], F["y"]).predict_proba(V[cols])[:, 1]
    pool = np.array([M["when_pool"].get(k, base) for k in zip(d, t)])
    models = {"table: DCPA x TCPA": pool,
              "agent: table by type of encounter": np.array([M["when_type"].get((a, b, r), q) if c >= 0 else q for a, b, r, c, q in zip(d, t, V["role"], V["rc"], pool)]),
              "logistic: DCPA, TCPA": LogisticRegression(C=10, max_iter=500).fit(feat(F), F["y"]).predict_proba(feat(V))[:, 1],
              "boosted trees: DCPA, TCPA, ship counts": trees(WHEN_AI[:4]),
              "boosted trees: + role, speed of the other ship": trees(WHEN_AI)}
    if "net" in M:
        models["network: the ships themselves"] = net.val_steps(V, workers)
    ib = ((V["mn"] < BAND) & (V["tm"] > 0)).to_numpy()
    out = dict(when={n: dict(auc=float(roc_auc_score(V["y"], p)), auc_band=float(roc_auc_score(V["y"][ib], p[ib]))) for n, p in models.items()})

    T = read("turns")
    T = T[T["opens"]].copy()
    for c in ("okS", "okP", "keepS", "keepP"):
        T[c + "_"] = _tri(T[c])
    T["sj0"] = np.sign(T["s_old"])
    X, f, y = np.array([side_x(r) for r in T.to_dict("records")]), T["fit"].to_numpy(), T["stbd"].to_numpy()
    log.info(f"   SIDE and SIZE: every model on the {int((~f).sum())} opening turns of the validation days (fitted on {int(f.sum())})")
    plane_only = SIDE_AI[:15]                               # without bearing and course difference
    tree = lambda cols: np.mean([HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, random_state=s)
                                 .fit(T[f][cols], y[f]).predict_proba(T[~f][cols])[:, 1] for s in range(5)], axis=0)
    models = {"always starboard": np.full((~f).sum(), y[f].mean()),
              "rules only (the compliant side)": np.where(X[~f, 1] < 0, 0.0, 1.0),
              "plane only (the smaller turn)": LogisticRegression().fit(X[f][:, [0]], y[f]).predict_proba(X[~f][:, [0]])[:, 1],
              "turn, compliance, side kept (3 terms)": LogisticRegression().fit(X[f], y[f]).predict_proba(X[~f])[:, 1],
              "boosted trees, same inputs": tree(plane_only), "boosted trees + geometry": tree(SIDE_AI)}
    size_net = None
    if "net" in M:
        models["network: the ships themselves"], size_net = net.val_turns(T[~f], workers)
        models["network: the ships themselves"] = np.nan_to_num(models["network: the ships themselves"], nan=float(y[f].mean()))
    out["side"] = {n: dict(acc=float(((p >= 0.5) == y[~f]).mean()), logloss=float(log_loss(y[~f], np.clip(p, 0.02, 0.98)))) for n, p in models.items()}
    med = np.median(T["aturn"][f])
    size = HistGradientBoostingRegressor(loss="absolute_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=8, random_state=0).fit(T[f][SIDE_AI + ["stbd"]], T[f]["aturn"])
    out["size"] = {"median turn of the crews": float(np.median(np.abs(T["aturn"][~f] - med))),
                   "boosted trees": float(np.median(np.abs(T["aturn"][~f] - size.predict(T[~f][SIDE_AI + ["stbd"]]))))}
    if size_net is not None:
        out["size"]["network: the ships themselves"] = float(np.nanmedian(np.abs(T["aturn"][~f].to_numpy() - size_net)))
    out["n"] = dict(fit_steps=len(F), val_steps=len(V), fit_turns=int(f.sum()), val_turns=int((~f).sum()))
    out.update(taken(T, M))
    write_json(out, "components")
    for part in ("when", "side"):
        for n, r in out[part].items():
            log.info(f"   {part:<5} {n:<48} " + "  ".join(f"{k} {v:.3f}" for k, v in r.items()))


def taken(T, M):
    """The command the agent would take at every opening turn of the crews (rows.pkl of stage process: the course row of the plane at
    that moment), against what the crew did: side, size; and the finding: in crossing give-way situations in which only the starboard
    way out is compliant, the share of crews that took it, by the extra turn it cost."""
    if not (OUT / "rows.pkl").exists():
        log.info("   rows.pkl not found (stage process, step rows): the command taken from the plane is not compared with the crews' turns")
        return {}
    R = pickle.load(open(OUT / "rows.pkl", "rb"))
    X = T.merge(R[["date", "enc", "i", "m_row", "sj_row"]], on=["date", "enc", "i"], how="inner")
    log.info(f"   the command the agent takes at each of the {len(X)} opening turns of the crews, and the crews' own compliance")
    z, rows = len(DELTA) // 2, []
    for r in X.itertuples():
        m, ok = np.asarray(r.m_row, float), ap.comply_row(r.role, np.asarray(r.sj_row))
        m_old = float(m[z])
        D = M["reach"]["med"].get(r.role, M["reach"]["all"])
        d = {name: ap.pick(m, k, lv, BAND, min(m_old, BAND * NM - 1), TURN_MIN)[0] for name, k, lv in (("crews", ok, D), ("band", ok, BAND), ("any", np.ones(len(m), bool), D))}
        S, P = ap.nearest((m >= BAND * NM) & (DELTA > 0)), ap.nearest((m >= BAND * NM) & (DELTA < 0))
        kc = int(np.clip(round(r.turn), -60, 60)) + z
        rows.append(dict(fit=r.fit, role=r.role, stbd=bool(r.stbd), aturn=float(r.aturn), crew_ok=bool(ok[kc]), any_ok=bool(((m >= BAND * NM) & ok & (DELTA != 0)).any()),
                         S=S, P=P, okS=None if S is None else bool(ok[z + int(S)]), okP=None if P is None else bool(ok[z + int(P)]), **d))
    O = pd.DataFrame(rows)
    V = O[~O["fit"]]
    out = dict(side_taken={}, size_taken={})
    for name, label in (("crews", "agent: nearest safe and compliant command"), ("band", "agent as the crews steer: the same, just outside the band"), ("any", "nearest safe command, no compliance analysis")):
        y = V.dropna(subset=[name])
        out["side_taken"][label] = dict(acc=float(((y[name] > 0) == y["stbd"]).mean()), stbd=float((y[name] > 0).mean()), n=int(len(y)))
        out["size_taken"][label] = dict(q=np.quantile(y[name].abs(), [.1, .25, .5, .75, .9]).round(1).tolist(), mae=float(np.abs(y[name].abs() - y["aturn"]).mean()))
    out["side_taken"]["crews"] = dict(stbd=float(V["stbd"].mean()), n=int(len(V)))
    out["size_taken"]["crews"] = dict(q=np.quantile(V["aturn"], [.1, .25, .5, .75, .9]).round(1).tolist())
    # the crews' own opening turns: compliant towards the limiting ship? 'named' = the types of encounter in which a rule names the side
    cc = lambda g: dict(n=int(len(g)), all=float(g["crew_ok"].mean()) if len(g) else None, possible=float(g["any_ok"].mean()) if len(g) else None,
                        when_possible=float(g.loc[g["any_ok"], "crew_ok"].mean()) if g["any_ok"].any() else None, stbd=float(g["stbd"].mean()) if len(g) else None)
    out["crews_comply"] = dict(cc(O), named=cc(O[O["role"].isin(NAMED)]), roles={q: cc(g) for q, g in O.groupby("role")}, val=dict(cc(V), named=cc(V[V["role"].isin(NAMED)])))
    G = O[(O["role"] == "CROSS_GIVEWAY") & (O["okS"] == True) & (O["okP"] == False)].copy()        # noqa: E712  (only the starboard way out is compliant)
    G["extra"] = G["S"].astype(float) - G["P"].astype(float).abs()
    edges, names = [-1e9, 0, 10, 20, 1e9], ["not more than port", "up to 10 deg more", "10 to 20 deg more", "more than 20 deg more"]
    G["bin"] = pd.cut(G["extra"], edges, labels=names)
    g = G.groupby("bin", observed=False)["stbd"].agg(["size", "mean"])
    out["cost_of_compliance"] = dict(n=int(len(G)), all=float(G["stbd"].mean()) if len(G) else None,
                                     rows=[dict(extra=k, n=int(g.loc[k, "size"]), stbd=None if not g.loc[k, "size"] else float(g.loc[k, "mean"]),
                                                ci=wilson(int(g.loc[k, "size"]), float(g.loc[k, "mean"]) if g.loc[k, "size"] else 0.0)) for k in names],
                                     fit_only={k: [int(v), float(m)] for k, v, m in G[G["fit"]].groupby("bin", observed=True)["stbd"].agg(["size", "mean"]).itertuples()})
    nm = out["crews_comply"]["named"]
    log.info(f"   crews, where a rule names the side (head-on, crossing): compliant command in {100 * nm['all']:.1f} % of {nm['n']} opening turns; a compliant command "
             f"outside the band existed in {100 * nm['possible']:.1f} %, and there the crews were compliant in {100 * nm['when_possible']:.1f} %; by type: "
             + ", ".join(f"{q} {100 * out['crews_comply']['roles'][q]['all']:.0f} % (n {out['crews_comply']['roles'][q]['n']})" for q in NAMED if q in out["crews_comply"]["roles"]))
    log.info("   crossing give-way, only the starboard way out compliant: crews to starboard " + ", ".join(
        f"{r['extra']}: {'-' if r['stbd'] is None else format(100 * r['stbd'], '.0f') + ' %'} (n {r['n']})" for r in out["cost_of_compliance"]["rows"]))
    for label, r in out["side_taken"].items():
        if label != "crews":
            log.info(f"   taken {label:<58} side = crew's side {r['acc']:.3f}  to starboard {r['stbd']:.3f}  size quantiles {out['size_taken'][label]['q']}  mean |size - crew's| {out['size_taken'][label]['mae']:.1f}")
    return out


STEPS = [("fit", fit, ["models.pkl"], "tables of the agent from the fit days"),
         ("tables", tables, ["tables.json"], "the tables in a readable file"),
         ("check", check, ["components.json"], "each part against other models on the validation days")]
