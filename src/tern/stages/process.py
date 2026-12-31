"""
Stage 2 - describe every encounter on the action plane.

Steps (each reads what the earlier ones wrote):
    acts      every change of command of a crew: DCPA / TCPA / side of every ship under the old command, the new
              command and its mirror image                                                        -> acts.parquet
    steps     every 30 s of every encounter: the limiting ship of the command in force (DCPA, TCPA, role, kind),
              and whether the crew changed the command at this step                               -> steps.parquet
    changes   one row per change: turn, speed change, DCPA before and after, gain                 -> changes.parquet
    rows      the course row of the plane (+-60 deg) at every change made below 0.5 n mile         -> rows.pkl
    turns     the turns made inside the band: turn needed to each side, compliance, side kept     -> turns.parquet
    hind      hindsight distance of every step: how close the limiting ship really came,
              had the own ship kept its command (the other ships on their recorded tracks)        -> hind.parquet
    episodes  episodes of real conflict: consecutive steps really inside the band under one
              command; how each ended (action or not, turn, speed change)                         -> episodes.parquet

    tern process [--workers 2] [--only acts steps ...] [--force]
"""
import numpy as np
import pandas as pd

from tern import config
from tern.config import (BAND, BIG, DT, DU_MIN, FIT_END, GAIN_MIN, GIVE, K_RATE, KN, LEVEL, NM, OUT, ROOT, SB, SIM_DT, SKIP_PASSED, T_HEAD, T_SPEED,
                    TURN_MIN, WIN)
from tern.core import plane as ap
from tern.util import log, parallel, read, write

KEY = ["date", "enc", "i"]


def per_day(fn, workers, name, tasks=None):
    rows = []
    for _, r, _ in parallel(fn, tasks or config.days(), workers, name):
        rows += r
    return pd.DataFrame(rows)


def acts(workers):
    write(per_day(ap.acts_day, workers, "acts"), "acts")


def steps(workers):
    S = per_day(ap.steps_day, workers, "steps")
    write(S, "steps")
    log.info(f"   {len(S)} steps of 30 s, {int(S['acted'].sum())} changes of command, {S.groupby(['date', 'enc']).ngroups} encounters")


def changes(workers):
    """Effect of every change on the limiting ship j (the approaching ship with the smallest DCPA under the old command)."""
    A = read("acts")
    X = A[A["mmsi"] >= 0]
    app = X[X["t_old"] > 0]
    j = app.loc[app.groupby(KEY)["d_old"].idxmin(), KEY + ["mmsi", "d_old", "t_old", "d_new", "d_mir", "s_old", "s_new", "src", "type_t",
                                                          "dcourse_deg", "brg_deg", "range_m"]]
    if SKIP_PASSED:                                          # m_t(c) leaves out the ships that move away under c (plane.field); inf: every ship does
        X = X.assign(d_new=X["d_new"].where(X["t_new"] > 0, np.inf), d_mir=X["d_mir"].where(X["t_mir"] > 0, np.inf))
    every = X.groupby(KEY).agg(mn_new=("d_new", "min"), mn_mir=("d_mir", "min")).reset_index()
    C = A.groupby(KEY).agg(kind=("kind", "first"), ego=("ego", "first"), dpsi=("dpsi", "first"), u=("u", "first"), dp0=("dpsi_prev", "first"),
                           u0=("u_prev", "first"), L=("L_own", "first"), k_d=("k_d", "first"), x_own=("x_own", "first"),
                           y_own=("y_own", "first")).reset_index()
    C = C.merge(j, on=KEY, how="left").merge(every, on=KEY, how="left")
    C["turn"], C["du"] = C["dpsi"] - C["dp0"], C["u"] - C["u0"]
    C["m_old"], C["m_new"], C["m_mir"], C["tau"] = C["d_old"] / NM, C["mn_new"] / NM, C["mn_mir"] / NM, C["t_old"] / 60
    C["gain"], C["gain_j"] = C["m_new"] - C["m_old"], C["d_new"] / NM - C["m_old"]
    write(C, "changes")


def rows(workers):
    R = per_day(ap.rows_day, workers, "rows")
    R.to_pickle(OUT / "rows.pkl")
    log.info(f"   saved rows.pkl: {len(R)} changes with their course row")


def turns(workers):
    """Turns of 5 deg or more made while the origin is inside the band, with what the course row says about both sides."""
    X = read("changes").merge(pd.read_pickle(OUT / "rows.pkl"), on=KEY, how="inner")
    X["fit"], X["aturn"], X["stbd"], X["opens"] = X["date"] <= FIT_END, X["turn"].abs(), X["turn"] > 0, X["gain_j"] > GAIN_MIN
    T = X[(X["aturn"] >= TURN_MIN) & (X["m_old"] < BAND)].copy()
    z = len(config.DELTA) // 2
    T["k"] = np.clip(np.round(T["turn"]).astype(int) + z, 0, 2 * z)
    T["D_act"] = [r.m_row[r.k] / NM for r in T.itertuples()]                 # DCPA of the field at the crew's new command
    T["flip"] = [r.sj_row[r.k] != r.sj_row[z] and r.sj_row[r.k] != 0 and r.sj_row[z] != 0 for r in T.itertuples()]
    for D in dict.fromkeys([*((0.3, 0.4, 0.5, 0.6)), BAND]):                                           # smallest turn to starboard / port that reaches D
        T[f"S{D}"] = [ap.theta(r.m_row, D, 1) for r in T.itertuples()]
        T[f"P{D}"] = [ap.theta(r.m_row, D, -1) for r in T.itertuples()]
    for side, sign in (("S", 1), ("P", -1)):                                 # that turn: compliant? keeps the passing side?
        c = [ap.cand(r.m_row, r.sj_row, r.dj_row, r.ahead_row, r.role, LEVEL, sign) for r in T.itertuples()]
        T["ok" + side], T["keep" + side] = [a for a, _ in c], [b for _, b in c]
    T["req"] = np.where(T["stbd"], T[f"S{BAND}"], T[f"P{BAND}"])            # turn needed on the chosen side to leave the band
    write(T.drop(columns=["m_row", "m_col", "dj_row", "sj_row", "tj_row", "ahead_row", "d_near", "s_near", "t_near"]), "turns")
    log.info(f"   turns inside the band: {len(T)}; opening turns: fit {int((T['fit'] & T['opens']).sum())}, validation {int((~T['fit'] & T['opens']).sum())}")


# ---------------------------------------------------------------- hindsight distance
N30 = int(WIN / DT)
TT = np.arange(N30 + 1) * DT


def own_path(L, hd, sp, psi_c, U_c, dt=SIM_DT):
    """Own track under the command in force (response model of tern.core.plane): positions every 10 s for 30 min."""
    x = y = 0.0
    X, Y, n = np.empty(N30 + 1), np.empty(N30 + 1), 0
    for s in range(2 * N30 + 1):
        if s % 2 == 0:
            X[n], Y[n] = x, y
            n += 1
        e = (psi_c - hd + np.pi) % (2 * np.pi) - np.pi
        if abs(e) < 0.3 * np.pi / 180 and abs(U_c - sp) < 0.01 * max(U_c, 0.3):          # settled: straight from here
            t = np.arange(1, N30 + 2 - n) * DT - (0.0 if s % 2 == 0 else dt)
            X[n:], Y[n:] = x + sp * np.sin(hd) * t, y + sp * np.cos(hd) * t
            break
        Uu = max(sp, 0.3)
        st = np.sign(e) * min(abs(e) * (1 - np.exp(-dt / max(T_HEAD * L / Uu, 1.0))), Uu / (K_RATE * L) * dt)
        x, y = x + dt * sp * np.sin(hd), y + dt * sp * np.cos(hd)
        hd, sp = hd + st, max(0.0, sp + (U_c - sp) * (1 - np.exp(-dt / (T_SPEED * L))))
    return X, Y


def limiting(d):
    """Smallest closest distance over the ships still approaching: (distance, time, index); (nan, nan, -1) if none."""
    i = d.argmin(axis=1)
    dm = d[np.arange(len(d)), i]
    app = np.flatnonzero(i > 0)
    if not len(app):
        return np.nan, np.nan, -1
    j = app[np.argmin(dm[app])]
    return float(dm[j]), float(i[j] * DT), int(j)


def hind_day(args):
    day, S = args
    D = ap.Day(day)
    E = pd.read_parquet(ROOT / day / "encounters.parquet").set_index("enc")
    out = []
    for r in S.itertuples():
        e, o = E.loc[r.enc], D.own(r.ego, r.k)
        if o is None:
            continue
        op, ov = o
        tg = D.targets(r.ego, r.k, op)
        row = dict(date=day, enc=int(r.enc), k=int(r.k), m_cv=np.nan, tau_cv=np.nan, m_h=np.nan, tau_h=np.nan, m_hj=np.nan, tau_hj=np.nan)
        if tg:
            X, Y = own_path(float(e["L_own"]), float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov)), np.radians(e["psi_plan"] + r.cmd_dpsi),
                            r.cmd_u * e["U_plan_kn"] * KN)
            d_cv = np.array([np.hypot(p[0] + v[0] * TT - X, p[1] + v[1] * TT - Y) for _, _, p, v, _ in tg])       # ships straight on
            d_h = np.array([np.hypot(*(np.array(ap.future(D, m, src, r.k, p, v, op)) - np.array([X, Y]))) for m, src, p, v, _ in tg])
            (mc, tc, jc), (mh, th, _) = limiting(d_cv), limiting(d_h)
            row.update(m_cv=mc, tau_cv=tc, m_h=mh, tau_h=th)
            if jc >= 0:                                      # the ship that limits the prediction: where it really went
                i = int(d_h[jc].argmin())
                row.update(m_hj=float(d_h[jc, i]), tau_hj=float(i * DT))
        out.append(row)
    return day, out, 0.0


def hind(workers):
    S = read("steps", columns=["date", "enc", "ego", "k", "cmd_dpsi", "cmd_u"])
    write(per_day(hind_day, workers, "hind", [(d, g) for d, g in S.groupby("date")]), "hind")


# ---------------------------------------------------------------- episodes of real conflict
def episodes(workers):
    """An episode = consecutive steps under one command with the limiting ship really inside the band and still approaching.
    It ends when the command changes, when the conflict ends, or when the record ends. act = it ends with a deliberate change."""
    S, C, H = read("steps"), read("changes"), read("hind")
    S = S.merge(C[["date", "enc", "i", "turn", "du"]].rename(columns={"i": "ev_i"}), on=["date", "enc", "ev_i"], how="left")
    S = S.merge(H, on=["date", "enc", "k"], how="left").sort_values(["date", "enc", "k"]).reset_index(drop=True)
    S["hj"], S["th"] = (S["m_hj"] / NM).fillna(9.0), (S["tau_hj"] / 60).where(S["m_hj"].notna(), 40.0)
    S["hall"] = (S["m_h"] / NM).fillna(9.0)
    S["rb"] = ((S["hj"] < BAND) & (S["th"] > 0)).astype(int)
    g = S.groupby(["date", "enc"])
    S["h_next"] = g["hall"].shift(-1)                        # real distance (all ships) under the next command
    new = (S["rb"] == 0) | (g["k"].diff().fillna(99) > 3) | (g["rb"].shift().fillna(0) == 0) | (g["seg"].diff().fillna(0) != 0)
    S["ep"] = new.cumsum()
    E = S[S["rb"] == 1].groupby("ep").agg(
        date=("date", "first"), enc=("enc", "first"), k0=("k", "first"), n=("k", "size"), tm0=("th", "first"), tm1=("th", "last"),
        sev=("hj", "min"), dev0=("dev", "first"), rc=("role", lambda x: GIVE.get(x.mode().iloc[0], -1)),
        big=("type_j", lambda x: int(x.mode().iloc[0] in BIG)), acted=("acted", "last"), turn=("turn", "last"), du=("du", "last"),
        h_now=("hall", "last"), h_next=("h_next", "last")).reset_index(drop=True)
    E["c"] = np.digitize(E["sev"], SB) - 1
    for c in ("turn", "du"):
        E[c] = E[c].where(E["acted"] == 1, 0.0).fillna(0.0)
    E["is_turn"], E["is_speed"] = E["turn"].abs() >= TURN_MIN, E["du"].abs() >= DU_MIN
    E["opens"] = (E["h_next"] - E["h_now"]) > GAIN_MIN
    E["act"] = ((E["acted"] == 1) & (E["is_turn"] | E["is_speed"])).astype(int)
    E["fit"] = E["date"] <= FIT_END
    write(E, "episodes")
    F = E[E["fit"]]
    log.info(f"   fit days: {len(F)} episodes, {int((F['acted'] == 1).sum())} end with a change of command, {int(F['act'].sum())} with an action")


STEPS = [("acts", acts, ["acts.parquet"], "what every change of command does to every ship"),
         ("steps", steps, ["steps.parquet"], "the origin of the plane every 30 s"),
         ("changes", changes, ["changes.parquet"], "one row per change of command"),
         ("rows", rows, ["rows.pkl"], "course row of the plane at the changes"),
         ("turns", turns, ["turns.parquet"], "turns inside the band and their two candidate sides"),
         ("hind", hind, ["hind.parquet"], "hindsight distance: where the other ships really went"),
         ("episodes", episodes, ["episodes.parquet"], "episodes of real conflict and how they ended")]
