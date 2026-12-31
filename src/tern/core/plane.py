"""
The action plane.

A command is (course offset from the plan in deg, speed ratio to the plan speed). For any list of commands, cpa() lets the
own ship execute each of them with its response model and returns, per ship of the scene, the closest distance (DCPA), its
time (TCPA) and the passing side. The other ships either go straight on (predicted plane) or follow their recorded tracks
(real plane). The three *_day functions build the per-day tables of stage 2.
"""
import os
import time

import numpy as np
import pandas as pd
from pyproj import Transformer

from tern.config import (DELAY, DELTA, DT, EVENTS, K_RATE, KN, NM, OBS, OUT, OWN_LEN, OWN_TYPES, R_SCENE, ROOT, SIM_DT, STEP, T_HEAD,
                    T_SPEED, USET, WIN, DU_MIN, OT_END, OT_START, SKIP_PASSED, WARM)
from tern import core as T
from tern.core import Relations, Ship, TrackStore, colregs_role


OBS_MODE = os.environ.get("TERN_OBS", "track")
"""How a ship's velocity is observed.
    track   (default, as published) other ships: mean of the last OBS velocities of tracks.parquet; own ship: its stored velocity.
            The stored velocities come from a centred 60 s smoothing upstream (data/clean.py, M1), so they hold some information from
            up to about 30 s after the step.
    causal  other ships: (p(k) - p(k - OBS)) / (OBS dt) from the stored positions; own ship: the same over the last OWN_OBS steps.
            Nothing after the step enters (apart from the interpolation between two AIS reports, a few seconds).
Set it with the environment variable TERN_OBS before a command; use a run name of its own (--run)."""
OWN_OBS = 3                                                    # steps (30 s) for the own ship's velocity in the causal mode
if OBS_MODE not in ("track", "causal"):
    raise SystemExit(f"TERN_OBS = {OBS_MODE!r}: use 'track' or 'causal'")


def params(L):
    return T.Params(L=max(float(L), 10.0), Tn=T_HEAD, kR=K_RATE, tau=T_SPEED, delay=DELAY, dt=SIM_DT, sim_max=40.0, cpa_win=WIN)


class Day:
    """Tracks, static data and the extra ships (reports only) of one day."""

    def __init__(self, day):
        d = ROOT / day
        self.day = day
        self.store = TrackStore(pd.read_parquet(d / "tracks.parquet"))
        self.store.set_obs_window(OBS)
        if OBS_MODE == "causal":
            self.store.set_obs_causal(OBS, OWN_OBS, DT)
        st = pd.read_parquet(d / "static.parquet")
        self.L = dict(zip(st["mmsi"].astype(int), st["length"]))
        self.typ = dict(zip(st["mmsi"].astype(int), st["ship_type"]))
        self.dim = {int(m): v for m, *v in st.reindex(columns=["mmsi", "length", "width", "a", "b", "c", "d"]).itertuples(index=False)}      # size and place of the antenna
        r = pd.read_parquet(d / "reports.parquet", columns=["mmsi", "t", "lat", "lon", "sog", "cog", "cls", "status"])
        r = r[(r["sog"] < 102) & (r["cog"] < 360)].sort_values("t", kind="stable")
        x, y = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(r["lon"].to_numpy(), r["lat"].to_numpy())
        v, c = r["sog"].to_numpy(float) * KN, np.radians(r["cog"].to_numpy(float))
        self.r = dict(t=r["t"].to_numpy(float), mmsi=r["mmsi"].to_numpy(np.int64), x=x, y=y, vx=v * np.sin(c), vy=v * np.cos(c),
                      cls=r["cls"].to_numpy(), status=r["status"].to_numpy())
        self.seen = {}                                         # what targets() reads at a step, for the steps used last

    def at(self, k):
        """Track rows and reports of step k: rows, first report of the window, ships of the window, every ship once, its latest report.
        They depend on the step alone, and the runs of one encounter pass the same steps many times."""
        w = self.seen.get(k)
        if w is None:
            r, t = self.r, k * DT
            a, b = np.searchsorted(r["t"], t - OBS * DT, "left"), np.searchsorted(r["t"], t, "right")
            mm = r["mmsi"][a:b]
            u, first = np.unique(mm[::-1], return_index=True)
            if len(self.seen) >= 1000:
                self.seen.clear()
            w = self.seen[k] = (self.store.snapshot(k), a, mm, u, b - 1 - first)
        return w

    def own(self, ego, k):
        s = self.store
        if int(ego) not in s.index:
            return None
        i0, i1 = s.rows(ego, k, k)
        if i1 <= i0:
            return None
        return np.array([s.x[i0], s.y[i0]]), np.array([s.ovx[i0], s.ovy[i0]])

    def targets(self, ego, k, op):
        """Ships within the scene radius at step k: (mmsi, source, rel. position, velocity, status)."""
        s, out, seen = self.store, [], {int(ego)}
        rows, a, mm, u, last = self.at(k)
        for j in rows:
            m = int(s.mmsi[j])
            if m in seen:
                continue
            p = np.array([s.x[j], s.y[j]]) - op
            seen.add(m)
            if np.hypot(*p) < R_SCENE:
                out.append((m, "track", p, np.array([s.svx[j], s.svy[j]]), ""))
        r, t = self.r, k * DT
        if len(mm):
            near = np.hypot(r["x"][last] - op[0], r["y"][last] - op[1]) < R_SCENE + 500.0
            for m, il in zip(u[near], last[near]):
                if int(m) in seen:
                    continue
                ii = a + np.flatnonzero(mm == m)
                v = np.array([r["vx"][ii].mean(), r["vy"][ii].mean()])
                p = np.array([r["x"][il], r["y"][il]]) + v * (t - r["t"][il]) - op
                if np.hypot(*p) < R_SCENE:
                    out.append((int(m), "B" if r["cls"][il] == 2 else "A_extra", p, v, str(r["status"][il])))
        return out


NP = int(WIN / DT)                                            # 30 min in steps of 10 s
TT = np.arange(NP + 1) * DT


def future(D, m, src, k, p, v, op):
    """Recorded positions of ship m relative to the position op, every 10 s for 30 min from step k; straight on after its last record."""
    s = D.store
    if src == "track":
        i0, i1 = s.contiguous_from(m, k)
        n = min(i1 - i0, NP + 1)
        if n > 0:
            X, Y = np.empty(NP + 1), np.empty(NP + 1)
            X[:n], Y[:n] = s.x[i0:i0 + n] - op[0], s.y[i0:i0 + n] - op[1]
            if n <= NP:
                t = np.arange(1, NP + 2 - n) * DT
                X[n:], Y[n:] = X[n - 1] + s.svx[i0 + n - 1] * t, Y[n - 1] + s.svy[i0 + n - 1] * t
            return X, Y
    elif src != "agent":
        if not hasattr(D, "rep"):                              # reports of every ship, built once per day
            order = np.argsort(D.r["mmsi"], kind="stable")
            u, a, c = np.unique(D.r["mmsi"][order], return_index=True, return_counts=True)
            D.rep = {int(q): order[i:i + n] for q, i, n in zip(u, a, c)}
        ii = D.rep.get(int(m))
        if ii is not None:
            r, t = D.r, k * DT + TT
            tr = r["t"][ii]
            a = np.searchsorted(tr, t[0] - OBS * DT, "left")
            if a < len(tr):
                tr, xr, yr = tr[a:], r["x"][ii][a:] - op[0], r["y"][ii][a:] - op[1]
                X, Y = np.interp(t, tr, xr), np.interp(t, tr, yr)
                late = t > tr[-1]                              # after the last report: straight on with its last velocity
                X[late], Y[late] = xr[-1] + r["vx"][ii][-1] * (t[late] - tr[-1]), yr[-1] + r["vy"][ii][-1] * (t[late] - tr[-1])
                early = t < tr[0]
                X[early], Y[early] = (p[0] + v[0] * TT)[early], (p[1] + v[1] * TT)[early]
                return X, Y
    return p[0] + v[0] * TT, p[1] + v[1] * TT


def sim_paths(L, psi_plan, U_plan, ov, old, cmds, paths, dt=5.0):
    """plane.simulate for ships that follow given paths (not straight lines): the own ship executes every command with the
    same response (order delay 30 s, first-order heading with a rate limit, first-order speed); closest approach to every
    path within 30 min, exact for the piecewise-linear tracks. Returns the same fields as plane.simulate."""
    out = None
    for a in range(0, len(cmds), 256):                         # in blocks: the whole plane has 1281 commands
        r = _sim_paths(L, psi_plan, U_plan, ov, old, cmds[a:a + 256], paths, dt)
        out = r if out is None else {q: np.concatenate([out[q], r[q]], axis=1) for q in r}
    return out


def _sim_paths(L, psi_plan, U_plan, ov, old, cmds, paths, dt):
    N, wrap = len(cmds), lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    psi_c, U_c = psi_plan + np.radians([c[0] for c in cmds]), np.array([c[1] for c in cmds]) * U_plan
    psiA, UA = psi_plan + np.radians(old[0]), old[1] * U_plan
    hd, sp, x, y = np.full(N, np.arctan2(ov[0], ov[1])), np.full(N, np.hypot(*ov)), np.zeros(N), np.zeros(N)
    X, Y = np.empty((N, NP + 1)), np.empty((N, NP + 1))
    Tu, n = T_SPEED * L, 0
    for s in range(2 * NP + 1):
        if s % 2 == 0:
            X[:, n], Y[:, n] = x, y
            n += 1
        delayed = s * dt < DELAY
        if not delayed and (np.abs(wrap(psi_c - hd)) < 0.3 * np.pi / 180).all() and (np.abs(U_c - sp) < 0.01 * U_plan).all():
            t = np.arange(1, NP + 2 - n) * DT - (0.0 if s % 2 == 0 else dt)       # settled: straight from here
            X[:, n:], Y[:, n:] = x[:, None] + (sp * np.sin(hd))[:, None] * t, y[:, None] + (sp * np.cos(hd))[:, None] * t
            break
        pc, uc = (psiA, UA) if delayed else (psi_c, U_c)
        Uu = np.maximum(sp, 0.3)
        e = wrap(pc - hd)
        st = np.sign(e) * np.minimum(np.abs(e) * (1 - np.exp(-dt / np.maximum(T_HEAD * L / Uu, 1.0))), Uu / (K_RATE * L) * dt)
        x, y = x + dt * sp * np.sin(hd), y + dt * sp * np.cos(hd)
        hd, sp = wrap(hd + st), np.maximum(0.0, sp + (uc - sp) * (1 - np.exp(-dt / Tu)))
    PX, PY = np.array([q[0] for q in paths]), np.array([q[1] for q in paths])          # ships x times
    rx, ry = PX[:, None, :] - X[None], PY[:, None, :] - Y[None]                         # ships x commands x times
    wx, wy = np.diff(rx, axis=2) / DT, np.diff(ry, axis=2) / DT
    ww = wx * wx + wy * wy
    ts = np.clip(-(rx[:, :, :-1] * wx + ry[:, :, :-1] * wy) / np.maximum(ww, 1e-12), 0.0, DT)
    ex, ey = rx[:, :, :-1] + wx * ts, ry[:, :, :-1] + wy * ts
    d = np.hypot(ex, ey)
    i = d.argmin(axis=2)[:, :, None]
    g = lambda q: np.take_along_axis(q, i, axis=2)[:, :, 0]
    tmin = i[:, :, 0] * DT + g(ts)
    res = dict(dmin=g(d), tmin=tmin, rx=g(ex), ry=g(ey), wx=g(wx), wy=g(wy))
    res["lab"] = np.where(tmin <= 1e-9, 0, np.sign(res["rx"] * res["wy"] - res["ry"] * res["wx"])).astype(int)
    return res


def cpa(day, ego, k, L_own, psi_plan, U_plan, old, cmds, own=None, tg=None, real=False):
    """DCPA, TCPA and side of every ship in the scene for commands [(dpsi_deg, u), ...]; old = command in force.
    own = (position, velocity) of a simulated own ship; default: the crew's recorded state.
    tg = the ships of the scene, if they are not the recorded ones (multi-ship closed loop).
    real = True: every ship goes where it really went (its recorded track) instead of straight on. The agent never reads this
    plane; it is what the records are measured on (agent.world_point) and what the case figures show beside the predicted plane."""
    o = own or day.own(ego, k)
    if o is None:
        return None
    op, ov = o
    if tg is None:
        tg = day.targets(ego, k, op)
    if not tg:
        return [], None
    if real:
        return tg, sim_paths(float(L_own), psi_plan, U_plan, ov, old, cmds, [future(day, m, src, k, p, v, op) for m, src, p, v, _ in tg])
    sc = T.Scene(U_plan, psi_plan, [T.Target(str(m), p, v) for m, _, p, v, _ in tg])
    ini = T.Init(0.0, 0.0, 0.0, float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov)),
                 psi_plan + np.radians(old[0]), old[1] * U_plan)
    sim = T.simulate(sc, params(L_own), ini, [psi_plan + np.radians(c[0]) for c in cmds], [c[1] * U_plan for c in cmds])
    return tg, sim


def field(sim):
    """DCPA of every ship (rows) for every command (columns) as m_t(c) reads it (m). A ship whose TCPA under a command is 0 is moving
    away and does not count for that command: inf (configs/method.json, skip_passed). The smallest value of a column is m_t(c)."""
    return np.where(sim["tmin"] <= 0, np.inf, sim["dmin"]) if SKIP_PASSED else sim["dmin"]


def relations(D=None, ego=None, k0=None):
    """The overtaking relations of ship ego at step k0 (core.Relations), brought up to date on the recorded tracks of the WARM steps before
    it: a relation can be older than the run. Before k0 the TCPA is that of both ships going straight on. Without D: no history."""
    rel = Relations(OT_START, OT_END)
    if D is None or WARM <= 0 or OT_START <= 0:
        return rel
    seen = D.__dict__.setdefault("relations_at", {})         # the same ship and start for every run of an encounter: read once
    key = (int(ego), int(k0))
    if key not in seen:
        for k in range(int(k0) - WARM // STEP * STEP, int(k0), STEP):
            o = D.own(ego, k)
            tg = D.targets(ego, k, o[0]) if o is not None else []
            if tg:
                p, w = np.array([x[2] for x in tg]), np.array([x[3] for x in tg]) - o[1]
                ww = (w ** 2).sum(axis=1)
                rel.update(o[1], tg, np.clip(np.where(ww > 1e-12, -(p * w).sum(axis=1) / np.maximum(ww, 1e-12), 0.0), 0.0, WIN))
        seen[key] = dict(rel.kept)
    rel.kept = dict(seen[key])
    return rel


def crew_steps(D, E, S):
    """Every 30 s step of the crews' encounters of one day, in the order of time (the type of encounter depends on what came before).
    E = encounters (index enc), S = their commands (setpoints). Yields one list per command in force: (enc, e, r, nxt, event, k_stop,
    cmd, dev, [(k, res, types)]); res = cpa() of the command in force (and of the plan, if the command is off the plan), types = type of
    encounter towards every ship. The steps of a command are counted back from its end, so its last step is the decision instant of
    the next change."""
    for enc, g in S[S["enc"].isin(E.index)].sort_values(["enc", "i"]).groupby("enc"):
        e = E.loc[enc]
        psi, U = np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
        g = g.reset_index(drop=True)
        rel = relations(D, g["ego"].iloc[0], int(g["k_d"].iloc[0]))
        for n in range(len(g)):
            r = g.iloc[n]
            if r["kind"] not in ["start"] + EVENTS[:-1]:        # nothing is sampled after 'post' or 'out_of_plane'
                break
            nxt = g.iloc[n + 1] if n + 1 < len(g) else None
            event = nxt is not None and nxt["kind"] in EVENTS
            k_stop = int(nxt["k_d"]) if nxt is not None else int(e["k_end"])
            cmd = (float(r["dpsi"]), float(r["u"]))
            dev = abs(cmd[0]) >= 5 or abs(cmd[1] - 1) >= DU_MIN   # the command in force is away from the plan (same test as agent.py)
            out = []
            for k in range(k_stop, int(r["k_d"]), -STEP)[::-1]:
                res = cpa(D, r["ego"], k, e["L_own"], psi, U, cmd, [cmd, (0.0, 1.0)] if dev else [cmd])
                if res is not None:
                    out.append((k, res, rel.update(D.own(r["ego"], k)[1], res[0], res[1]["tmin"][:, 0]) if res[0] else []))
            yield enc, e, r, nxt, event, k_stop, cmd, dev, out


def encounters(day):
    """Encounters of the own ships studied (cargo ships and tankers of 100 m or more), without the encounters with a pilot
    transfer (exclude.parquet, written by stage collect): there the own ship slows down and turns for the pilot."""
    E = pd.read_parquet(ROOT / day / "encounters.parquet")
    E = E[(E["status"] == "ok") & E["own_type"].isin(OWN_TYPES) & (E["L_own"] >= OWN_LEN)]
    if (OUT / "exclude.parquet").exists():
        X = pd.read_parquet(OUT / "exclude.parquet")
        E = E[~E["enc"].isin(X.loc[X["date"] == day, "enc"])]
    return E


def acts_day(day):
    t0 = time.time()
    d = ROOT / day
    E = encounters(day)
    S = pd.read_parquet(d / "changes.parquet")
    S = S[S["kind"].isin(EVENTS)].merge(
        E[["enc", "L_own", "own_type", "psi_plan", "U_plan_kn"]], on="enc", how="inner")
    D = Day(day)
    rows = []
    for r in S.itertuples():
        psi, U = np.radians(r.psi_plan), r.U_plan_kn * KN
        old, new = (r.dpsi_prev, r.u_prev), (r.dpsi, r.u)
        mir = (2 * old[0] - new[0], max(2 * old[1] - new[1], 0.05))
        res = cpa(D, r.ego, int(r.k_d), r.L_own, psi, U, old, [old, new, mir])
        o = D.own(r.ego, int(r.k_d))
        base = dict(date=day, enc=r.enc, i=r.i, kind=r.kind, ego=r.ego, own_type=r.own_type, L_own=r.L_own, U_plan_kn=r.U_plan_kn,
                    k_d=int(r.k_d), dpsi=r.dpsi, u=r.u, dpsi_prev=r.dpsi_prev, u_prev=r.u_prev,
                    x_own=(float(o[0][0]) if o else np.nan), y_own=(float(o[0][1]) if o else np.nan))     # where the change was made
        if res is None or res[1] is None:
            rows.append(dict(base, mmsi=-1))
            continue
        tg, sim = res
        for n, (m, src, p, v, status) in enumerate(tg):
            row = dict(base, mmsi=m, src=src, status=status, L_t=D.L.get(m), type_t=D.typ.get(m),
                       range_m=float(np.hypot(*p)),
                       brg_deg=float((np.degrees(np.arctan2(p[0], p[1]) - psi) + 180) % 360 - 180),
                       tgt_kn=float(np.hypot(*v) / KN),
                       dcourse_deg=float((np.degrees(np.arctan2(v[0], v[1]) - psi) + 180) % 360 - 180))
            for c, name in enumerate(("old", "new", "mir")):
                row[f"d_{name}"] = float(sim["dmin"][n, c])
                row[f"t_{name}"] = float(sim["tmin"][n, c])
                row[f"s_{name}"] = int(sim["lab"][n, c])
            rows.append(row)
    return day, rows, time.time() - t0


def steps_day(day):
    """Hazard samples: every 30 s while a command is in force, the DCPA field at the origin (the command in force):
    m = smallest DCPA over all ships (m), tau = its TCPA (s). acted = 1 at the decision instant of the next change."""
    t0 = time.time()
    d = ROOT / day
    E = encounters(day).set_index("enc")
    S = pd.read_parquet(d / "changes.parquet", columns=["enc", "ego", "i", "kind", "k_d", "dpsi", "u"])
    D = Day(day)
    rows = []
    for enc, e, r, nxt, event, k_stop, cmd, dev, steps in crew_steps(D, E, S):
        for k, res, types in reversed(steps):
            row = dict(date=day, enc=int(enc), seg=int(r["i"]), ego=int(r["ego"]), k=int(k), acted=int(event and k == k_stop),
                       ev_i=(int(nxt["i"]) if event else -1), dev=bool(dev), cmd_dpsi=cmd[0], cmd_u=cmd[1], m_plan=np.nan, tau_plan=np.nan,
                       role="", tgt_kn=np.nan, type_j="", n_ships=0, rng=np.nan, m=np.nan, tau=np.nan, side=0, src="", n05=0, m_trk=np.nan)
            tg, sim = res
            if tg:
                dm, tm = sim["dmin"][:, 0], sim["tmin"][:, 0]
                row.update(n_ships=len(tg), rng=float(min(np.hypot(*x[2]) for x in tg)))
                app = np.flatnonzero(tm > 0)                 # ships still approaching under the command in force
                if len(app):
                    j = int(app[np.argmin(dm[app])])
                    trk = np.array([tg[q][1] == "track" for q in app])
                    row.update(role=types[j], tgt_kn=float(np.hypot(*tg[j][3]) / KN), type_j=str(D.typ.get(tg[j][0]) or "unknown"))
                    row.update(m=float(dm[j]), tau=float(tm[j]), side=int(sim["lab"][j, 0]), src=tg[j][1], n05=int((dm[app] < 0.5 * NM).sum()),
                               m_trk=(float(dm[app][trk].min()) if trk.any() else np.nan))
                if dev:                                      # what going back to the plan now would give
                    jp = int(np.argmin(sim["dmin"][:, 1]))
                    row.update(m_plan=float(sim["dmin"][jp, 1]), tau_plan=float(sim["tmin"][jp, 1]))
            rows.append(row)
    return day, rows, time.time() - t0


def theta(m_row, D, sign):
    """Smallest course change to one side that brings the DCPA field to >= D n mile (deg); nan if none within 60 deg."""
    z = len(DELTA) // 2
    idx = np.arange(z + 1, 2 * z + 1) if sign > 0 else np.arange(z - 1, -1, -1)
    ok = np.flatnonzero(m_row[idx] >= D * NM)
    return float(abs(DELTA[idx[ok[0]]])) if len(ok) else np.nan


def cand(m_row, sj_row, dj_row, ahead_row, role, D, sign):
    """At the smallest turn to one side reaching level D: (compliant towards ship j?, keeps its passing side?)."""
    th = theta(m_row, D, sign)
    if np.isnan(th):
        return None, None
    z = len(DELTA) // 2
    k = z + int(sign * th)
    lab = int(sj_row[k])
    ok, _ = T.compliance(role, lab, dict(ahead=bool(ahead_row[k])), sign * th, False, float(dj_row[k]), None)     # no distance of our own: COLREGs give none
    return bool(ok), bool(lab == sj_row[z] or lab == 0 or sj_row[z] == 0)


def comply_cmd(role, sj, d):
    """Compliance of commands towards ship j, by the way the two ships would go past each other (sj = sign of the change of the bearing
    of ship j for each command, + = anticlockwise; the passing class of the measures; d = course change of each command from the command
    in force, deg; 0 for a change of speed alone). Rule 14, head-on: port to port. Rule 15, crossing give-way: the other ship draws left,
    the own ship does not cross ahead. Rule 17 (c), crossing stand-on: no turn to port. The other types: every command. Yes or no from the
    wording of the rules; no distance of our own. A change of speed is read the same way (Rule 8 (e) allows it)."""
    if role in ("HEADON", "CROSS_GIVEWAY"):
        return np.asarray(sj) >= 0                          # 0: the closest approach is already past
    if role == "CROSS_STANDON":
        return np.asarray(d, float) >= -1
    return np.ones(len(np.atleast_1d(d)), bool)


def comply_row(role, sj_row):
    """comply_cmd for the course row centred on the command in force."""
    return comply_cmd(role, sj_row, DELTA)


def need(m_row, ok, band):
    """The smallest course change that leaves the band (deg), read on the course row centred on the command in force. m_row = the DCPA
    field along the row (m), ok = which commands are compliant (None: no compliance analysis). The compliant commands are read first; if
    none of them leaves the band, all commands. inf: no command of the row leaves the band. 0: the command in force is outside it."""
    m_row = np.asarray(m_row, float)
    if m_row[len(DELTA) // 2] >= band * NM:
        return 0.0
    out = m_row >= band * NM
    pick = out & np.asarray(ok, bool) if ok is not None and (out & np.asarray(ok, bool)).any() else out
    return float(np.abs(DELTA[pick]).min()) if pick.any() else float("inf")


def nearest(mask, least=0.0):
    """Among the marked commands of the course row, the course change nearest to the command in force and of at least `least` deg
    (a tie: starboard); None if none."""
    idx = np.flatnonzero(mask)
    idx = idx[np.abs(DELTA[idx]) >= max(least, 0.5)]
    if not len(idx):
        return None
    a = np.abs(DELTA[idx])
    return float(DELTA[idx[a == a.min()]].max())


def take(groups, D, band, m_old):
    """The command taken from the plane. groups = the sets of commands the agent may take, in the order it prefers them (the course row,
    then the speed column); each set is (m, ok, cost): m = DCPA field of every command (smallest closest distance over all ships, m),
    ok = its compliance (comply_cmd), cost = how far the command is from the command in force (inf: too small a change to be offered;
    nan: the command in force itself). D = distance to open to (n mile), band = width of the band (n mile), m_old = DCPA of the command
    in force. A command in force outside the band needs no change. Otherwise the order is: compliant before not compliant; inside that,
    the first set before the next; inside that, opening to D ('level') before merely leaving the band ('band'). The command of the
    smallest cost wins. If nothing leaves the band: the largest DCPA of all sets, if larger than now ('largest').
    Returns (set, index, which of these) or (None, None, why not)."""
    if m_old >= band * NM:
        return None, None, "outside the band"
    for comply in (True, False):
        for g, (m, ok, cost) in enumerate(groups):
            for lv in (D, band):
                idx = np.flatnonzero((m >= lv * NM) & (ok if comply else True) & np.isfinite(cost))
                if len(idx):
                    return g, int(idx[np.argmin(cost[idx])]), ("level" if lv == D else "band") + (", compliant" if comply else "")
    best = (m_old + 1.0, None, None)
    for g, (m, ok, cost) in enumerate(groups):              # nothing leaves the band: the largest DCPA of all sets (the first one, on a tie)
        if len(m) and m.max() > best[0]:
            best = (float(m.max()), g, int(np.argmax(m)))
    if best[1] is None or np.isnan(groups[best[1]][2][best[2]]):                    # nan = the command in force itself: nothing better
        return None, None, "none"
    return best[1], best[2], "largest"


def row_cost(least=0.0):
    """Cost of the commands of the course row: the size of the course change; less than `least` deg is not offered; a tie goes to starboard."""
    a = np.abs(DELTA)
    return np.where(a >= max(least, 0.5), a - 1e-6 * (DELTA > 0), np.where(a < 0.5, np.nan, np.inf))


def pick(m_row, ok_row, D, band, m_old, least=0.0):
    """take() for the course row alone. m_row = DCPA field of the course row, ok_row = compliance of every command (comply_row). The
    course change nearest to the command in force that opens the field to D and is compliant; if there is none: compliant and outside the
    band; then D without compliance; then outside the band without compliance; then the largest DCPA of the row, if larger than now.
    Returns (course change, which of these) or (None, why not)."""
    g, i, how = take([(np.asarray(m_row, float), np.asarray(ok_row, bool), row_cost(least))], D, band, m_old)
    return (None, how) if g is None else (float(DELTA[i]), how)


def role_ahead(ov, pj, vj, sim, j, n):
    """COLREGs role of the own ship towards ship j read from the present geometry alone, and along the first n commands: own ship ahead of j at the CPA?"""
    role = colregs_role(Ship("own", np.zeros(2), float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov))),
                        Ship("j", pj, float(np.arctan2(vj[0], vj[1])), float(np.hypot(*vj))))
    tv = vj / (np.hypot(*vj) or 1.0)
    return role, (-(sim["rx"][j, :n]) * tv[0] - sim["ry"][j, :n] * tv[1]) > 0


def rows_day(day):
    """Course row and speed column of the action plane, centred on the command in force, at every change made while
    the smallest DCPA of the command in force is below 0.5 n mile. Per change: m(delta) = smallest DCPA over all ships
    (m), and for the nearest-passing ship j its DCPA and side along the row; the same for every ship that comes within
    1 n mile for some command of the row (the passing order of each command)."""
    t0 = time.time()
    C = pd.read_parquet(OUT / "changes.parquet")
    C = C[(C["date"] == day) & (C["m_old"] < 0.5)]
    if not len(C):
        return day, [], time.time() - t0
    E = pd.read_parquet(ROOT / day / "encounters.parquet").set_index("enc")
    # the type of encounter at a change: that of its decision instant in steps.parquet (it depends on the steps before)
    Q = pd.read_parquet(OUT / "steps.parquet", columns=["date", "enc", "ev_i", "acted", "role"], filters=[("date", "==", day)])
    Q = Q[(Q["acted"] == 1) & (Q["role"] != "")]
    types = dict(zip(zip(Q["enc"], Q["ev_i"]), Q["role"]))
    D = Day(day)
    rows = []
    for r in C.itertuples():
        e = E.loc[r.enc]
        psi, U = np.radians(e["psi_plan"]), e["U_plan_kn"] * KN
        old = (r.dp0, r.u0)
        cmds = [(r.dp0 + x, r.u0) for x in DELTA] + [(r.dp0, x) for x in USET]
        res = cpa(D, r.ego, int(r.k_d), r.L, psi, U, old, cmds)
        if res is None or res[1] is None:
            continue
        tg, sim = res
        j = [x[0] for x in tg].index(int(r.mmsi))
        dm, fd = sim["dmin"], field(sim)
        _, ov = D.own(r.ego, int(r.k_d))
        role, ahead = role_ahead(ov, tg[j][2], tg[j][3], sim, j, len(DELTA))
        role = types.get((r.enc, r.i), role)
        rows.append(dict(date=day, enc=r.enc, i=r.i, role=role, ahead_row=ahead, m_row=fd[:, :len(DELTA)].min(axis=0).astype(np.float32),
                         m_col=fd[:, len(DELTA):].min(axis=0).astype(np.float32),
                         dj_row=dm[j, :len(DELTA)].astype(np.float32), sj_row=sim["lab"][j, :len(DELTA)].astype(np.int8),
                         tj_row=sim["tmin"][j, :len(DELTA)].astype(np.float32),
                         # every ship that comes within 1 n mile for some command of the row: DCPA and passing side along the row
                         near=(near := np.flatnonzero(dm[:, :len(DELTA)].min(axis=1) < NM)).size, j_near=int(np.flatnonzero(near == j)[0]) if j in near else -1,
                         d_near=dm[near, :len(DELTA)].astype(np.float32), s_near=sim["lab"][near, :len(DELTA)].astype(np.int8),
                         t_near=sim["tmin"][near, int(np.argmin(np.abs(DELTA)))].astype(np.float32),
                         n_band=int(((dm[:, int(np.argmin(np.abs(DELTA)))] < 0.5 * NM) & (sim["tmin"][:, int(np.argmin(np.abs(DELTA)))] > 0)).sum())))
    return day, rows, time.time() - t0
