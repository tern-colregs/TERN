"""
Encounters and their command changes (one day).

Input (days/<date>/)  tracks.parquet, episodes.json; lengths and types from ships.parquet (ships.py)
Output (days/<date>/)
    encounters.parquet  one row per encounter: date, enc, ego, k_start, k_end, status, own_type, L_own, psi_plan, U_plan_kn;
                        M, conflict, roles (the decision-relevant ships at the decision record: the first avoidance, else the
                        encounter start), roles_json (the COLREGs role of every ship of the scenes)
    changes.parquet     one row per command change: enc, ego, i, kind, k_on, k_d, psi_deg, U_kn, dpsi, u, dpsi_prev,
                        u_prev, M, conflict, roles

Steps
    C1 merge episodes: complete episodes of the same own ship with overlapping targets and a gap of at most 180 s form
       one encounter (the risk criterion of M2 can flicker around its threshold).
    C2 command plateaus of own course and speed in [start - 300 s, end + 1200 s]; plan = the plateau at the start.
       The own length must be known (AIS, same day or other days); otherwise status = own_size_unknown.
    C3 for every later plateau, decision instant k_d = manoeuvre onset - 30 s. The own state is taken from the track;
       all other ships within 6 n mile are extrapolated straight on with their observed velocity (mean over 120 s);
       COLREGs roles are fixed when a ship first enters the scene. The action plane is computed relative to the plan
       (command_plane.py) and the new command is placed on it.
    C4 kind of every change:
            avoid         the first change of the encounter while a decision-relevant ship exists
            free          a first change without decision-relevant ships (route adjustment)
            adjust        no unpassed decision-relevant ship changes side
            switch        at least one unpassed decision-relevant ship changes side
            return        back near the plan (within 8 deg or 40 % of the largest deviation, speed within 10 %)
            post          after the encounter
            out_of_plane  course change beyond the plane (mostly route turns)
            start         record 0: the encounter start, command = plan
       A kind with '?' marks a change whose scene could not be built (the own ship has no point there).
    status of an encounter: ok, or the first reason it cannot be analysed (no_track, no_track_at_start,
       track_ends_before_encounter_end, own_size_unknown, no_setpoint, slow (plan below 1 m/s), no_plane_at_decision).
"""
import json
import os

import numpy as np
import pandas as pd

from ..core.colregs import Ship, colregs_role
from ..core.dynamics import KN, NM, Init, Scene, Target, d_safe_m, wrap
from ..core.tracks import TrackStore
from .clean import PARQUET
from .command_plane import PlaneParams, cell, plane

_DAY = {}                     # the day being processed: settings, tracks, lengths, Rule 18 flags


def params_for(L, c):
    dy, pl = c["dynamics"], c["plane"]
    return PlaneParams(L=max(L, dy["min_L_m"]), dyn=True, Tn=dy["Tn"], kR=dy["kR"], tau=dy["tau_s_per_m"],
                       delay=dy["delay_s"], dt=dy["dt_s"], sim_max=dy["sim_max_min"], dmax=pl["dmax_deg"],
                       res=pl["res_deg"], umin=pl["umin"], umax=pl["umax"], du=pl["du"], settle_rule=pl["settle_rule"],
                       cpa_win=(c["cpa_window_min"] * 60 if c.get("cpa_window_min") else np.inf),
                       conflict=c.get("conflict_rule", "risk"))


# ------------------------------------------------------------------ C1
def merge_episodes(eps, gap_k):
    """Complete episodes of the same own ship with overlapping targets and a gap of at most gap_k steps form one encounter."""
    out, by_ego = [], {}
    for e in eps:
        if e["complete"]:
            by_ego.setdefault(e["ego"], []).append(e)
    for ego, lst in by_ego.items():
        lst.sort(key=lambda e: e["k_start"])
        cur = None
        for e in lst:
            if cur and e["k_start"] - cur["k_end"] <= gap_k and set(e["targets"]) & cur["targets"]:
                cur["targets"] |= set(e["targets"])
                cur["k_end"] = max(cur["k_end"], e["k_end"])
                cur["episodes"].append(e["id"])
            else:
                if cur:
                    out.append(cur)
                cur = dict(ego=int(ego), targets=set(e["targets"]), k_start=e["k_start"], k_end=e["k_end"], episodes=[e["id"]])
        if cur:
            out.append(cur)
    for n, e in enumerate(sorted(out, key=lambda e: (e["ego"], e["k_start"]))):
        e["enc"] = n
        e["targets"] = sorted(int(t) for t in e["targets"])
    return sorted(out, key=lambda e: e["enc"])



# ------------------------------------------------------------------ C2
def plateaus(psi_deg, U_kn, dt, c, x=None, y=None):
    """Command plateaus [dict(i0, i1, psi_deg, U_kn, on)] (indices into the input series): course and speed on a 60 s
    centred median; a plateau holds while the course stays within 3 deg and the speed within 5 % of its median, lasts
    >= 60 s, and neighbours closer than 5 deg and 10 % merge. With the positions x, y the manoeuvre onset ('on') is found
    on a short centred mean of the positions (onset_from_positions; this is what the study uses); without them, by the
    rate-of-turn ramp of the 60 s velocities (only for the comparison of experiments/onset_simulation.py)."""
    pc = c["plateau"]
    ps = np.degrees(np.unwrap(np.radians(psi_deg)))
    w = max(1, int(round(pc["smooth_s"] / dt)))
    psm = pd.Series(ps).rolling(w, center=True, min_periods=1).median().to_numpy()
    usm = pd.Series(U_kn).rolling(w, center=True, min_periods=1).median().to_numpy()
    n, segs, i = len(ps), [], 0
    while i < n:
        j = i + 1
        while j < n:
            med, medU = np.median(psm[i:j + 1]), np.median(usm[i:j + 1])
            if abs(psm[j] - med) > pc["tol_psi_deg"] or abs(usm[j] / max(medU, 0.1) - 1) > pc["tol_speed_frac"]:
                break
            j += 1
        segs.append((i, j - 1))
        i = j
    md = int(np.ceil(pc["min_dwell_s"] / dt))
    pl = [dict(i0=a, i1=b, idx=list(range(a, b + 1))) for a, b in segs if b - a + 1 >= md]
    merged = []
    for p in pl:
        p["psi"] = float(np.median(psm[p["idx"]]))
        p["U"] = float(np.median(usm[p["idx"]]))
        if merged:
            q = merged[-1]
            if abs(p["psi"] - q["psi"]) < pc["merge_psi_deg"] and abs(p["U"] / max(q["U"], 0.1) - 1) < pc["merge_speed_frac"]:
                q["idx"] += p["idx"]
                q["i1"] = p["i1"]
                q["psi"] = float(np.median(psm[q["idx"]]))
                q["U"] = float(np.median(usm[q["idx"]]))
                continue
        merged.append(p)
    for p in merged:
        p["psi_deg"] = p["psi"] % 360
        p["U_kn"] = p["U"]
        del p["idx"]
    if x is not None and y is not None and pc.get("onset_smooth_s"):
        onset_from_positions(merged, np.asarray(x, float), np.asarray(y, float), dt, pc)
        return merged
    # Manoeuvre onset: the tolerances (3 deg, 5 %) and the 60 s median put the start of a turn into the previous
    # set-point, so a change looks later than it was. For every change, walk back from the first point of the new
    # set-point along the continuous ramp (rate towards the new set-point >= onset_rate; one pause step allowed).
    # The first point of the ramp is the onset. Slow drift before the ramp is not part of this manoeuvre.
    rp, ru = pc.get("onset_rate_deg_s", 0.03) * dt, pc.get("onset_rate_speed_s", 0.0003) * dt
    for q, p in zip(merged[:-1], merged[1:]):
        dpsi, du = p["psi"] - q["psi"], p["U"] / max(q["U"], 0.1) - 1
        use_psi = abs(dpsi) >= pc["merge_psi_deg"] or abs(du) < pc["merge_speed_frac"]
        sg = np.sign(dpsi) if use_psi else np.sign(du)

        def rate(k):
            if k <= 0 or k + 1 >= n:
                return 0.0
            return sg * ((ps[k + 1] - ps[k - 1]) / 2 / rp if use_psi else (U_kn[k + 1] - U_kn[k - 1]) / 2 / max(q["U"], 0.1) / ru)
        on = min(p["i0"], q["i1"] + 1)
        k = p["i0"] - 1
        while k > q["i0"] and rate(k) < 1.0:              # skip the steady part between the ramp and the new set-point
            k -= 1
        if k > q["i0"]:
            while k > q["i0"] and (rate(k) >= 1.0 or rate(k - 1) >= 1.0):
                on = k
                k -= 1
        p["on"] = int(min(on, p["i0"]))
    return merged


def onset_from_positions(pls, x, y, dt, pc):
    """Manoeuvre onset of every set-point change, from the positions.

    The velocities of the tracks come from a 60 s centred mean of the positions (collect M1-8). A centred mean shows a
    turn about half a window before it happens, so an onset found on them is early (simulated AIS tracks: about 20 s,
    up to 50 s). Here the course and speed come from a centred mean of only onset_smooth_s (30 s). Walking back from
    the first point of the new set-point, the onset is the first point of the continuous stretch on which the course
    differs from the previous set-point by more than onset_dev_deg towards the new one (speed changes: the speed by
    more than onset_dev_speed_frac). On simulated tracks (position noise 3-10 m, turns of 10-40 deg) the onset found
    is 3-14 s after the true start of the turn (median), within the 10 s grid. The decision instant is onset - lead_s.
    """
    w = max(1, int(round(pc["onset_smooth_s"] / dt)))
    xs = pd.Series(x).rolling(w, center=True, min_periods=1).mean().to_numpy()
    ys = pd.Series(y).rolling(w, center=True, min_periods=1).mean().to_numpy()
    vx, vy = np.gradient(xs, dt), np.gradient(ys, dt)
    cs = np.degrees(np.unwrap(np.arctan2(vx, vy)))
    sp = np.hypot(vx, vy)
    for q, p in zip(pls[:-1], pls[1:]):
        dpsi = (p["psi"] - q["psi"] + 180) % 360 - 180
        du = p["U"] / max(q["U"], 0.1) - 1
        a, b = q["i0"], q["i1"]
        if abs(dpsi) >= pc["merge_psi_deg"] or abs(du) < pc["merge_speed_frac"]:
            base = np.median(cs[a:b + 1])
            dev = np.sign(dpsi) * (((cs - base) + 180) % 360 - 180)
            thr = pc["onset_dev_deg"]
        else:
            base = max(float(np.median(sp[a:b + 1])), 0.05)
            dev = np.sign(du) * (sp / base - 1)
            thr = pc["onset_dev_speed_frac"]
        k = p["i0"]
        while k - 1 > a and dev[k - 1] > thr:
            k -= 1
        p["on"] = int(min(k, p["i0"]))



# ------------------------------------------------------------------ scenes
def ship_state(store, i, observed=False):
    """Position and velocity of point i. observed=True: the observed velocity (backward mean over
    target_vel_window_s, TrackStore.set_obs_window), used for the other ships and for the roles."""
    if observed:
        return np.array([store.x[i], store.y[i]]), np.array([store.svx[i], store.svy[i]])
    return np.array([store.x[i], store.y[i]]), np.array([store.vx[i], store.vy[i]])


def _ship(name, p, v):
    return Ship(name, p, float(np.arctan2(v[0], v[1])), float(np.hypot(*v)))


def scene_at(store, ego, k, roles, P):
    """Scene at step k (time origin = k): own state and all ships within scene_radius_nm, extrapolated straight on.
    A ship gets its COLREGs role when it first enters the scene; the role is kept afterwards."""
    c = _DAY["c"]
    ie = store.rows(ego, k, k)
    if ie[1] <= ie[0]:
        return None
    op, ov = ship_state(store, ie[0])
    ovs = ship_state(store, ie[0], observed=True)[1]
    snap = store.snapshot(k)
    snap = snap[(store.mmsi[snap] != ego) & (np.hypot(store.x[snap] - op[0], store.y[snap] - op[1]) < c["scene_radius_nm"] * NM)]
    tg = []
    dc = c["distances"]["d_conf_nm"] * NM
    for j in snap:
        m = int(store.mmsi[j])
        p, v = ship_state(store, j, observed=True)
        if m not in roles:
            roles[m] = colregs_role(_ship("own", op, ovs), _ship(str(m), p, v))
        L = _DAY["L"].get(m)
        d = d_safe_m(c["distances"]["d_safe"], P.L, L or 0.0)
        tg.append(Target(str(m), p - op, v, L or 0.0, roles[m], bool(_DAY["special"][j]), d, dc))
    return op, ov, tg


def role_init(store, ego, k0):
    """Roles of the ships in the scene at the start (Rule 13(d) in spirit: a give-way ship stays one until clear)."""
    out = {}
    ie = store.rows(ego, k0, k0)
    if ie[1] <= ie[0]:
        return out
    op, ov = ship_state(store, ie[0], observed=True)
    for j in store.snapshot(k0):
        m = int(store.mmsi[j])
        if m == ego:
            continue
        p, v = ship_state(store, j, observed=True)
        if np.hypot(*(p - op)) < _DAY["c"]["scene_radius_nm"] * NM:
            out[m] = colregs_role(_ship("own", op, ov), _ship(str(m), p, v))
    return out


# ------------------------------------------------------------------ C2 - C4
def process(enc):
    """Status of one encounter and its command changes (the decision loop of the plane analysis)."""
    c, dt, store, day = _DAY["c"], _DAY["dt"], _DAY["store"], _DAY["day"]
    ego, k0, k1 = enc["ego"], enc["k_start"], enc["k_end"]
    base = dict(date=day, enc=enc["enc"], ego=ego, k_start=k0, k_end=k1, n_episodes=len(enc["episodes"]),
                episodes=",".join(map(str, enc["episodes"])), targets=",".join(map(str, enc["targets"])), status="")
    pre, post = int(c["pre_s"] / dt), int(c["post_s"] / dt)
    s0, s1 = store.index.get(ego, (0, 0))
    kk = store.k[s0:s1]
    if not len(kk):
        return dict(base, status="no_track"), []
    i_k0 = s0 + int(np.searchsorted(kk, k0))
    if i_k0 >= s1 or store.k[i_k0] != k0:
        return dict(base, status="no_track_at_start"), []
    a = i_k0
    while a > s0 and store.k[a - 1] == store.k[a] - 1 and store.seg[a - 1] == store.seg[a] and store.k[a] > k0 - pre:
        a -= 1
    b = i_k0
    while b + 1 < s1 and store.k[b + 1] == store.k[b] + 1 and store.seg[b + 1] == store.seg[b] and store.k[b] < k1 + post:
        b += 1
    b += 1
    if store.k[b - 1] < k1:
        return dict(base, status="track_ends_before_encounter_end"), []
    own_info = _DAY["info"].get(ego, {})
    base.update(own_type=own_info.get("type"), own_type_source=own_info.get("type_source"),
                own_size_source=own_info.get("size_source"))
    L_own = _DAY["L"].get(ego)
    if L_own is None:
        return dict(base, status="own_size_unknown"), []
    ks = store.k[a:b]
    pls = plateaus(store.course_deg[a:b], store.speed_kn[a:b], dt, c, store.x[a:b], store.y[a:b])      # C2
    if not pls:
        return dict(base, status="no_setpoint"), []
    j0 = k0 - ks[0]
    p0 = next((n for n, p in enumerate(pls) if p["i0"] <= j0 <= p["i1"]), None)
    if p0 is None:
        before = [n for n, p in enumerate(pls) if p["i1"] < j0]
        p0 = before[-1] if before else 0
    plan = pls[p0]
    psi_plan, U_plan = np.radians(plan["psi_deg"]), plan["U_kn"] * KN
    if U_plan < 1.0:
        return dict(base, status="slow"), []
    P = params_for(L_own, c)
    own_special = bool(_DAY["special"][i_k0])
    roles = role_init(store, ego, k0)
    base.update(L_own=float(L_own), own_special=own_special, psi_plan=round(plan["psi_deg"], 2),
                U_plan_kn=round(plan["U_kn"], 2), n_setpoints=len(pls), k_w0=int(ks[0]), k_w1=int(ks[-1]))

    def plane_at(k, psiA, UA):
        sc_ = scene_at(store, ego, k, roles, P)
        if sc_ is None:
            return None, None
        op, ov, tg = sc_
        sc = Scene(U_plan, psi_plan, tg, own_special)
        init = Init(0.0, 0.0, 0.0, float(np.arctan2(ov[0], ov[1])), float(np.hypot(*ov)), psiA, UA)
        return sc, plane(sc, P, init)

    # ---- C3, C4: decision instants and kinds
    rows, planes = [], set()
    lead = int(round(c["lead_s"] / dt))
    prev = dict(psi=psi_plan, U=U_plan)
    state, dev_max = "pre", 0.0
    seq = [(None, None)]                                   # record 0: encounter start, command = plan
    for n_, p in enumerate(pls[p0 + 1:], p0 + 1):
        seq.append((p, int(ks[p.get("on", pls[n_ - 1]["i1"] + 1)])))
    for n, (p, k_on) in enumerate(seq):
        toward = False
        if p is None:
            kind, k_d, psi_c, U_c = "start", k0, psi_plan, U_plan
        else:
            psi_c, U_c = np.radians(p["psi_deg"]), p["U_kn"] * KN
            k_d = max(int(ks[0]), k_on - lead)
            dpsi_ = float(np.degrees(wrap(psi_c - psi_plan)))
            u_ = U_c / U_plan
            dpp_now = float(np.degrees(wrap(prev["psi"] - psi_plan)))
            near = (abs(dpsi_) <= c["return_psi_deg"] or (dev_max > 0 and abs(dpsi_) <= c["return_frac"] * dev_max)) \
                and abs(1 - u_) <= c["return_speed_frac"] \
                and abs(dpsi_) <= abs(dpp_now) + 0.5       # a return comes back towards the plan, never further away
            # a step that comes at least 1 deg nearer the plan on the same side (the first step of a return in several
            # steps): after the end of the encounter it is kept, not cut off as 'post'
            toward = state == "avoid" and abs(dpsi_) < abs(dpp_now) - 1.0 and (np.sign(dpsi_) == np.sign(dpp_now) or abs(dpsi_) < 1.0)
            if abs(dpsi_) > P.dmax:
                kind = "out_of_plane"
            elif state == "pre":
                kind = "avoid" if k_on <= k1 else "post"
            elif state == "returned" or (k_on > k1 and not near and not toward):
                kind = "post"
            elif near:
                kind = "return"
            else:
                kind = "change"                            # adjust or switch, decided on the plane
        dpsi = float(np.degrees(wrap(psi_c - psi_plan)))
        u = U_c / U_plan
        r = dict(date=day, enc=enc["enc"], ego=ego, i=n, kind=kind, k_on=k_on, k_d=int(k_d),
                 psi_deg=round(float(np.degrees(psi_c)) % 360, 2), U_kn=round(U_c / KN, 2), dpsi=round(dpsi, 2), u=round(u, 3),
                 dpsi_prev=round(float(np.degrees(wrap(prev["psi"] - psi_plan))), 2), u_prev=round(prev["U"] / U_plan, 3))
        if kind == "post":
            rows.append(r)
            break
        sc, R = plane_at(int(k_d), float(prev["psi"]), float(prev["U"]))
        if R is None:
            r["kind"] = kind + "?"
            rows.append(r)
            break
        cmd = cell(R, dpsi, u)
        dpp_ = float(np.degrees(wrap(prev["psi"] - psi_plan)))
        prev_cmd = cell(R, dpp_, prev["U"] / U_plan)
        live = [q for q in R["conflict"] if R["sim"]["tmin"][q, cmd] > 1e-9 or R["sim"]["tmin"][q, prev_cmd] > 1e-9]
        if kind == "avoid" and not R["conflict"]:
            kind = "free"                                  # no decision-relevant ship: a route adjustment, not an avoidance
        elif kind == "change":
            same = all(R["sim"]["lab"][q, cmd] == R["sim"]["lab"][q, prev_cmd] for q in live)
            kind = "adjust" if same else "switch"
            if not live and k_on > k1:
                kind = "adjust" if toward else "post"
        r.update(kind=kind, M=len(R["conflict"]), conflict=",".join(sc.tg[q].name for q in R["conflict"]),
                 roles="+".join(sorted(sc.tg[q].role for q in R["conflict"])))
        planes.add(n)
        rows.append(r)
        if kind in ("avoid", "adjust", "switch"):
            dev_max = max(dev_max, abs(dpsi))
            state = "avoid"
        elif kind == "return":
            state = "returned"
        elif kind == "out_of_plane":
            break
        if p is not None:
            prev = dict(psi=psi_c, U=U_c)
        if k_on is not None and k_on > k1 + post:
            break
    # decision record: the first avoidance; without one, the encounter start (keep course and speed)
    dec_i = next((x["i"] for x in rows if x["kind"] == "avoid"), 0)
    if dec_i not in planes:
        return dict(base, status="no_plane_at_decision"), []
    dec = next(x for x in rows if x["i"] == dec_i)
    # the decision-relevant ships at the decision record, and the COLREGs role of every ship of the scenes above (fixed when the
    # ship first entered a scene; the roles of the decision-relevant ships are those the replay and the role tables read)
    return dict(base, status="ok", M=dec.get("M"), roles=dec.get("roles"), conflict=dec.get("conflict"),
                roles_json=json.dumps({str(k_): v for k_, v in roles.items()})), rows


# ------------------------------------------------------------------ one day
def load_day(day, day_dir, cfg, info):
    """Make ``day`` the day of this process."""
    c = cfg["changes"]
    dt = cfg["clean"]["dt_s"]
    tr = pd.read_parquet(os.path.join(day_dir, "tracks.parquet"))
    trs = tr.sort_values(["mmsi", "k"], kind="stable")          # same order as TrackStore
    store = TrackStore(tr)
    store.set_obs_window(int(round(c.get("target_vel_window_s", 0) / dt)))
    _DAY.clear()
    _DAY.update(c=c, dt=dt, day=day, store=store, special=trs["special"].fillna(False).to_numpy().astype(bool), info=info,
                L={m: v["L"] for m, v in info.items() if v["L"] is not None})


def changes_day(day, day_dir, cfg, info):
    """Encounters and command changes of one day -> encounters.parquet, changes.parquet. Returns the counts."""
    with open(os.path.join(day_dir, "episodes.json"), encoding="utf-8") as f:
        eps = json.load(f)
    encs = merge_episodes(eps, int(cfg["changes"]["merge_gap_s"] / cfg["clean"]["dt_s"]))
    load_day(day, day_dir, cfg, info)
    erows, crows = [], []
    for e in encs:
        a, b = process(e)
        erows.append(a)
        crows += b
    E = pd.DataFrame(erows).sort_values("enc") if erows else pd.DataFrame(columns=["date", "enc", "status"])
    E.to_parquet(os.path.join(day_dir, "encounters.parquet"), index=False, **PARQUET)
    pd.DataFrame(crows).to_parquet(os.path.join(day_dir, "changes.parquet"), index=False, **PARQUET)
    return dict(episodes_complete=sum(bool(e["complete"]) for e in eps), encounters=int(len(E)),
                analysed=int((E["status"] == "ok").sum()) if len(E) else 0)
