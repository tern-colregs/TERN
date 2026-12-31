"""
Four published methods, written for the same ships and the same dynamics as the agent (stage compare).

    zvo     Zhang, Zhao, Wang, Wang (2025). Velocity-obstacle primitives with a time-interactive ship domain.
            Applied Ocean Research 163, 104753.
    ism     Krasowski, Schaerdinger, Arcak, Althoff (2025). Intelligent Sailing Model. arXiv 2501.04988.
    hbpvo   Yuan, Mou, Li, Chen, Chen, Rong, Yang (2026). A data-mechanism fusion method for ships collision avoidance based on
            Probabilistic Velocity Obstacles (HB-PVO). Ocean Engineering 361, 126140.
    sbmpc   Johansen, Perez, Cristofaro (2016). Ship collision avoidance and COLREGS compliance using simulation-based control behavior
            selection with predictive hazard assessment. IEEE Trans. Intelligent Transportation Systems 17(12), 3407-3422.

zvo, ism and sbmpc follow the same route: the straight plan line through the ship's own start position on the planned course; route_course()
steers back to it with line-of-sight guidance. hbpvo resumes the planned course and speed, as its cost does (it has no term for
the distance to the route). A relative bearing is measured clockwise from the own heading, in (-pi, pi]: positive = starboard.
Each method returns the course and speed it orders at this decision instant. Its settings are in configs/baselines.json; what
the papers leave open and what was set here is written at each class.
"""
import numpy as np
from scipy.special import ndtr, ndtri

from tern import core as T
from tern.core import DEG, NM, wrap

FWD = lambda psi: np.array([np.sin(psi), np.cos(psi)])        # unit vector ahead
STB = lambda psi: np.array([np.cos(psi), -np.sin(psi)])       # unit vector to starboard


def bearing(d):
    """True bearing (rad, clockwise from north) of the vector d."""
    return float(np.arctan2(d[0], d[1]))


def rel_bearing(psi, d):
    """Bearing of the vector d relative to the heading psi, clockwise, in (-pi, pi]."""
    return float(wrap(bearing(d) - psi))


def to_ego(psi, d):
    """Vector d (east, north) in the ego frame of heading psi: (starboard, ahead)."""
    d = np.asarray(d, float)
    return np.array([d @ STB(psi), d @ FWD(psi)])


def cpa(p, w):
    """Closest point of approach of relative position p (target - own) and relative velocity w (target - own).
    Returns (tcpa s, dcpa m); tcpa < 0 when opening."""
    ww = float(w @ w)
    if ww < 1e-9:
        return 0.0, float(np.hypot(*p))
    t = -float(p @ w) / ww
    return t, float(np.hypot(*(p + w * t)))


def plan_pos(own):
    """Position of the ship relative to the start of its own plan line (its start position)."""
    return np.array([own.x - getattr(own, "x0", 0.0), own.y - getattr(own, "y0", 0.0)])


def route_course(own, lookahead):
    """Line-of-sight course back to the plan line through the ship's own start point on the planned course."""
    psi = own.plan_psi
    e = to_ego(psi, plan_pos(own))                             # e[0] = cross-track error to starboard
    return float(wrap(psi - np.arctan2(e[0], max(lookahead, 1.0))))


def rate_max(own, P):
    return max(own.U, 0.3) / (P.kR * P.L)


def lag(own, P):
    """Time constant of the heading response (s)."""
    return max(P.Tn * P.L / max(own.U, 0.3), 1.0)


STAND_ON = {"CROSS_STANDON", "OVERTAKEN"}


class ZhangVO:
    """Zhang et al. 2025.

    What the method does
        1 Ship domain (Eq. 6-9). Own and target ship are circles of diameter 2 L; the conflict radius is
              O_REO = L_os + L_ts + d_un,   d_un = sigma_sea d_Nature T_sam + d_Con,
              d_Con = D sin(asin(O_R / D) + asin(r_un / |V_OR|)) - O_R,   r_un = sigma_T sqrt(5.991)  (95 % ellipse)
          with the velocity uncertainty sigma_T of the other ship.
        2 Collision check and time of collision (Eq. 4-5): risk when the relative velocity lies inside the cone
          theta_OR < theta_OM + eps; TOC = (D cos theta_OR - sqrt(O_REO^2 - DCPA^2)) / |V_OR|.
        3 Dual time scale (Eq. 10-18): T_Emer = time to turn 90 deg with full rudder; T_Rule = 1.5 T_Emer.
          TOC_Rel = TOC exp((1 - N) / N_cong), N_cong = pi / asin(4 L_os / Scan_dis) (more ships -> act earlier).
          Two-ship stand-on: TOC_Rel = inf (no conventional avoidance). Act when min TOC_Rel < T_Rule (conventional) or
          any TOC < T_Emer (emergency, also stand-on).
        4 Primitives (Sec. 3.3, Eq. 21-24): rudder angles in steps of 2 deg, |delta| <= 20 deg (low threat); if every
          arrival point is inside an obstacle zone: |delta| <= 35 deg (medium); if still blocked: also speed
          (thrust lever steps 1/2) with an energy cost and no left-turn cost (high). Each primitive is simulated for the
          prediction period; its arrival point is scored
              Eva = w_goal |P_arrive - P_expected| + w_safe sum_k [in zone_k] (1 + depth_k) + w_col [left turn] L_os
                    (+ w_energy (1 - u) U T for the high-threat set)
          with w_goal 1, w_safe 1000, w_col 10, w_energy 10 (paper values); the least Eva is ordered. Re-planned every
          t_s = 5 s. Back to the route when no ship is at risk.

    Values left open by the paper and set here: sigma_T 0.2 m/s; calm sea (sigma_sea 0);
    Scan_dis = scene radius; rudder -> rate of turn r = (delta / 35 deg) r_max of the shared dynamics; prediction period
    = T_Emer; T_Emer from the shared dynamics (90 deg at r_max plus the heading lag); left-turn and depth terms in metres
    as written above. Encounter roles: the shared COLREGs classification (the paper uses Cho et al. 2022 on the same
    relative bearings and headings). Other ships are conventional (no responsibility weighting, Eq. 15).
    """
    name = "zvo"

    def __init__(self, c, min_L, scan):
        """c = its settings; min_L = length assumed for a ship of unknown length (m); scan = scene radius (m)."""
        self.c, self.min_L, self.scan = c, float(min_L), float(scan)
        self.dec_s = float(c["dec_s"])
        self.avoiding = False

    def _domain(self, ctx, t):
        c, o = self.c, ctx.own
        Lo, Lt = o.L or self.min_L, t.L or self.min_L
        OR = Lo + Lt
        p = np.asarray(t.p0, float)
        D = float(np.hypot(*p))
        Vor = o.v - np.asarray(t.v, float)                     # own velocity relative to the other ship
        nV = float(np.hypot(*Vor))
        run = c["sigma_T"] * np.sqrt(c["chi2_95"])
        if nV < 1e-6:
            dcon = run
        else:
            a = np.arcsin(min(1.0, OR / max(D, OR))) + np.arcsin(min(1.0, run / nV))
            dcon = D * np.sin(min(a, np.pi / 2)) - OR
        R = OR + c["sigma_sea"] * c["d_nature_nm"] * NM * self.dec_s + max(dcon, 0.0)
        return R, D, Vor, nV

    def _toc(self, ctx, t):
        R, D, Vor, nV = self._domain(ctx, t)
        p = np.asarray(t.p0, float)
        if D <= R:
            return 0.0, R
        if nV < 1e-6:
            return np.inf, R
        th_or = abs(float(wrap(np.arctan2(Vor[0], Vor[1]) - np.arctan2(p[0], p[1]))))
        th_om = float(np.arctan(R / np.sqrt(D * D - R * R)))
        if th_or >= th_om + self.c["eps"] or th_or >= np.pi / 2:
            return np.inf, R
        dcpa = D * np.sin(th_or)
        return max(0.0, (D * np.cos(th_or) - np.sqrt(max(R * R - dcpa * dcpa, 0.0))) / nV), R

    def _route_safe(self, ctx, psi):
        """Avoidance ends when the route course would put no ship inside its domain (the threat reassessment)."""
        o = ctx.own
        v = o.plan_U * np.array([np.sin(psi), np.cos(psi)])
        for t in ctx.sc.tg:
            R, _, _, _ = self._domain(ctx, t)
            p, w = np.asarray(t.p0, float), np.asarray(t.v, float) - v
            ww = float(w @ w)
            tt = max(0.0, -float(p @ w) / ww) if ww > 1e-9 else 0.0
            if float(np.hypot(*(p + w * tt))) < R:
                return False
        return True

    def _T90(self, ctx):
        o = ctx.own
        return (np.pi / 2) / rate_max(o, ctx.P) + lag(o, ctx.P) + ctx.P.delay

    def _arrive(self, ctx, r, u, Tp, n=12):
        """Positions of the own ship holding rate of turn r and speed u * U for Tp (turn capped at 90 deg)."""
        o = ctx.own
        U = o.U if u == 1.0 else u * o.plan_U
        ts = np.linspace(0, Tp, n + 1)[1:]
        if abs(r) < 1e-9:
            psi = np.full_like(ts, o.psi)
        else:
            psi = o.psi + np.clip(r * ts, -np.pi / 2, np.pi / 2)
        dt = ts[1] - ts[0] if len(ts) > 1 else Tp
        st = np.stack([np.sin(psi), np.cos(psi)], 1) * U * dt
        pos = np.cumsum(st, 0)                                  # relative to the own ship now
        return ts, pos, psi[-1], U

    def _score(self, ctx, R, delta, u, Tp, high):
        c, o = self.c, ctx.own
        r = float(np.clip(delta / c["rudder_full_deg"], -1, 1)) * rate_max(o, ctx.P)
        ts, pos, psiT, U = self._arrive(ctx, r, u, Tp)
        # expected position: on the plan line, planned speed, Tp ahead of the own along-track position
        q = plan_pos(o)
        al = float(q @ FWD(o.plan_psi))
        p_exp = (al + o.plan_U * Tp) * FWD(o.plan_psi) - q
        eva = c["w_goal"] * float(np.hypot(*(pos[-1] - p_exp)))
        blocked = 0
        for t, Rk in zip(ctx.sc.tg, R):
            if not np.isfinite(Rk):
                continue
            pt = np.asarray(t.p0, float)[None, :] + np.asarray(t.v, float)[None, :] * ts[:, None]
            dmin = float(np.hypot(*(pt - pos).T).min())
            w = np.asarray(t.v, float) - U * np.array([np.sin(psiT), np.cos(psiT)])
            rel = pt[-1] - pos[-1]
            ww = float(w @ w)
            tt = max(0.0, -float(rel @ w) / ww) if ww > 1e-9 else 0.0
            dmin = min(dmin, float(np.hypot(*(rel + w * tt))))
            if dmin < Rk:
                blocked += 1
                eva += c["w_safe"] * (1.0 + (Rk - dmin))
        if delta < 0 and not high:
            eva += c["w_col"] * (o.L or self.min_L)
        if high:
            eva += c["w_energy"] * (1 - u) * o.plan_U * Tp
        return eva, blocked

    def decide(self, ctx):
        c, o = self.c, ctx.own
        look = o.plan_U * c["route_lookahead_s"]
        tocs = [self._toc(ctx, t) for t in ctx.sc.tg]
        risk = [k for k, (tc, _) in enumerate(tocs) if np.isfinite(tc)]
        if not risk and (not self.avoiding or self._route_safe(ctx, route_course(o, look))):
            self.avoiding = False
            return dict(cmd=(route_course(o, look), o.plan_U))
        if not risk:                                            # avoiding, route not yet free: keep the primitives
            risk = list(range(len(ctx.sc.tg)))
        T_emer = self._T90(ctx)
        T_rule = c["sigma_delta"] * T_emer
        N = len(risk)
        ncong = np.pi / np.arcsin(min(1.0, 4 * (o.L or self.min_L) / self.scan))
        rel = []
        for k in risk:
            tc = tocs[k][0] * np.exp((1 - N) / ncong)
            if N == 1 and ctx.sc.tg[k].role in STAND_ON:
                tc = np.inf
            rel.append(tc)
        emergency = min(tocs[k][0] for k in risk) < T_emer
        if not self.avoiding and not (min(rel) < T_rule or emergency):
            return dict(cmd=(route_course(o, look), o.plan_U))
        R = [tocs[k][1] if k in risk else np.inf for k in range(len(ctx.sc.tg))]
        Tp = T_emer
        step = c["rudder_step_deg"]
        best = None
        for lim, high in ((c["rudder_low_deg"], False), (c["rudder_full_deg"], False), (c["rudder_full_deg"], True)):
            if emergency and lim == c["rudder_low_deg"]:
                continue
            deltas = np.arange(-lim, lim + 1e-9, step)
            us = (1.0, 0.5, 0.0) if high else (1.0,)
            cand = [(self._score(ctx, R, d, u, Tp, high), d, u) for d in deltas for u in us]
            free = [x for x in cand if x[0][1] == 0]
            best = min(free or cand, key=lambda x: x[0][0])
            if free:
                break
        (_, _), delta, u = best
        r = float(np.clip(delta / c["rudder_full_deg"], -1, 1)) * rate_max(o, ctx.P)
        psi_cmd = float(wrap(o.psi + np.clip(r * Tp, -np.pi / 2, np.pi / 2)))
        U_cmd = o.plan_U * u
        self.avoiding = True
        return dict(cmd=(psi_cmd, U_cmd))


class ISM:
    """Krasowski et al. 2025.

    What the method does
        1 Rule monitor. For every other ship m, predicates on the relative geometry decide which encounter applies:
              collision_possible   dcpa < r_m = 3 L_m and 0 < tcpa <= t_horizon (constant velocities)
              head_on              collision_possible, m in the front sector |beta| <= D, headings reciprocal within D
              crossing (give-way)  collision_possible, m in the right sector D < beta <= 112.5 deg, m heading to the left
              overtake (give-way)  collision_possible, own ship behind m (|bearing of own from m| > 112.5 deg),
                                   headings within 67.5 deg, own ship faster
              keep (stand-on)      collision_possible with m in the left sector heading to the right, or m overtakes us
          A give-way predicate must hold for t_react before the ship acts.
        2 Rule-adaptive waypoint engine (paper Sec. IV): each encounter is a fixed sequence of waypoints.
              head-on   W_h1: heading psi0 + 0.8 rad (starboard) until no collision is possible and d_h1 = l + w is sailed;
                        W_h2: parallel to the line own -> other at t0, until the other ship is 2 l astern and the heading
                        is stable; then back to the route
              crossing  W_c1: point at d_c1 = 1.5 a_c1 v / w_max on bearing psi0 + 45 deg (or towards the other ship if it
                        bears less than 45 deg to starboard), reached within d_wp = l/2; W_c2: heading psi0 + 90 deg until
                        the other ship is 2 l behind along that heading; W_c3: heading psi0 until it is 2 l + 2 w behind
              overtake  W_o1: heading psi0 +- 15 deg (starboard if the other ship heads the same way or more to the left)
                        until the lateral distance to its track is 2 l + 2 w; W_o2: heading psi0 until it is 2 l behind
              stand-on  hold the heading of the moment keep became true; back to the route when keep is false
        3 Low level: in the paper an MPC tracks the waypoints (horizon 90 s). Here the shared ship dynamics track the
          reference heading; on the route, line-of-sight guidance with lookahead v_des x 90 s plays the role of the MPC
          reference along the route segments.

    Values (configs/baselines.json -> ism): t_react 60 s, t_horizon 420 s, r_m = 3 L_m (Krasowski & Althoff 2024,
    Table II); D_head-on 10 deg (the ISM paper: 5 or 10 deg); alpha_h1 0.8 rad, alpha_c1 0.785 rad, alpha_o1 0.261 rad,
    alpha_so 0.005 rad over t_so 10 s (ISM Table I). Width w = l / 6.9 (the ratio of the paper's container ship);
    w_max = the largest rate of turn of the shared dynamics; v_des = planned speed. Decision step 10 s.

    Changes needed in this framework: the MPC is replaced by the shared dynamics and LOS
    guidance; the ship ends a manoeuvre that has lasted max_manoeuvre_min, or when the other ship leaves the scene.
    """
    name = "ism"

    def __init__(self, c, min_L):
        """c = its settings; min_L = length assumed for a ship of unknown length (m)."""
        self.c, self.min_L = c, float(min_L)
        self.dec_s = float(c["dec_s"])
        self.mode, self.enc, self.since, self.keep_psi, self.ok_since = "route", None, {}, None, None

    # ------------------------------------------------------------------ predicates
    def _pred(self, ctx, t):
        c, o = self.c, ctx.own
        D = c["d_headon_deg"] * DEG
        p, vm, vl = np.asarray(t.p0, float), np.asarray(t.v, float), o.v
        Lm = t.L or self.min_L
        tc, dc = cpa(p, vm - vl)
        cp = dc < (c["r_fixed_nm"] * NM if c.get("r_fixed_nm") else c["r_factor"] * Lm) and 0 < tc <= c["t_horizon_s"]
        psi_m, Um = float(np.arctan2(vm[0], vm[1])), float(np.hypot(*vm))
        beta = rel_bearing(o.psi, p)                       # bearing of m from own ship
        back = rel_bearing(psi_m, -p)                      # bearing of own ship from m
        rho = float(wrap(psi_m - o.psi))                   # relative heading of m, clockwise
        sec = c["side_sector_deg"] * DEG
        front, right, left = abs(beta) <= D, D < beta <= sec, -sec <= beta < -D
        to_left, to_right = -(np.pi - D) <= rho <= -D, D <= rho <= np.pi - D
        par = abs(rho) <= c["overtake_orient_deg"] * DEG
        if not cp:
            return None, tc
        if front and abs(wrap(rho - np.pi)) <= D:
            return "head-on", tc
        if right and to_left:
            return "crossing", tc
        if abs(back) > sec and par and o.U > Um:
            return "overtake", tc
        if (left and to_right) or (abs(beta) > sec and par and Um > o.U):
            return "keep", tc
        return None, tc

    # ------------------------------------------------------------------ tools
    def _behind(self, ctx, name, ref, d):
        """in_h: the other ship is at least d behind the own ship along the direction ref."""
        t = next((x for x in ctx.sc.tg if x.name == name), None)
        return t is None or float(np.asarray(t.p0) @ FWD(ref)) <= -d

    def _stable(self, ctx, ref):
        if abs(float(wrap(ctx.own.psi - ref))) <= self.c["alpha_so"]:
            if self.ok_since is None:
                self.ok_since = ctx.t
            return ctx.t - self.ok_since >= self.c["t_so_s"]
        self.ok_since = None
        return False

    def _start(self, ctx, kind, name):
        c, o = self.c, ctx.own
        t = next(x for x in ctx.sc.tg if x.name == name)
        l = o.L or self.min_L
        w = l / c["l_over_w"]
        e = dict(kind=kind, name=name, phase=1, psi0=o.psi, t0=ctx.t, p0=np.array([o.x, o.y]), sailed=0.0, l=l, w=w,
                 line=bearing(np.asarray(t.p0, float)))
        if kind == "crossing":
            beta = rel_bearing(o.psi, t.p0)
            bc = o.psi + c["alpha_c1"] if beta >= c["alpha_c1"] else bearing(t.p0)
            d1 = 1.5 * c["alpha_c1"] * o.plan_U / rate_max(o, ctx.P)
            e["wp"] = e["p0"] + d1 * FWD(bc)
        if kind == "overtake":
            rho = float(wrap(np.arctan2(t.v[0], t.v[1]) - o.psi))
            e["side"] = +1 if rho <= 0 else -1                  # +1: pass on the other ship's starboard side
        self.enc, self.mode, self.ok_since = e, "manoeuvre", None
        return e

    def _ref(self, ctx):
        """Reference heading of the running manoeuvre; None when it has ended."""
        c, o, e = self.c, ctx.own, self.enc
        e["sailed"] += o.U * self.dec_s
        if ctx.t - e["t0"] > c["max_manoeuvre_min"] * 60 or not any(x.name == e["name"] for x in ctx.sc.tg):
            return None
        l, w, psi0 = e["l"], e["w"], e["psi0"]
        if e["kind"] == "head-on":
            if e["phase"] == 1:
                kind, _ = self._pred(ctx, next(x for x in ctx.sc.tg if x.name == e["name"]))
                if kind is None and e["sailed"] >= l + w:
                    e["phase"], self.ok_since = 2, None
                else:
                    return psi0 + c["alpha_h1"]
            ref = e["line"]
            return None if (self._behind(ctx, e["name"], ref, 2 * l) and self._stable(ctx, ref)) else ref
        if e["kind"] == "crossing":
            if e["phase"] == 1:
                d = e["wp"] - np.array([o.x, o.y])
                # reached within d_wp = l/2, or passed (abeam or astern): the shared dynamics, with the order delay,
                # cannot hit a 0.5 l circle exactly as the paper's MPC does, and would circle back to it
                if np.hypot(*d) > 0.5 * l and float(d @ FWD(o.psi)) > 0:
                    return bearing(d)
                e["phase"], self.ok_since = 2, None
            if e["phase"] == 2:
                ref = psi0 + np.pi / 2
                if not (self._behind(ctx, e["name"], ref, 2 * l) and self._stable(ctx, ref)):
                    return ref
                e["phase"], self.ok_since = 3, None
            ref = psi0
            return None if (self._behind(ctx, e["name"], ref, 2 * l + 2 * w) and self._stable(ctx, ref)) else ref
        if e["kind"] == "overtake":
            t = next(x for x in ctx.sc.tg if x.name == e["name"])
            psi_m = float(np.arctan2(t.v[0], t.v[1]))
            if e["phase"] == 1:
                lat = to_ego(psi_m, -np.asarray(t.p0, float))[0] * e["side"]
                if lat < 2 * l + 2 * w:
                    return psi0 + e["side"] * c["alpha_o1"]
                e["phase"], self.ok_since = 2, None
            ref = psi0
            return None if (self._behind(ctx, e["name"], ref, 2 * l) and self._stable(ctx, ref)) else ref
        return None

    # ------------------------------------------------------------------ decision
    def decide(self, ctx):
        c, o = self.c, ctx.own
        U = o.plan_U
        look = U * c["mpc_horizon_s"]
        if self.mode == "manoeuvre":
            ref = self._ref(ctx)
            if ref is not None:
                return dict(cmd=(float(wrap(ref)), U))
            self.mode, self.enc, self.since = "route", None, {}
        gw, keep = [], False
        for t in ctx.sc.tg:
            kind, tc = self._pred(ctx, t)
            if kind in ("head-on", "crossing", "overtake"):
                k0 = self.since.get(t.name)
                if k0 is None or k0[0] != kind:
                    self.since[t.name] = (kind, ctx.t)
                elif ctx.t - k0[1] >= c["t_react_s"]:
                    gw.append((tc, kind, t.name))
            else:
                self.since.pop(t.name, None)
                keep |= kind == "keep"
        if gw:
            _, kind, name = min(gw)
            self._start(ctx, kind, name)
            ref = float(wrap(self._ref(ctx) or o.psi))
            return dict(cmd=(ref, U))
        if keep:
            if self.mode != "keep":
                self.mode, self.keep_psi = "keep", o.psi
            return dict(cmd=(float(self.keep_psi), U))
        self.mode = "route"
        return dict(cmd=(route_course(o, look), U))


# ------------------------------------------------------------------ HB-PVO
TYPE = {"HEADON": "head-on", "CROSS_GIVEWAY": "crossing", "CROSS_STANDON": "crossing", "OVERTAKING": "overtaking", "OVERTAKEN": "overtaking"}


def omega(curve, kind, tcr):
    """Action response factor of HB-PVO (Eq. 6): the share of the crews that had acted at the risk tcr, for one type of encounter."""
    a, b = curve[kind]
    return float(1.0 / (1.0 + np.exp(-a * (tcr - b))))


def tcr_actions(c, kind):
    """Course changes (deg, positive = starboard) that TCR counts for one type of encounter, from the planned course."""
    a, b = c["tcr_range_deg"][kind]
    return np.arange(float(a), float(b) + 1e-9, float(c["tcr_step_deg"]))


def tcr_of(p, v_t, R, kind, psi_plan, U, c):
    """Risk TCR of one ship = dangerous actions / available actions (Li et al. 2022, Eq. 11; the paper's Fig. 5).
    Available: the courses tcr_actions around the planned course psi_plan, at the speed U. Dangerous: the velocity lies in the
    probabilistic velocity obstacle of the ship (collision probability above 1 - confidence), as the paper maps the actions
    'onto the velocity space'. p, v_t = relative position and velocity of the ship, R = its contact radius."""
    psi = psi_plan + tcr_actions(c, kind) * DEG
    t_h = c["t_horizon_min"] * 60 if c.get("t_horizon_min") else None
    return float((p_collision(p, v_t, np.c_[U * np.sin(psi), U * np.cos(psi)], R, c["sigma_v"], t_h) > 1.0 - c["confidence"]).mean())


def r_aug(d, c):
    """Contact radius with the position buffer (Eq. 10): d + z sigma_p, z = the two-sided normal quantile of the confidence."""
    return d + float(ndtri(0.5 + 0.5 * c["confidence"])) * c["sigma_p_m"]


def p_collision(p, v_t, v_own, R, sigma, t_h=None):
    """Probability that the relative velocity lies in the collision cone (Eq. 11), for own velocities v_own (n, 2).
    p = position of the other ship relative to the own ship, v_t = its velocity, R = contact radius, sigma = standard deviation
    of the relative velocity (the same in every direction, so no whitening is needed). The cone is the wedge between its two
    edge lines; with s1, s2 the signed distances of the mean relative velocity to them (positive inside),
        P = max(0, Phi(s1 / sigma) + Phi(s2 / sigma) - 1),
    which is the one-dimensional form of Eq. 13 at the nearer edge. t_h (s): a closest approach later than t_h does not count."""
    v_own = np.atleast_2d(v_own)
    D = float(np.hypot(*p))
    if D <= R:
        return np.ones(len(v_own))
    a, th = np.arctan2(p[1], p[0]), np.arcsin(R / D)                 # direction of the axis, half-angle of the cone
    n1 = np.array([np.sin(a + th), -np.cos(a + th)])                 # inward normals of the two edges
    n2 = np.array([-np.sin(a - th), np.cos(a - th)])
    w = v_own - np.asarray(v_t, float)[None, :]                      # velocity of the own ship relative to the other ship
    P = np.clip(ndtr(w @ n1 / sigma) + ndtr(w @ n2 / sigma) - 1.0, 0.0, 1.0)
    if t_h:
        ww = np.maximum((w * w).sum(1), 1e-12)
        P = np.where((w @ np.asarray(p, float)) / ww <= t_h, P, 0.0)
    return P


class HBPVO:
    """Yuan et al. 2026 (HB-PVO).

    What the method does, every 5 s (its Algorithm 1)
        1 Risk and response factor. For every ship of the scene: the risk TCR = dangerous actions / available actions (tcr_of).
          omega_k(TCR) = 1 / (1 + exp(-alpha_k (TCR - beta_k))) for the type of encounter k (Eq. 6); alpha_k, beta_k are fitted
          to the risk at which crews first acted (Eq. 4-5).
        2 Feasible commands U_feas = U_kin & V_safe & U_rule (Sec. 3.3.1).
              U_kin    courses within (largest rate of turn x 5 s) of the course ordered last, speeds between the bounds
              V_safe   collision probability at most 1 - confidence (probabilistic velocity obstacle, Eq. 10-11, p_collision):
                       the other ship's velocity is uncertain (sigma_v); its position buffer is in the contact radius (r_aug)
              U_rule   commands the rules exclude; the paper names one case: a turn to port in a head-on encounter
        3 Command = the feasible command of least cost (Eq. 12-14)
              J = omega P_collision + (1 - omega) (k1 |v_ref - v| / v_ref + k2 |course - planned course| / pi) + C_rule
        4 Check (Phase 4): the command is predicted over a horizon T_pred; if a ship then comes inside the radius, a fail-safe
          orders 'maximum deceleration or hard turn'.

    Values from the paper (its Table 1, Fig. 12): step 5 s, sigma_p 8 m, sigma_v 1 m/s, confidence 95 %, the curve (alpha, beta)
    of each type (version hbpvo_pub). From Li et al. 2022, whose risk the paper uses: TCR counts courses in steps of 1 deg.

    Left open by the paper and set here (configs/baselines.json -> hbpvo names every value)
        cost weights      k1 = k2 = 1: the two terms of Eq. 12 as they are. Of the values 0.1, 0.25, 1, 4 and 16 for k2, 1 comes
                          closest to the six closest distances the paper reports for S1-S3 (root mean square of the relative
                          differences 23 %; the others 24 to 29 %).
        rule              U_rule, while an encounter lasts: (a) no course to port of the planned course if the encounter is head-on
                          or crossing; (b) no turn back towards the planned course ('hold'). An encounter lasts from the moment the
                          planned course becomes unsafe towards a ship until the two ships open. (b) is not in the paper's text,
                          but its ship keeps the course offset until the other ship has passed in S1-S3, and without (b) the
                          closest distances of S1-S3 are 460 to 590 m (with it: 550 to 980 m; the paper: 466 to 1309 m).
                          C_rule = 0 inside U_rule.
        no feasible command   hard turn: the reachable course farthest to starboard in a head-on or crossing encounter (the ship
                          turns through the obstacle and passes astern, as the paper's ship does in its case R1), otherwise the
                          reachable course of least collision probability. If no course up to the limit is feasible: the course
                          of least collision probability on the way.
        fail-safe         T_pred = order delay + t_pred_s; of the reachable courses at the ordered speed and at the lowest speed,
                          the one that stays outside the radius with the least deviation (else the one that comes least inside)
        TCR               available actions = the courses within 90 deg of the planned course at the ordered speed, both sides;
                          dangerous = inside the probabilistic velocity obstacle (the paper maps the actions 'onto the velocity
                          space'). Li et al. 2022 count starboard only in a head-on or crossing encounter; the risk then is zero
                          once the ship has turned, which the paper's Fig. 14b and 22b do not show. One predicted track of the
                          other ship (the paper: K sampled tracks).
        several ships     omega = the largest over the ships; collision probability = 1 - prod(1 - P_i)
        own ship stand-on the paper treats the own ship as give-way; here a ship crossing from port is 'crossing', a ship that
                          overtakes the own ship is 'overtaking'
        horizon           none (Eq. 9): the scene radius bounds what the ship sees. t_horizon_min sets one.
        speed             the course is the main action (Rule 8; Li et al. 2022): the speed changes only in the fail-safe (to
                          the lowest speed of the speed column) and returns to the planned speed when that is feasible
        course limit      the ordered course stays within off_max_deg of the planned course (the action plane of this study)
        ships             the contact radius of a pair is its safe distance of configs/baselines.json (the paper: two circles of
                          200 m for small craft; 'calibrated' without values for real ships); the largest rate of turn is that of
                          the shared dynamics
        curve             version hbpvo: fitted again on the fit days of this study with the same TCR (stage compare, step curve);
                          version hbpvo_pub: the published values

    One change for the measures of this study: the paper's ship moves its order by at most (rate of turn x 5 s) per step and so
    ramps to the course of least cost. Here that ramp is run to its end at once on the present scene, and its last course is
    ordered; the ship then turns with the shared dynamics. Otherwise one turn would count as many small commands.

    How close this comes to the paper: experiments/hbpvo_original.py runs the paper's scenarios. Closest distances of S1-S3 (HB-PVO and
    its control with omega = 0.5): within -26 % to +40 % of the paper's, root mean square 23 %. The paper gives no code.
    """
    name = "hbpvo"

    def __init__(self, c, curve=None, fixed_omega=None):
        """c = its settings; curve = {type: (alpha, beta)} (default: the published one); fixed_omega = a constant response
        factor instead of the curve (the paper's control 'PVO' uses 0.5)."""
        self.c, self.curve, self.fixed = c, curve or c["curve"], fixed_omega
        self.dec_s = float(c["dec_s"])
        self.log = None                                           # set to a list: every decision adds (t, omega, largest TCR, P, state)
        self.active = set()                                       # ships of the encounters that last

    def risk(self, ctx, U_order):
        """TCR of every ship of the scene, at the speed ordered last."""
        o = ctx.own
        return [tcr_of(t.p0, t.v, r_aug(t.d, self.c), TYPE[t.role], o.plan_psi, U_order, self.c) for t in ctx.sc.tg]

    def decide(self, ctx):
        c, o, tg = self.c, ctx.own, ctx.sc.tg
        psi_last, U_last = o.last_order()
        step, lim = c["course_step_deg"] * DEG, c["off_max_deg"] * DEG
        rate = max(o.U, 0.3) / (ctx.P.kR * ctx.P.L)                # largest rate of turn (rad/s)
        n = max(1, int(np.floor(rate * self.dec_s / step + 1e-9)))
        dpsi, tol = np.arange(-n, n + 1) * step, 0.5 * step
        cost = lambda off, U: c["k1"] * np.abs(o.plan_U - U) / max(o.plan_U, 1e-6) + c["k2"] * np.abs(off) / np.pi      # Eq. 12

        def grid(psi0, us):                                      # commands within reach of the order psi0: courses x speeds, offsets from the plan
            off = wrap(psi0 + dpsi - o.plan_psi)                  # positive = starboard of the planned course
            off = np.repeat(off[np.abs(off) <= lim + tol], len(us))
            return wrap(o.plan_psi + off), np.tile(us, len(off) // len(us)), off
        if not tg:                                               # nobody in the scene: back to the plan
            return dict(cmd=(o.plan_psi, o.plan_U))
        t_h = c["t_horizon_min"] * 60 if c.get("t_horizon_min") else None
        R, eps = [r_aug(t.d, c) for t in tg], 1.0 - c["confidence"]

        def prob(psi, U):                                         # collision probability of every command, all ships together
            v = np.c_[U * np.sin(psi), U * np.cos(psi)]
            return 1.0 - np.prod([1.0 - p_collision(t.p0, t.v, v, r, c["sigma_v"], t_h) for t, r in zip(tg, R)], axis=0)
        v_plan = np.array([[o.plan_U * np.sin(o.plan_psi), o.plan_U * np.cos(o.plan_psi)]])
        for t, r in zip(tg, R):                                   # an encounter lasts from the first threat until the ships open
            if float(np.asarray(t.p0) @ (np.asarray(t.v) - o.v)) >= 0:
                self.active.discard(t.name)
            elif p_collision(t.p0, t.v, v_plan, r, c["sigma_v"], t_h)[0] > eps:
                self.active.add(t.name)
        act = [t for t in tg if t.name in self.active]
        named = any(TYPE[t.role] != "overtaking" for t in act)      # a head-on or crossing encounter lasts: the rule names starboard

        def side(off, off0):                                     # U_rule: while an encounter lasts, no turn back towards the planned course,
            if not act:                                          # and no course to port of it in a head-on or crossing encounter
                return np.ones(len(off), bool)
            ok = np.ones(len(off), bool) if not c["hold"] else (off >= off0 - tol) if off0 > tol else (off <= off0 + tol) if off0 < -tol else np.ones(len(off), bool)
            return ok & (off > -tol) if named else ok
        tcr = self.risk(ctx, U_last)
        w = self.fixed if self.fixed is not None else max(omega(self.curve, TYPE[t.role], x) for t, x in zip(tg, tcr))
        # the ship of the paper moves its order by at most (rate of turn x 5 s) per step; that ramp is run to its end on the present scene
        cmd, state, seen = (psi_last, U_last), "feasible", []
        for _ in range(int(np.ceil(2 * lim / (n * step))) + 2):
            psi, U, off = grid(cmd[0], np.unique([o.plan_U, cmd[1]]))     # the course is the main action; the speed changes in the fail-safe only
            P, eff = prob(psi, U), cost(off, U)
            rule = side(off, float(wrap(cmd[0] - o.plan_psi)))
            feas, tie = (P <= eps) & rule, -1e-9 * off            # equal commands: the one more to starboard
            if feas.any():
                i, state = int(np.argmin(np.where(feas, w * P + (1.0 - w) * eff + tie, np.inf))), "feasible"       # Eq. 14
            else:                                                # no feasible command in reach: hard turn, rule first
                pool = rule if rule.any() else np.ones(len(psi), bool)
                if named:                                        # to starboard, through the obstacle if need be
                    i = int(np.argmax(np.where(pool, wrap(psi - cmd[0]) - 1e-6 * eff, -np.inf)))
                else:                                            # towards the side of less collision probability
                    i = int(np.argmin(np.where(pool, P + 1e-9 * eff + tie, np.inf)))
                state = "hard turn"
                seen.append((float(P[i]), float(psi[i]), float(U[i])))
            new = (float(psi[i]), float(U[i]))
            if abs(float(wrap(new[0] - cmd[0]))) < 1e-9 and abs(new[1] - cmd[1]) < 1e-9:
                break
            cmd = new
        if state == "hard turn" and seen:                         # the turn ended without a feasible command: the least collision probability on its way
            _, a, b = min(seen)
            cmd = (a, b)
        # Phase 4: the command with the ship's dynamics over the order delay + t_pred_s; fail-safe = hard turn or lowest speed
        d, t_pred = np.array([t.d for t in tg])[:, None], ctx.P.delay + c["t_pred_s"]

        def gap(psi, U):                                         # predicted closest distance beyond the radius, per command
            sim = T.simulate(ctx.sc, ctx.P, ctx.init, psi, U)
            return np.where((sim["tmin"] > 0) & (sim["tmin"] <= t_pred), sim["dmin"] - d, np.inf).min(axis=0)
        g0 = gap([cmd[0]], [cmd[1]])[0]
        if g0 < 0:
            psi, U, off = grid(psi_last, np.unique([o.plan_U, U_last, min(c["speeds"]) * o.plan_U]))
            ok = side(off, float(wrap(psi_last - o.plan_psi)))
            pool = np.flatnonzero(ok) if ok.any() else np.arange(len(psi))
            g = np.minimum(gap(psi[pool], U[pool]), 0.0)         # the commands that stay outside the radius are equal: the least deviation then
            if g.max() > g0:
                k = pool[int(np.lexsort((cost(off, U)[pool], -g))[0])]
                cmd, state = (float(psi[k]), float(U[k])), "fail-safe"
        if self.log is not None:
            self.log.append((ctx.t, w, max(tcr), float(prob(np.array([cmd[0]]), np.array([cmd[1]]))[0]), state))
        return dict(cmd=cmd)


class SBMPC:
    """Johansen, Perez, Cristofaro 2016, simulation-based MPC.

    What the method does
        1 Control behaviours (Sec. III-B): course offsets -90 ... 90 deg in steps of 15 deg, times propulsion commands. Every pair is kept
          for the whole horizon. The offset is added to the line-of-sight course to the route: psi_c = psi_LOS + chi (Sec. III-C), so the
          offset 0 brings the ship back to the route without further planning.
        2 The own ship is simulated under every behaviour; the other ships go straight on (Eq. 1-2).
        3 Hazard of behaviour k (Sec. III-E):
              H_k = max_i max_t [ C_i(t) R_i(t) + kappa mu_i(t) ] + f(P, chi)
              R_i = |t - t0|^-p (d_safe / d_i(t))^q  if d_i(t) <= d_safe, else 0          collision risk
              C_i = K_coll |v_0(t) - v_i(t)|^2                                           collision cost
              mu_i = RULE14 or RULE15                                                      violation of the COLREGs
              f   = k_P (1 - P) + k_chi chi^2 + k_dP |P - P_last| + k_dchi (chi - chi_last)^2   (chi in rad)
          RULE14 = CLOSE and STARBOARD and HEAD-ON;  RULE15 = CLOSE and STARBOARD and CROSSED and not OVERTAKEN, with (Eq. 5-8)
              CLOSE      d_i <= d_close
              STARBOARD  the other ship bears to starboard of the own heading
              HEAD-ON    v_0 . v_i < -cos(22.5) |v_0||v_i|,  v_0 . L_i > cos(phi_ahead) |v_0|,  |v_i| not close to 0
              CROSSED    v_0 . v_i <  cos(68.5) |v_0||v_i|
              OVERTAKEN  v_0 . v_i >  cos(68.5) |v_0||v_i|  and the other ship is faster
        4 The behaviour of least hazard is ordered (Eq. 9); the choice is repeated every 5 s.

    Where the values come from (configs/baselines.json -> sbmpc)
        paper        offsets, repetition every 5 s, p = 1, q = 4, the angles 22.5 and 68.5 deg. It gives no other value.
        public code  asv_ctrl_sb_mpc (T. Stenersen, github.com/ingerbha/ros_asv_system), written for a small craft: phi_ahead 15 deg, kappa 2,
                     k_P 4, k_chi 1.3, k_dP 3.5, k_dchi 0.9 to starboard and 1.2 to port, d_close / d_safe = 200 m / 40 m = 5.
        set here     for ships of 100 m and more: d_safe = the safe distance of the pair of configs/baselines.json (between the reference
                     points; the paper: between the hulls); the horizon t_horizon_min (public code: 300 s; the paper: significantly longer
                     than a substantial change of course takes; experiments/tune_planners.py tries four values); k_coll 10: the risk falls with the
                     time to the event, and times are longer here. With it a pair that reaches d_safe after 10 min, closing at 12 m/s,
                     costs 2.4, more than an offset of 45 deg (1.4 with its change term) and about as much as one violation of a rule.

    Differences from the paper
        own ship     the shared response of the study instead of a 3-degree-of-freedom model; propulsion 1, 0.5 and 0 (nominal, slow, stop).
                     Full reverse is left out: the shared response has no astern speed.
        orders       the prediction starts with the order in force and lets the new one take effect after the order delay. Orders that are
                     already waiting in the delay do not enter, as for the other planners (paper of this study, Table 17).
        left out     the grounding term g (open water), the additional scenarios of Sec. IV (disturbed predictions, wind and current).
    """
    name = "sbmpc"

    def __init__(self, c):
        self.c, self.dec_s = c, float(c["dec_s"])
        chi, pr = np.meshgrid(np.radians(np.asarray(c["offsets_deg"], float)), np.asarray(c["propulsion"], float), indexing="ij")
        self.chi, self.pr = chi.ravel(), pr.ravel()                # the control behaviours; chi > 0: to starboard
        self.last = (0.0, 1.0)                                    # offset (rad) and propulsion ordered last
        self.log = None                                           # set to a list: every decision adds (t, chi in deg, P, hazard without f, f)

    def predict(self, ctx):
        """The own ship under every behaviour (K of them), at every sample (S) of the horizon: positions relative to the present one (K, S, 2),
        velocities (K, S, 2), headings (K, S; not wrapped) and times (S). Same integration as baselines.step_ship."""
        o, P, c = ctx.own, ctx.P, self.c
        dt, n = P.dt, int(round(c["t_horizon_min"] * 60 / P.dt))
        wait, every = min(int(round(P.delay / dt)), n), max(1, int(round(c["sample_s"] / dt)))
        plan, K, full = o.plan_psi, len(self.chi), 2 * np.pi
        cp, sp, per_look = np.cos(plan), np.sin(plan), 1 / max(c["route_lookahead_s"] * o.plan_U, 1.0)
        x0, y0 = plan_pos(o)
        # speed: it does not depend on the course, so its whole history is known at once; with it the response to a course order at every step
        keep, U = np.exp(-dt / (P.tau * P.L)), np.empty((n + 1, K))
        U[:wait + 1] = ctx.init.UA + (o.U - ctx.init.UA) * keep ** np.arange(wait + 1)[:, None]
        U[wait:] = self.pr * o.plan_U + (U[wait] - self.pr * o.plan_U) * keep ** np.arange(n - wait + 1)[:, None]
        Uu, go = np.maximum(U[:n], 0.3), dt * U[:n]
        share, most = 1 - np.exp(-np.minimum(Uu * (dt / (P.Tn * P.L)), dt)), Uu * (dt / (P.kR * P.L))      # share of the course error taken in one step; largest turn of one step
        least = -most
        # course: psi and the distance from the route (off, to starboard) feed back on each other through the line of sight. psi from the plan course
        psi, off, order, w = np.empty((n + 1, K)), np.empty((n + 1, K)), np.empty((n, K)), np.empty(K)
        psi[0], off[0], old = wrap(o.psi - plan), x0 * cp - y0 * sp, float(wrap(ctx.init.psiA - plan))
        for s in range(n):
            np.multiply(off[s], per_look, out=w)
            np.arctan(w, out=w)
            np.subtract(self.chi, w, out=order[s])                 # psi_LOS + chi (route_course)
            e = (order[s - wait] if s >= wait else old) - psi[s]
            e -= full * np.rint(e / full)
            e *= share[s]
            np.minimum(e, most[s], out=e)
            np.maximum(e, least[s], out=e)
            np.add(psi[s], e, out=psi[s + 1])
            np.sin(psi[s], out=w)
            np.multiply(w, go[s], out=w)
            np.add(off[s], w, out=off[s + 1])
        along = np.concatenate([np.zeros((1, K)), np.cumsum(go * np.cos(psi[:n]), axis=0)])
        i = np.arange(every, n + 1, every)
        a, b, h, v = (off[i] - off[0]).T, along[i].T, psi[i].T + plan, U[i].T
        return np.stack([a * cp + b * sp, b * cp - a * sp], axis=2), np.stack([v * np.sin(h), v * np.cos(h)], axis=2), h, i * dt

    def violation(self, r, d, v0, psi, vi, d_close):
        """RULE14 or RULE15 for one other ship. r (..., 2) = its position from the own ship, d = its distance, v0, psi = velocity and heading of the
        own ship; vi = its velocity (constant); d_close in m."""
        c = self.c
        cos = lambda deg: np.cos(np.radians(deg))
        dot, n0, ni = v0 @ vi, np.hypot(v0[..., 0], v0[..., 1]), float(np.hypot(*vi))
        close = d <= d_close
        starboard = r[..., 0] * np.cos(psi) - r[..., 1] * np.sin(psi) > 0
        ahead = (r * v0).sum(axis=-1) > cos(c["phi_ahead_deg"]) * n0 * d
        head_on = (ni > c["v_min"]) & (dot < -cos(c["phi_headon_deg"]) * n0 * ni) & ahead
        crossed = dot < cos(c["phi_cross_deg"]) * n0 * ni
        overtaken = (dot > cos(c["phi_cross_deg"]) * n0 * ni) & (ni > n0)
        return close & starboard & (head_on | (crossed & ~overtaken))

    def effort(self):
        """f(P, chi) of every behaviour: distance from the nominal behaviour and from the one ordered last."""
        c, dchi = self.c, self.chi - self.last[0]
        return (c["k_p"] * (1 - self.pr) + np.where(self.chi >= 0, c["k_chi_starboard"], c["k_chi_port"]) * self.chi ** 2 + c["k_dp"] * np.abs(self.pr - self.last[1])
                + np.where(dchi >= 0, c["k_dchi_starboard"], c["k_dchi_port"]) * dchi ** 2)

    def decide(self, ctx):
        c, o, tg = self.c, ctx.own, ctx.sc.tg
        los = route_course(o, c["route_lookahead_s"] * o.plan_U)
        if not tg:                                               # nobody in the scene: the nominal behaviour
            self.last = (0.0, 1.0)
            return dict(cmd=(los, o.plan_U))
        hazard, T, track = np.zeros(len(self.chi)), c["t_horizon_min"] * 60, None
        fast = max(float(o.U), float(o.plan_U))                   # the own ship is never faster than this
        for q in tg:                                              # a ship that stays farther than d_close adds nothing: it is passed over before the costly steps (the result is the same)
            p, vi, d_close = np.asarray(q.p0, float), np.asarray(q.v, float), max(c["close_factor"], 1.0) * q.d
            ww = float(vi @ vi)
            tc = min(max(-float(p @ vi) / ww, 0.0), T) if ww > 0 else 0.0
            if np.hypot(*(p + vi * tc)) - fast * T > d_close:      # not even if the own ship went straight to it for the whole horizon
                continue
            if track is None:
                track = self.predict(ctx)
            X, V, H, t = track
            r = p + vi * t[:, None] - X                            # (K, S, 2)
            d = np.maximum(np.hypot(r[..., 0], r[..., 1]), 1.0)
            low = d.min()
            if low > d_close:
                continue
            cost = c["kappa"] * self.violation(r, d, V, H, vi, c["close_factor"] * q.d)
            if low <= q.d:
                cost = cost + c["k_coll"] * ((V - vi) ** 2).sum(axis=-1) * np.where(d <= q.d, t ** -c["p"] * (q.d / d) ** c["q"], 0.0)
            hazard = np.maximum(hazard, cost.max(axis=1))
        f = self.effort()
        i = int(np.argmin(hazard + f))
        self.last = (float(self.chi[i]), float(self.pr[i]))
        if self.log is not None:
            self.log.append((ctx.t, float(np.degrees(self.chi[i])), float(self.pr[i]), float(hazard[i]), float(f[i])))
        return dict(cmd=(float(wrap(los + self.chi[i])), float(self.pr[i] * o.plan_U)))
