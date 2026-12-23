"""
Ship response to a command and the closest approaches it gives.

Coordinates: x east, y north (m); time in s. Course psi from north, clockwise (rad); velocity v = U [sin psi, cos psi].

    simulate   the own ship executes each command through its dynamics (order delay -> first-order heading response with a
               largest rate of turn U / (kR L) -> first-order speed response); the other ships go straight on. For each
               command and each ship: closest distance d_min, its time, and the passing side L = sign(r x w) at that time
               (0 if the ships are already opening). After the command is complete both ships go straight, and the rest of
               the approach is solved in closed form.
    d_safe_m   feasibility distance (Fujii and Tanaka 1971)
"""
from dataclasses import dataclass

import numpy as np

NM, KN, DEG = 1852.0, 1852.0 / 3600.0, np.pi / 180


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ------------------------------------------------------------------ scene and response model
@dataclass
class Target:
    name: str
    p0: np.ndarray            # position at the decision instant (m, relative to own ship)
    v: np.ndarray             # velocity (m/s), constant afterwards
    L: float = 0.0
    role: str = "CROSS_STANDON"
    special: bool = False     # fishing, restricted in ability to manoeuvre, constrained by draught, ... (Rule 18)
    d: float = 0.0            # d_safe, feasibility distance (m): a command is infeasible if any predicted closest distance < d
    dc: float = None          # d_conf, relevance distance (m): ships that come within dc if the plan is kept are decision-relevant; None = d

    def __post_init__(self):
        if self.dc is None:
            self.dc = self.d


def d_safe_m(spec, L_own, L_t):
    """d_safe in metres. spec = {"mode": "fujii", "k": 3.2, "min_nm": 0.1, "length": "max"} or {"mode": "fixed", "nm": 0.3}.
    fujii: minor semi-axis 3.2 L of the domain actually achieved (Fujii & Tanaka 1971); L is the longer of the two ships
    (length = "max") or the own ship ("own"); not less than min_nm. Unknown lengths count as 0 here; encounters with unknown
    sizes are excluded in the screening."""
    if spec.get("mode") == "fixed":
        return float(spec["nm"]) * 1852.0
    L = max(L_own or 0.0, L_t or 0.0) if spec.get("length", "max") == "max" else (L_own or 0.0)
    return max(float(spec.get("k", 3.2)) * L, float(spec.get("min_nm", 0.0)) * 1852.0)


@dataclass
class Scene:
    U0: float                 # planned speed (m/s)
    psi0: float               # planned course (rad)
    tg: list
    own_special: bool = False


@dataclass
class Init:
    t: float
    x: float
    y: float
    psi: float
    U: float
    psiA: float               # command still executed during the order delay
    UA: float


@dataclass
class Params:
    L: float = 100.0
    dyn: bool = True          # False: the command is reached at once (no dynamics)
    Tn: float = 1.16          # first-order heading time constant T = Tn L / U
    kR: float = 2.5           # largest rate of turn U / (kR L)
    tau: float = 1.6          # speed time constant tau L (s)
    delay: float = 30.0       # s between the order and the start of the manoeuvre
    dt: float = 5.0           # s, integration step
    sim_max: float = 40.0     # min, longest simulation of one command
    cpa_win: float = np.inf   # s: only closest approaches within this time after the decision count


def simulate(sc: Scene, P: Params, init: Init, psi_cmd, U_cmd):
    psi_cmd = np.asarray(psi_cmd, float)
    U_cmd = np.asarray(U_cmd, float)
    N, M, dt = len(psi_cmd), len(sc.tg), P.dt
    tmax, t0 = P.sim_max * 60, init.t
    x = np.full(N, float(init.x))
    y = np.full(N, float(init.y))
    psi = np.full(N, float(init.psi))
    U = np.full(N, float(init.U))
    if not P.dyn:
        psi, U = psi_cmd.copy(), U_cmd.copy()
    settle = np.zeros(N)
    done = np.zeros(N, bool)
    dmin = np.full((M, N), np.inf)
    tmin = np.zeros((M, N))
    rx, ry, wx, wy = (np.zeros((M, N)) for _ in range(4))
    P0 = np.array([t.p0 for t in sc.tg]).reshape(M, 2)
    V = np.array([t.v for t in sc.tg]).reshape(M, 2)
    tolPsi, tolU = 3 * DEG, 0.05 * sc.U0
    Tu = P.tau * P.L
    newOrder = (np.abs(wrap(psi_cmd - init.psiA)) > tolPsi) | (np.abs(U_cmd - init.UA) > tolU)
    s = 0
    while not done.all():
        t, rel = t0 + s * dt, s * dt
        delayed = P.dyn and rel < P.delay
        idx = np.flatnonzero(~done)
        xi, yi, pi, Ui = x[idx], y[idx], psi[idx], U[idx]
        vx, vy = Ui * np.sin(pi), Ui * np.cos(pi)
        for k in range(M):
            ax = P0[k, 0] + V[k, 0] * t - xi
            ay = P0[k, 1] + V[k, 1] * t - yi
            d = np.hypot(ax, ay)
            m = d < dmin[k, idx]
            if m.any():
                j = idx[m]
                dmin[k, j], tmin[k, j] = d[m], t
                rx[k, j], ry[k, j] = ax[m], ay[m]
                wx[k, j], wy[k, j] = V[k, 0] - vx[m], V[k, 1] - vy[m]
        if rel >= P.cpa_win:                              # end of the observation window: no tail
            done[idx] = True
            break
        ePsi = np.abs(wrap(psi_cmd[idx] - pi))
        eU = np.abs(U_cmd[idx] - Ui)
        if P.dyn:
            uns = (ePsi > tolPsi) | (eU > tolU) | (delayed & newOrder[idx])
            settle[idx[uns]] = rel + dt
        if not P.dyn:
            fin = np.ones(len(idx), bool)
        else:
            fin = ((not delayed) & (ePsi < 0.3 * DEG) & (eU < 0.01 * sc.U0)) | (rel >= tmax)
        if fin.any():                                     # closed-form straight tail (within the observation window)
            j = idx[fin]
            tcap = P.cpa_win - rel
            for k in range(M):
                ax = P0[k, 0] + V[k, 0] * t - x[j]
                ay = P0[k, 1] + V[k, 1] * t - y[j]
                bx, by = V[k, 0] - vx[fin], V[k, 1] - vy[fin]
                vv = bx * bx + by * by
                tc = np.where(vv > 1e-12, -(ax * bx + ay * by) / np.maximum(vv, 1e-12), 0.0)
                tc = np.minimum(tc, tcap)
                ex, ey = ax + bx * tc, ay + by * tc
                d = np.hypot(ex, ey)
                m = (tc > 0) & (d < dmin[k, j])
                jj = j[m]
                dmin[k, jj], tmin[k, jj] = d[m], t + tc[m]
                rx[k, jj], ry[k, jj], wx[k, jj], wy[k, jj] = ex[m], ey[m], bx[m], by[m]
            done[j] = True
        live = ~fin
        if live.any():                                    # integrate one step
            j = idx[live]
            pc = np.full(len(j), init.psiA) if delayed else psi_cmd[j]
            uc = np.full(len(j), init.UA) if delayed else U_cmd[j]
            Uu = np.maximum(U[j], 0.3)
            Tp = np.maximum(P.Tn * P.L / Uu, 1.0)
            rmax = Uu / (P.kR * P.L)
            e = wrap(pc - psi[j])
            step = np.sign(e) * np.minimum(np.abs(e) * (1 - np.exp(-dt / Tp)), rmax * dt)
            x[j] += dt * vx[live]
            y[j] += dt * vy[live]
            psi[j] = wrap(psi[j] + step)
            U[j] = np.maximum(0.0, U[j] + (uc - U[j]) * (1 - np.exp(-dt / Tu)))
        s += 1
    lab = np.where(tmin <= t0 + 1e-9, 0, np.sign(rx * wy - ry * wx)).astype(int)
    return dict(dmin=dmin, tmin=tmin, rx=rx, ry=ry, wx=wx, wy=wy, lab=lab, settle=settle, t0=t0)
