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
    """The own ship under every command (N) against every other ship (M, straight on): closest distance dmin and its time tmin (M, N), the
    relative position (rx, ry) and velocity (wx, wy) then, the passing side lab, and settle (N), the time at which the manoeuvre has ended.
    The own track does not depend on the other ships: it is integrated first, for all commands together; the distances to all ships are
    then read from it at once. A command that has settled goes on in closed form."""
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
    P0 = np.array([t.p0 for t in sc.tg], float).reshape(M, 2)
    V = np.array([t.v for t in sc.tg], float).reshape(M, 2)
    tolPsi, tolU = 3 * DEG, 0.05 * sc.U0
    Tu = P.tau * P.L
    newOrder = (np.abs(wrap(psi_cmd - init.psiA)) > tolPsi) | (np.abs(U_cmd - init.UA) > tolU)
    # ---- the own track: one row per step; a command leaves the integration at its last step (last[i]; tail: it has settled, not cut off by the window)
    alive, last, tail = np.arange(N), np.zeros(N, int), np.zeros(N, bool)
    TT, XX, YY, VX, VY = [], [], [], [], []
    ax_, ay_, vx_, vy_ = (np.zeros(N) for _ in range(4))
    s = 0
    while len(alive):
        t, rel = t0 + s * dt, s * dt
        delayed = P.dyn and rel < P.delay
        xi, yi, pi, Ui = x[alive], y[alive], psi[alive], U[alive]
        vx, vy = Ui * np.sin(pi), Ui * np.cos(pi)
        ax_[alive], ay_[alive], vx_[alive], vy_[alive] = xi, yi, vx, vy
        TT.append(t), XX.append(ax_.copy()), YY.append(ay_.copy()), VX.append(vx_.copy()), VY.append(vy_.copy())
        last[alive] = s
        if rel >= P.cpa_win:                                  # end of the observation window: no tail
            break
        if P.dyn:
            ePsi = np.abs(wrap(psi_cmd[alive] - pi))
            eU = np.abs(U_cmd[alive] - Ui)
            uns = (ePsi > tolPsi) | (eU > tolU) | (delayed & newOrder[alive])
            settle[alive[uns]] = rel + dt
            fin = ((not delayed) & (ePsi < 0.3 * DEG) & (eU < 0.01 * sc.U0)) | (rel >= tmax)
        else:
            fin = np.ones(len(alive), bool)
        if fin.any():
            tail[alive[fin]] = True
            alive = alive[~fin]
            if not len(alive):
                break
            live = ~fin
            xi, yi, pi, Ui, vx, vy = xi[live], yi[live], pi[live], Ui[live], vx[live], vy[live]
        pc = np.full(len(alive), init.psiA) if delayed else psi_cmd[alive]
        uc = np.full(len(alive), init.UA) if delayed else U_cmd[alive]
        Uu = np.maximum(Ui, 0.3)
        Tp = np.maximum(P.Tn * P.L / Uu, 1.0)
        rmax = Uu / (P.kR * P.L)
        e = wrap(pc - pi)
        step = np.sign(e) * np.minimum(np.abs(e) * (1 - np.exp(-dt / Tp)), rmax * dt)
        x[alive] = xi + dt * vx
        y[alive] = yi + dt * vy
        psi[alive] = wrap(pi + step)
        U[alive] = np.maximum(0.0, Ui + (uc - Ui) * (1 - np.exp(-dt / Tu)))
        s += 1
    if not M:
        z = np.zeros((0, N))
        return dict(dmin=z, tmin=z, rx=z, ry=z, wx=z, wy=z, lab=z.astype(int), settle=settle, t0=t0)
    # ---- closest distance along the integrated steps (the first of equal ones)
    TT, XX, YY, VX, VY = np.array(TT), np.array(XX), np.array(YY), np.array(VX), np.array(VY)
    AX = (P0[:, 0, None] + V[:, 0, None] * TT)[:, :, None] - XX          # ships x steps x commands
    AY = (P0[:, 1, None] + V[:, 1, None] * TT)[:, :, None] - YY
    d = np.hypot(AX, AY)
    d[:, np.arange(len(TT))[:, None] > last] = np.inf
    q = d.argmin(axis=1)                                      # ships x commands
    m_, n_ = np.arange(M)[:, None], np.arange(N)
    dmin, tmin = d[m_, q, n_], TT[q]
    rx, ry = AX[m_, q, n_], AY[m_, q, n_]
    wx, wy = V[:, 0, None] - VX[q, n_], V[:, 1, None] - VY[q, n_]
    # ---- closed-form straight tail (within the observation window)
    j = np.flatnonzero(tail)
    if len(j):
        tl = TT[last[j]]
        ax, ay = AX[:, last[j], j], AY[:, last[j], j]
        bx, by = V[:, 0, None] - VX[last[j], j], V[:, 1, None] - VY[last[j], j]
        vv = bx * bx + by * by
        tc = np.where(vv > 1e-12, -(ax * bx + ay * by) / np.maximum(vv, 1e-12), 0.0)
        tc = np.minimum(tc, P.cpa_win - last[j] * dt)
        ex, ey = ax + bx * tc, ay + by * tc
        dt_ = np.hypot(ex, ey)
        k, i = np.nonzero((tc > 0) & (dt_ < dmin[:, j]))
        c = j[i]
        dmin[k, c], tmin[k, c] = dt_[k, i], (tl + tc)[k, i]
        rx[k, c], ry[k, c], wx[k, c], wy[k, c] = ex[k, i], ey[k, i], bx[k, i], by[k, i]
    lab = np.where(tmin <= t0 + 1e-9, 0, np.sign(rx * wy - ry * wx)).astype(int)
    return dict(dmin=dmin, tmin=tmin, rx=rx, ry=ry, wx=wx, wy=wy, lab=lab, settle=settle, t0=t0)
