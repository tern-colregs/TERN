"""
The action plane used to label the command changes of the record (changes.py).

The plane is the grid of commands (course offset from the plan, speed ratio to the plan): -90 to 90 deg in steps of
3 deg, 0.2 to 1.2 in steps of 0.05. Each command is simulated with the ship response model (core/dynamics.py); a ship is
decision-relevant if keeping the plan would bring it within d_conf (0.45 n mile) within the CPA window (30 min), or if it
makes some executable command infeasible (closest distance below d_safe). The passing side of every ship under every
command (sim["lab"]) then tells whether a change of command keeps or switches the sides.

This is the part of the plane analysis that the labels need; TERN's own plane (core/plane.py) is a separate, finer grid
around the command in force.
"""
from dataclasses import dataclass

import numpy as np

from ..core.dynamics import DEG, Init, Params, Scene, simulate


@dataclass
class PlaneParams(Params):
    dmax: float = 90.0        # deg, largest course offset of the grid
    res: float = 3.0          # deg, course step of the grid
    umin: float = 0.2         # smallest speed ratio
    umax: float = 1.2         # largest speed ratio
    du: float = 0.05          # speed-ratio step
    settle_rule: bool = True  # a command counts only if it is complete before the earliest closest approach of the plan
    conflict: str = "plane"   # decision-relevant ships: "risk" (plan within d_conf) or "plane" (also an infeasible region)


def grid(P: PlaneParams):
    st = P.res
    ps = np.round(np.arange(-np.floor(P.dmax / st) * st, P.dmax + 1e-9, st), 6)
    us = [1.0]
    u = 1.0 - P.du
    while u >= P.umin - 1e-9:
        us.insert(0, round(u, 4))
        u -= P.du
    u = 1.0 + P.du
    while u <= P.umax + 1e-9:
        us.append(round(u, 4))
        u += P.du
    us = np.array(us)
    return ps, us


def plane(sc: Scene, P: PlaneParams, init: Init):
    """Simulation of every command of the grid and the decision-relevant ships (sorted by their time of closest approach
    under the plan)."""
    ps, us = grid(P)
    nP, nU = len(ps), len(us)
    PS, US = np.meshgrid(ps, us, indexing="ij")
    pc = (sc.psi0 + PS * DEG).ravel()
    uc = (US * sc.U0).ravel()
    sim = simulate(sc, P, init, pc, uc)
    i0, j1 = int(np.argmin(np.abs(ps))), int(np.argmin(np.abs(us - 1)))
    ref = i0 * nU + j1
    N = nP * nU
    M = len(sc.tg)
    dvec = np.array([t.d for t in sc.tg]).reshape(M, 1)
    safe = np.all(sim["dmin"] >= dvec, axis=0) if M else np.ones(N, bool)
    risk = [k for k in range(M) if sim["dmin"][k, ref] < sc.tg[k].dc and sim["tmin"][k, ref] > init.t + 1e-9]
    tLim = min((sim["tmin"][k, ref] - init.t for k in risk), default=np.inf)
    reach = (~np.full(N, P.dyn and P.settle_rule)) | (sim["settle"] <= tLim)
    free = safe & reach
    if P.conflict == "plane":
        varying = [k for k in range(M) if bool(((sim["dmin"][k] < sc.tg[k].d) & reach).any())]
    else:
        varying = [k for k in range(M) if P.conflict != "risk" and free.any() and len(np.unique(sim["lab"][k, free])) > 1]
    conflict = sorted(set(risk) | set(varying), key=lambda k: sim["tmin"][k, ref])
    return dict(ps=ps, us=us, nP=nP, nU=nU, sim=sim, ref=ref, conflict=conflict, tLim=tLim)


def cell(R, dpsi, u):
    """Index of the grid cell nearest to a command."""
    i = int(np.argmin(np.abs(R["ps"] - dpsi)))
    j = int(np.argmin(np.abs(R["us"] - u)))
    return i * R["nU"] + j
