"""Whole-scene measures of a run, computed from tracks on a common grid of 30 s steps (numpy only, no simulation).

A track is an array (N + 1, 2): east and north in metres at the steps 0..N, nan where the ship has no position.
Between two steps that follow each other a ship goes straight; nothing is measured across a missing step.

    closest(P, Q)                closest distance of two tracks, between the steps as well (m), and its time (steps)
    passing(P, Q)                on which side Q passes P: sign of the summed change of the bearing; was the passage completed
    frechet(P, Q)                discrete Frechet distance of two point sequences (m)
    progress(P, psi, U, dt)      distance made good along the plan course / distance of the plan
    cross_track(P, psi)          largest offset from the line of the plan course through the first point (m)
    lower_tail_mean(g, w, q)     weighted mean of the lowest share q of the values (a value on the border counts with part of its weight)
    wquantile(g, w, q)           weighted quantile
    contact(P, Q, sP, sQ)        do the hulls of two ships overlap at some moment (tracks with heading, size and antenna place)
    measure(...)                 everything for one run: rows per pair, per controlled ship, and one row for the run

Three sets of pairs are kept apart (measure):
    safety       every pair with at least one controlled ship and a common step; the smallest of them is the run's whole-scene distance
    relevant     the pairs that come within `near` (1 n mile) in the reference run in which every controlled ship keeps its plan; among them,
                 the pairs with a valid sign on the crews' record are compared for the side of passing
    fixed        the conflict pairs of the result tables are not touched here (stage compare)
"""
import numpy as np

NM = 1852.0
LEVELS = (0.1, 0.2, 0.3)                                     # n mile: reference distances of the shares 'below'
NEAR = 1.0                                                   # n mile: range of the pairs compared for the side of passing
TINY = 1e-9


def _valid(P):
    return np.isfinite(P).all(axis=1)


def closest(P, Q):
    """Closest distance (m) of two tracks and the time it is first reached (steps, may lie between two steps). Every common step and
    every interval between two common steps that follow each other is checked. Returns (inf, nan, 0) without a common step.
    Third value: the number of common steps."""
    ok = _valid(P) & _valid(Q)
    if not ok.any():
        return np.inf, np.nan, 0
    r = Q - P
    d = np.where(ok, np.hypot(r[:, 0], r[:, 1]), np.inf)
    seg = ok[:-1] & ok[1:]
    r0, dr = r[:-1], r[1:] - r[:-1]
    den = (dr ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(seg & (den > 0), np.clip(-(r0 * dr).sum(axis=1) / np.where(den > 0, den, 1.0), 0.0, 1.0), 0.0)
    q = r0 + a[:, None] * dr
    db = np.where(seg, np.hypot(q[:, 0], q[:, 1]), np.inf)
    t = np.r_[np.arange(len(d), dtype=float), np.arange(len(db)) + a]                 # times of the candidates: steps, then inside the intervals
    v = np.r_[d, db]
    best = v.min()
    return float(best), float(t[v <= best + TINY].min()), int(ok.sum())


def passing(P, Q):
    """The side on which Q passes P, read in the fixed east-north frame: omega = sum of the changes of the bearing of Q seen from P
    (clockwise positive, each change wrapped to [-pi, pi)), sign = its sign. The reading is valid if the common steps are one block without
    a gap, the two ships are never at the same place and omega is not zero. completed: valid, the closest distance is reached strictly
    inside the common window, and at its end the ships move apart. Returns dict(omega, sign, valid, completed)."""
    ok = _valid(P) & _valid(Q)
    idx = np.flatnonzero(ok)
    out = dict(omega=np.nan, sign=0, valid=False, completed=False)
    if len(idx) < 2 or idx[-1] - idx[0] + 1 != len(idx):                             # no common window, or a gap inside it
        return out
    r = (Q - P)[idx]
    if (np.hypot(r[:, 0], r[:, 1]) < TINY).any():
        return out
    th = np.arctan2(r[:, 0], r[:, 1])
    om = float(((np.diff(th) + np.pi) % (2 * np.pi) - np.pi).sum())
    out.update(omega=om, sign=int(np.sign(om)) if abs(om) > TINY else 0)
    out["valid"] = out["sign"] != 0
    _, t, _ = closest(P[idx[0]:idx[-1] + 1], Q[idx[0]:idx[-1] + 1])
    out["completed"] = bool(out["valid"] and 0 < t < len(idx) - 1 and float(r[-1] @ (r[-1] - r[-2])) > 0)
    return out


def frechet(P, Q):
    """Discrete Frechet distance (m) of the point sequences P (n, 2) and Q (m, 2): the smallest, over all ways of walking both from
    start to end without stepping back, of the largest distance between the two walkers."""
    if len(P) == 0 or len(Q) == 0:
        return np.nan
    D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
    n, m = D.shape
    F = np.empty(m)                                          # one row of the table: F[j] = value for the first i points of P and j points of Q
    F[0] = D[0, 0]
    for j in range(1, m):
        F[j] = max(F[j - 1], D[0, j])
    for i in range(1, n):
        G = np.empty(m)
        G[0] = max(F[0], D[i, 0])
        Di, lo = D[i], np.minimum(F[:-1], F[1:])             # the better of 'from the row above' and 'from the diagonal'
        for j in range(1, m):
            G[j] = max(Di[j], min(lo[j - 1], G[j - 1]))
        F = G
    return float(F[-1])


L_OVER_W = 6.9                                               # length / width of a ship whose width is not known (configs/baselines.json, ism.l_over_w)


def hull(length, width, a, b, c, d):
    """Distances (m) from the AIS reference point of a ship to her bow, stern, port and starboard side. a, b, c, d = the values of the static
    AIS message; where they do not say where the antenna is (a or c is 0 or missing), the reference point is taken amidships. None: the
    length is not known."""
    z = lambda v: float(v) if v is not None and np.isfinite(float(v)) else 0.0
    a, b, c, d, length, width = z(a), z(b), z(c), z(d), z(length), z(width)
    length, width = length or a + b, width or c + d
    if length <= 0:
        return None
    width = width or length / L_OVER_W
    ab = (a, b) if a > 0 and a + b > 0 else (length / 2, length / 2)
    cd = (c, d) if c > 0 and c + d > 0 else (width / 2, width / 2)
    return ab + cd


def courses(P):
    """Direction of motion (rad, from north, clockwise) at every step of a track without a heading, from its positions."""
    v = np.diff(P[:, :2], axis=0)
    h = np.arctan2(v[:, 0], v[:, 1])
    h = np.r_[h, h[-1:]] if len(h) else np.full(len(P), np.nan)
    miss = ~np.isfinite(h)
    h[1:][miss[1:]] = h[:-1][miss[1:]]                       # the last step of a block: the direction it was reached with
    return h


def _corners(xy, h, s):
    f, r = np.c_[np.sin(h), np.cos(h)], np.c_[np.cos(h), -np.sin(h)]                  # ahead, to starboard
    return np.stack([xy + f * s[0] + r * s[3], xy + f * s[0] - r * s[2], xy - f * s[1] - r * s[2], xy - f * s[1] + r * s[3]], axis=1), f, r


def contact(P, hP, Q, hQ, sP, sQ, n=30):
    """Do two hulls overlap? P, Q: positions (N + 1, 2) of the AIS reference points; hP, hQ: headings (rad) at the same steps; sP, sQ =
    hull(...). Each hull is the rectangle around its reference point. Between two steps both ships go straight and turn evenly; every
    interval in which the reference points come close enough is read at n + 1 moments (n = 30: every second). False if a size is unknown."""
    if sP is None or sQ is None:
        return False
    reach = np.hypot(max(sP[:2]), max(sP[2:])) + np.hypot(max(sQ[:2]), max(sQ[2:]))
    ok = _valid(P) & _valid(Q) & np.isfinite(hP) & np.isfinite(hQ)
    t = np.linspace(0.0, 1.0, n + 1)
    turn = lambda a, b: a + ((b - a + np.pi) % (2 * np.pi) - np.pi) * t
    for i in np.flatnonzero(ok[:-1] & ok[1:]):
        r0, dr = Q[i] - P[i], (Q[i + 1] - P[i + 1]) - (Q[i] - P[i])
        w = float(dr @ dr)
        a = float(np.clip(-(r0 @ dr) / w, 0.0, 1.0)) if w > 0 else 0.0
        if np.hypot(*(r0 + a * dr)) > reach:
            continue
        A, fA, rA = _corners(P[i] + t[:, None] * (P[i + 1] - P[i]), turn(hP[i], hP[i + 1]), sP)
        B, fB, rB = _corners(Q[i] + t[:, None] * (Q[i + 1] - Q[i]), turn(hQ[i], hQ[i + 1]), sQ)
        apart = np.zeros(n + 1, bool)
        for ax in (fA, rA, fB, rB):                          # two rectangles are apart if one of these four directions separates them
            u, v = np.einsum("tcx,tx->tc", A, ax), np.einsum("tcx,tx->tc", B, ax)
            apart |= (u.max(1) < v.min(1)) | (v.max(1) < u.min(1))
        if not apart.all():
            return True
    return False


def block(ok):
    """First and last index of the longest block of True (the earliest of equal ones); (0, -1) if there is none."""
    best, start = (0, -1), None
    for i, v in enumerate(np.r_[ok, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return best


def progress(P, psi, U, dt):
    """Distance made good along the plan course psi (rad, clockwise from north) between the first and the last valid point, as a share
    of the distance the plan speed U (m/s) covers in that time (dt = seconds per step). Not cut to [0, 1]."""
    i = np.flatnonzero(_valid(P))
    if len(i) < 2 or U <= 0:
        return np.nan
    return float((P[i[-1]] - P[i[0]]) @ np.array([np.sin(psi), np.cos(psi)]) / (U * dt * (i[-1] - i[0])))


def progress_rel(P, K, psi):
    """Distance made good along the plan course psi by track P, as a share of the distance the same ship makes good under Keep plan
    (track K: the same start, the plan command throughout), both read between the first and the last valid point of P. 1 = no progress
    lost by the run's own commands. Reading the run against Keep plan, not against plan speed x time, takes out what every run shares:
    the speed and course response from the recorded start state to the plan. nan if K is not valid at those points or makes no headway."""
    i = np.flatnonzero(_valid(P))
    if len(i) < 2 or not (_valid(K[i[[0, -1]]]).all()):
        return np.nan
    t = np.array([np.sin(psi), np.cos(psi)])
    k = float((K[i[-1]] - K[i[0]]) @ t)
    return float((P[i[-1]] - P[i[0]]) @ t / k) if k > 0 else np.nan


def cross_track(P, psi):
    """Largest distance (m) from the straight line of the plan course through the first valid point."""
    i = np.flatnonzero(_valid(P))
    if not len(i):
        return np.nan
    return float(np.abs((P[i] - P[i[0]]) @ np.array([np.cos(psi), -np.sin(psi)])).max())


def lower_tail_mean(g, w=None, q=0.10):
    """Mean of the lowest share q of the values, by weight: the values are sorted, weight is taken from the smallest on until q of the
    total is used; the value on the border gives only the part of its weight that is still missing."""
    g = np.asarray(g, float)
    w = np.ones(len(g)) if w is None else np.asarray(w, float)
    ok = np.isfinite(g) & (w > 0)
    g, w = g[ok], w[ok]
    if not len(g):
        return np.nan
    o = np.argsort(g, kind="stable")
    g, w = g[o], w[o] / w.sum()
    take = np.clip(q - (np.cumsum(w) - w), 0.0, w)
    return float((take * g).sum() / q)


def wquantile(g, w=None, q=0.5):
    """Weighted quantile: the smallest value at which the summed weight reaches the share q."""
    g = np.asarray(g, float)
    w = np.ones(len(g)) if w is None else np.asarray(w, float)
    ok = np.isfinite(g) & (w > 0)
    g, w = g[ok], w[ok]
    if not len(g):
        return np.nan
    o = np.argsort(g, kind="stable")
    c = np.cumsum(w[o]) / w.sum()
    return float(g[o][min(int(np.searchsorted(c, q - 1e-12)), len(g) - 1)])


def reference(crew, keep, rec, near=NEAR):
    """What is fixed before any method is looked at. crew, keep: tracks of the controlled ships (n, N + 1, 2) on the record and with every
    controlled ship keeping its plan; rec: recorded tracks of the other ships (m, N + 1, 2). Returns the list of pairs (i, j): i a controlled
    ship, j a later controlled ship (j < n) or another ship (j >= n), with for every pair the closest distance of the keep run, whether the
    pair is relevant, the crews' reading of the passage, and the window of the crews' track used for the Frechet distance."""
    n, pairs = len(keep), []
    for i in range(n):
        for j in range(i + 1, n + len(rec)):
            other = lambda T: T[j] if j < n else rec[j - n]
            g, _, k = closest(keep[i], other(keep))
            c = passing(crew[i], other(crew))
            pairs.append(dict(i=i, j=j, ctrl=j < n, keep_m=g, common_keep=k, relevant=bool(g < near * NM), crew=c))
    win = [block(_valid(crew[i])) for i in range(n)]
    return dict(pairs=pairs, window=win, keep=keep)


def measure(run, ref, crew, rec, psi, U, dt=30.0):
    """One run. run: tracks of the controlled ships (n, N + 1, 2) in that run; ref = reference(...); psi, U: plan course (rad) and plan speed
    (m/s) of every controlled ship. Returns (rows of the pairs, rows of the ships, row of the run)."""
    n, N1 = len(run), run.shape[1]
    P, S = [], []
    for p in ref["pairs"]:
        i, j = p["i"], p["j"]
        Q = run[j] if j < n else rec[j - n]
        g, t, k = closest(run[i], Q)
        z = passing(run[i], Q)
        P.append(dict(i=i, j=j, ctrl=p["ctrl"], d_m=g, t_step=t, common=k, cover=k / N1, keep_m=p["keep_m"], relevant=p["relevant"],
                      omega=z["omega"], sign=z["sign"], valid=z["valid"], completed=z["completed"], crew_omega=p["crew"]["omega"], crew_sign=p["crew"]["sign"],
                      crew_valid=p["crew"]["valid"], crew_completed=p["crew"]["completed"]))
    for i in range(n):
        a, b = ref["window"][i]
        ok = b >= a and _valid(run[i][a:b + 1]).all()
        S.append(dict(i=i, frechet_m=frechet(run[i][a:b + 1], crew[i][a:b + 1]) if ok else np.nan, ref_cover=(b - a + 1) / N1 if b >= a else 0.0,
                      progress=(progress_rel(run[i], ref["keep"][i], psi[i]) if "keep" in ref else progress(run[i], psi[i], U[i], dt)),
                      progress_plan=progress(run[i], psi[i], U[i], dt), cross_m=cross_track(run[i], psi[i])))
    d = np.array([p["d_m"] for p in P]) if P else np.zeros(0)
    V = [p for p in P if p["relevant"] and p["crew_valid"]]                           # pairs compared for the side of passing
    C = [p for p in V if p["crew_completed"]]                                        # ... of which the crews completed the passage
    mean = lambda v: float(np.mean(v)) if len(v) else np.nan
    fin = lambda key: [s[key] for s in S if np.isfinite(s[key])]
    g = float(d.min()) / NM if len(d) and np.isfinite(d.min()) else np.nan
    R = dict(n_ctrl=n, n_pairs=len(P), n_measured=int(np.isfinite(d).sum()), system_min_nm=g,
             closest_pair=(lambda p: f"{p['i']}-{p['j']}")(P[int(d.argmin())]) if len(d) and np.isfinite(d.min()) else "",
             **{f"below_{x:g}": (float(g < x) if g == g else np.nan) for x in LEVELS},
             n_ref_pairs=len(V), observed_signature_agreement=mean([p["valid"] and p["sign"] == p["crew_sign"] for p in V]),
             n_ref_completed=len(C), passage_completion=mean([p["completed"] for p in C]),
             completed_same_side_rate=mean([p["completed"] and p["sign"] == p["crew_sign"] for p in C]),
             frechet_nm=mean(fin("frechet_m")) / NM, n_frechet=len(fin("frechet_m")), progress_ratio=mean(fin("progress")), progress_plan_ratio=mean(fin("progress_plan")),
             cross_track_nm=mean(fin("cross_m")) / NM, cross_track_max_nm=(max(fin("cross_m")) / NM if fin("cross_m") else np.nan))
    R["clear_and_same_side"] = R["completed_same_side_rate"] * float(g >= 0.3) if g == g and R["completed_same_side_rate"] == R["completed_same_side_rate"] else np.nan
    return P, S, R
