"""
Encounter episodes of one day (M2): ship pairs with collision risk, merged per own ship.

Input tracks.parquet. Output episodes.json (all episodes, with completeness) and companions.json (removed escort runs).
An episode lasts from the first target entering risk until every target involved has passed.

    M2-1  at every time step, all pairs closer than 6 n mile (k-d tree); a pair is risky if 0 < TCPA < 20 min and
          DCPA < 1 n mile (straight-line extrapolation)
    M2-1b escort runs: within one run of consecutive risky steps, the share of steps with range < 0.15 n mile, course
          difference < 10 deg and speed difference < 15 % of the faster ship. A share >= 0.5 marks towing, berthing
          alongside, a convoy, pilot boarding or one ship with two AIS units: not an encounter, removed
    M2-2  per pair: a run of at least 3 risky steps starts an interval at its first step
    M2-3  per pair: the interval ends at the first step that starts 3 consecutive steps of moving apart; if the data
          stop before that, the interval is incomplete
    M2-4  per own ship (both ships of a pair act as own ship in turn): overlapping intervals merge into episodes
    M2-5  completeness: every pair of the episode ended; the own ship has data at every step of [start - 300 s, end];
          every target has data at every step of [start, end]
"""
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..core.dynamics import NM
from ..core.tracks import TrackStore
from ..util import log
from .clean import write_json

REASONS = {"pair_not_ended": "a pair did not end before its data stopped",
           "own_track_gap": "own ship not covered on [start - t_hist, end]",
           "target_track_gap": "a target not covered on [start, end]"}


def risk_scan(tr, c):
    """M2-1: risky (step, pair) rows."""
    tr = tr.sort_values(["k", "mmsi"]).reset_index(drop=True)
    K = tr["k"].to_numpy()
    XY = tr[["x", "y"]].to_numpy()
    V = tr[["vx", "vy"]].to_numpy()
    M = tr["mmsi"].to_numpy()
    ks, starts = np.unique(K, return_index=True)
    ends = np.r_[starts[1:], len(K)]
    r_max, d_max, t_max = c["r_max_nm"] * NM, c["d_max_nm"] * NM, c["t_max_min"] * 60
    out = []
    for k, a, b in zip(ks, starts, ends):
        if b - a < 2:
            continue
        pairs = cKDTree(XY[a:b]).query_pairs(r_max, output_type="ndarray")
        if len(pairs) == 0:
            continue
        i, j = pairs[:, 0] + a, pairs[:, 1] + a
        p, v = XY[j] - XY[i], V[j] - V[i]
        vv = np.maximum(np.sum(v * v, 1), 1e-9)
        tcpa = -np.sum(p * v, 1) / vv
        dcpa = np.hypot(p[:, 0] + v[:, 0] * tcpa, p[:, 1] + v[:, 1] * tcpa)
        risky = (tcpa > 0) & (tcpa < t_max) & (dcpa < d_max)
        if risky.any():
            ma, mb = M[i[risky]], M[j[risky]]
            out.append(pd.DataFrame({"k": k, "a": np.minimum(ma, mb), "b": np.maximum(ma, mb),
                                     "dcpa_m": dcpa[risky], "tcpa_s": tcpa[risky]}))
    if not out:
        return pd.DataFrame(columns=["k", "a", "b", "dcpa_m", "tcpa_s"])
    return pd.concat(out, ignore_index=True)


def pair_end(store, a, b, k_start, k_exit):
    """M2-3: first step after which the pair has been moving apart for k_exit steps; None if incomplete.
    Both ships take their contiguous data from k_start; the shorter length n aligns them step by step."""
    a0, a1 = store.contiguous_from(a, k_start)
    b0, b1 = store.contiguous_from(b, k_start)
    n = min(a1 - a0, b1 - b0)
    if n <= 0:
        return None
    px = store.x[b0:b0 + n] - store.x[a0:a0 + n]
    py = store.y[b0:b0 + n] - store.y[a0:a0 + n]
    vx = store.vx[b0:b0 + n] - store.vx[a0:a0 + n]
    vy = store.vy[b0:b0 + n] - store.vy[a0:a0 + n]
    passed = px * vx + py * vy > 0
    run = np.convolve(passed.astype(int), np.ones(k_exit, int), "valid") == k_exit
    if not run.any():
        return None
    return int(k_start + np.argmax(run) + k_exit - 1)


def companion(store, a, b, ks, c):
    """M2-1b: is pair (a, b) an escort on the risky steps ks? Returns (escort?, median range m, share)."""
    def locate(m):
        s0, s1 = store.index[int(m)]
        kk = store.k[s0:s1]
        pos = np.minimum(np.searchsorted(kk, ks), len(kk) - 1)
        return s0 + pos, kk[pos] == ks
    pa_, oka = locate(a)
    pb_, okb = locate(b)
    ok = oka & okb
    if not ok.any():
        return False, None, 0.0
    pa_, pb_ = pa_[ok], pb_[ok]
    rng = np.hypot(store.x[pb_] - store.x[pa_], store.y[pb_] - store.y[pa_])
    sa, sb = np.hypot(store.vx[pa_], store.vy[pa_]), np.hypot(store.vx[pb_], store.vy[pb_])
    cos_d = (store.vx[pa_] * store.vx[pb_] + store.vy[pa_] * store.vy[pb_]) / np.maximum(sa * sb, 1e-9)
    dcourse = np.degrees(np.arccos(np.clip(cos_d, -1, 1)))
    dspeed = np.abs(sa - sb) / np.maximum(np.maximum(sa, sb), 1e-9)
    close = (rng < c["companion_range_nm"] * NM) & (dcourse < c["companion_course_deg"]) & (dspeed < c["companion_speed_frac"])
    frac = float(close.mean())
    return frac >= c["companion_frac"], float(np.median(rng)), frac


def runs_of(ks):
    """Sorted time steps cut into consecutive runs: [(first step, length), ...]."""
    ks = np.asarray(ks)
    cut = np.flatnonzero(np.diff(ks) != 1) + 1
    return [(int(s[0]), len(s)) for s in np.split(ks, cut)]


def episodes_day(day_dir, cfg):
    """M2 for one day: episodes.json and companions.json from tracks.parquet. Returns the counts."""
    c = cfg["episodes"]
    dt = cfg["clean"]["dt_s"]
    tr = pd.read_parquet(os.path.join(day_dir, "tracks.parquet"))
    if tr.empty:
        write_json(os.path.join(day_dir, "episodes.json"), [])
        write_json(os.path.join(day_dir, "companions.json"), [])
        return dict(risk_rows=0, pairs=0, companions=0, episodes=0, complete=0, reasons={})
    risk = risk_scan(tr, c)                                                                   # M2-1
    store = TrackStore(tr)
    intervals = defaultdict(list)                     # own ship -> [(start, end or None, target)]
    n_pairs = 0
    A, B, Kr = risk["a"].to_numpy(), risk["b"].to_numpy(), risk["k"].to_numpy()
    order = np.lexsort((Kr, B, A))
    A, B, Kr = A[order], B[order], Kr[order]
    brk = np.flatnonzero((A[1:] != A[:-1]) | (B[1:] != B[:-1])) + 1
    bounds = list(zip(np.r_[0, brk], np.r_[brk, len(A)])) if len(A) else []
    companions = []
    use_comp = c.get("companion_frac", 0) > 0
    for s0, s1 in bounds:          # M2-2
        a, b = int(A[s0]), int(B[s0])
        last_end = -1
        for k0, n in runs_of(np.unique(Kr[s0:s1])):
            if n < c["k_enter"] or k0 <= last_end:
                continue
            if use_comp:                                                                      # M2-1b
                is_comp, med, frac = companion(store, a, b, np.arange(k0, k0 + n), c)
                if is_comp:
                    companions.append(dict(a=a, b=b, k_first=int(k0), k_last=int(k0 + n - 1), risk_steps=int(n),
                                           median_range_m=round(med, 1), close_frac=round(frac, 3)))
                    continue
            k_end = pair_end(store, a, b, k0, c["k_exit"])                                    # M2-3
            intervals[a].append((k0, k_end, b))
            intervals[b].append((k0, k_end, a))
            n_pairs += 1
            if k_end is None:
                break
            last_end = k_end
    episodes = []
    hist = int(round(c["t_hist_s"] / dt))
    for ego, ivs in intervals.items():                                                        # M2-4
        ivs.sort(key=lambda x: x[0])
        cur = None
        for s, e, t in ivs:
            e_eff = e if e is not None else 10 ** 9
            if cur and s <= cur["k_end_eff"]:
                cur["targets"].add(t)
                cur["k_end_eff"] = max(cur["k_end_eff"], e_eff)
                cur["incomplete"] |= e is None
            else:
                if cur:
                    episodes.append(cur)
                cur = dict(ego=int(ego), targets={t}, k_start=s, k_end_eff=e_eff, incomplete=e is None)
        if cur:
            episodes.append(cur)
    out = []
    for eid, ep in enumerate(episodes):   # M2-5
        ego, k0, k1 = ep["ego"], ep["k_start"], ep["k_end_eff"]
        reason = ""
        if ep["incomplete"]:
            reason = "pair_not_ended"
        elif not store.covered(ego, k0 - hist, k1):
            reason = "own_track_gap"
        elif not all(store.covered(t, k0, k1) for t in ep["targets"]):
            reason = "target_track_gap"
        out.append(dict(id=eid, ego=ego, targets=sorted(int(t) for t in ep["targets"]), k_start=int(k0),
                        k_end=(int(k1) if not ep["incomplete"] else None), complete=reason == "", reason=reason))
    write_json(os.path.join(day_dir, "episodes.json"), out)
    write_json(os.path.join(day_dir, "companions.json"), companions)
    n_ok = sum(e["complete"] for e in out)
    reasons = pd.Series([e["reason"] for e in out if e["reason"]], dtype=object).value_counts().to_dict()
    log.info(f"   M2: {len(risk)} risky rows, {n_pairs} pair intervals, {len(companions)} escort runs removed, "
        f"{len(out)} own-ship episodes, {n_ok} complete; incomplete: {reasons}")
    return dict(risk_rows=int(len(risk)), pairs=n_pairs, companions=len(companions), episodes=len(out),
                complete=n_ok, reasons=reasons)
