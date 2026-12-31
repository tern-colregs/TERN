"""
HB-PVO (Yuan et al. 2026, Ocean Engineering 361, 126140) on the scenarios of its own paper: how close does the method written
here (tern.baselines.published.HBPVO) come to the numbers the paper reports?

The paper gives no code. Its Tables 2, 4 and 5 give the initial states of the scenarios S1-S3 (one other ship), M2 (three other
ships at once) and R1-R3 (states taken from AIS); its text and figures give the closest distances of HB-PVO and of its control
'PVO' (the same method with a constant response factor omega = 0.5). This script runs the same scenarios and prints paper and
repeat side by side. The scenario M1 is left out: its ships appear one after the other at times the paper does not give.

Ships of the scenarios: the own ship turns at 0.6 deg/s at most and follows an order at once (the paper: a kinematic model, its
Table 1); every pair has a contact radius of 400 m (two circles of 200 m). The other ships go straight on.
R1-R3 are a rough check only: the paper says that it 'calibrated' the ship for these cases and gives no values, and in its runs the
other ship follows its AIS track. Here the same ship as above is used, the other ship goes straight on with its first velocity, and
the own ship sees it from 6 n mile on (the scene radius of this study; the ships start 6 to 13 n mile apart).

    python experiments/hbpvo_original.py                 the table, with the values of configs/baselines.json
    python experiments/hbpvo_original.py --k2 0.5 1 2    the same for several values of the weight k2 (how it was set)
    python experiments/hbpvo_original.py --json out.json also written as a file
"""
from _common import DAYS, OUT, RESULTS, RUN, WORKERS          # noqa: E402,F401
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tern.baselines import runner as BL                                     # noqa: E402
from tern import core as T                                           # noqa: E402
from tern.baselines.published import HBPVO                                 # noqa: E402
from tern.config import B, USET                                      # noqa: E402

NM = 1852.0
ROT = 0.6                     # deg/s, the paper's Table 1
RADIUS = 400.0                # m, contact radius of a pair (the paper's safety distance)
# name: (own (x, y, vx, vy), [other ships (x, y, vx, vy)], seconds, paper: closest distance (m) of HB-PVO and of PVO per ship)
SCEN = {
    "S1 head-on":    ((0, -1500, 0, 10), [(0, 1500, 0, -10)], 600, dict(hb=[621.13], pvo=[465.61], tcr0=0.50)),
    "S2 crossing":   ((0, -1500, 0, 10), [(1500, 0, -10, 0)], 600, dict(hb=[785.82], pvo=[558.45], tcr0=0.45)),
    "S3 overtaking": ((0, -1500, 0, 12), [(0, 1000, 0, 3)], 600, dict(hb=[1308.52], pvo=[1114.77], tcr0=0.52)),
    "M2 three ships": ((0, -2000, 0, 10), [(1750, 500, -9, 3), (-2050, 650, 8, 2.5), (100, 2750, -0.5, -8.5)], 900,
                       dict(hb=[1105.0, 429.1, 924.4], pvo=None, tcr0=None)),
    "R1 crossing (AIS)":   ((0, 0, 5.40, -2.02), [(16488, -18581, -1.09, 5.08)], 4500, dict(hb=[1.091 * NM], pvo=None, crew=0.412 * NM, tcr0=None)),
    "R2 head-on (AIS)":    ((0, 0, -4.10, -3.67), [(-17101, -17202, 3.20, 3.27)], 4500, dict(hb=[1.480 * NM], pvo=None, crew=1.229 * NM, tcr0=None)),
    "R3 overtaking (AIS)": ((0, 0, -0.12, -10.03), [(421, -10597, -0.06, -6.43)], 4500, dict(hb=[1.631 * NM], pvo=None, crew=1.296 * NM, tcr0=None)),
}


def craft(name, x, y, vx, vy, ctrl=None):
    """A ship of the paper's simulation: it turns at ROT at its first speed and follows an order within one step."""
    s = BL.ship(name, x, y, np.array([vx, vy], float), 10.0, ctrl=ctrl)
    U = float(np.hypot(vx, vy))
    s.P = T.Params(L=10.0, Tn=1e-3, kR=U / (np.radians(ROT) * 10.0), tau=1e-2, delay=0.0, dt=5.0, sim_max=40.0, cpa_win=np.inf)
    return s


def run(scen, c, fixed=None):
    """One scenario with HB-PVO (fixed = None) or with a constant response factor. Returns the closest distance to every other
    ship (m), its time, the risk at the start, the mean risk and the largest distance from the first course line."""
    old, B["d_safe"] = B["d_safe"], dict(mode="fixed", nm=RADIUS / NM)
    own_safe, B["hbpvo"]["d_safe"] = B["hbpvo"].get("d_safe"), None       # the contact radius of the paper's scenarios, not the distance of our main table,
    c = dict(c, t_horizon_min=None)                                       # and no limit on the time ahead, as published
    sight = 6 * NM if scen.startswith("R") else 1e9
    try:
        own_, others, seconds, _ = SCEN[scen]
        ctrl = HBPVO(dict(c, speeds=USET.tolist()), fixed_omega=fixed)
        ctrl.log = []
        own = craft("own", *own_, ctrl=ctrl)
        ships = [own] + [craft(f"TS{i + 1}", *o) for i, o in enumerate(others)]
        dmin, tmin, dev = [np.inf] * len(others), [0.0] * len(others), 0.0
        line = np.array([np.cos(own.plan_psi), -np.sin(own.plan_psi)])            # unit vector across the first course
        for i in range(int(seconds / 5) + 1):
            t = i * 5.0
            o = ctrl.decide(BL.Ctx(own, ships[1:], t, own.P, sight))
            if o.get("cmd") is not None:
                own.order(t, *o["cmd"])
            for k, s in enumerate(ships[1:]):
                d = float(np.hypot(s.x - own.x, s.y - own.y))
                if d < dmin[k]:
                    dmin[k], tmin[k] = d, t
            dev = max(dev, abs(float(np.array([own.x - own_[0], own.y - own_[1]]) @ line)))
            for s in ships:
                BL.step_ship(s, t, 5.0, s.P)
        L = np.array([(x[1], x[2]) for x in ctrl.log]) if ctrl.log else np.zeros((1, 2))
        return dict(dmin=dmin, tmin=tmin, tcr0=float(L[0, 1]), tcr_mean=float(L[:, 1].mean()), omega_max=float(L[:, 0].max()), dev=dev,
                    states={k: int(sum(x[4] == k for x in ctrl.log)) for k in ("feasible", "hard turn", "fail-safe")})
    finally:
        B["d_safe"], B["hbpvo"]["d_safe"] = old, own_safe


def table(c):
    rows, err = [], []
    for name, (_, _, _, paper) in SCEN.items():
        hb = run(name, c)
        pvo = run(name, c, fixed=0.5) if paper["pvo"] else None
        for k, d in enumerate(hb["dmin"]):
            r = dict(scenario=name, ship=k + 1, paper_hb=paper["hb"][k], here_hb=d, paper_pvo=paper["pvo"][k] if paper["pvo"] else None,
                     here_pvo=pvo["dmin"][k] if pvo else None, tcr0_paper=paper["tcr0"], tcr0_here=hb["tcr0"], t_hb=hb["tmin"][k], states=hb["states"])
            rows.append(r)
            if name.startswith("S"):
                err += [d / paper["hb"][k] - 1, pvo["dmin"][k] / paper["pvo"][k] - 1]
    return rows, float(np.sqrt(np.mean(np.square(err))))


def show(rows, rms, c):
    f = lambda v: "      -" if v is None else f"{v:7.0f}"
    print(f"k1 = {c['k1']}, k2 = {c['k2']}, sigma_v = {c['sigma_v']} m/s, confidence = {c['confidence']}")
    print(f"{'scenario':<22}{'ship':>4}   {'HB-PVO closest distance (m)':^29}   {'PVO, omega 0.5 (m)':^21}   {'risk at start':^15}")
    print(f"{'':<22}{'':>4}   {'paper':>7} {'here':>7} {'diff':>7}       {'paper':>7} {'here':>7} {'diff':>6}   {'paper':>6} {'here':>6}")
    for r in rows:
        d1 = f"{100 * (r['here_hb'] / r['paper_hb'] - 1):+6.0f}%"
        d2 = "" if r["paper_pvo"] is None else f"{100 * (r['here_pvo'] / r['paper_pvo'] - 1):+5.0f}%"
        t0 = "     -" if r["tcr0_paper"] is None else f"{r['tcr0_paper']:6.2f}"
        print(f"{r['scenario']:<22}{r['ship']:>4}   {f(r['paper_hb'])} {f(r['here_hb'])} {d1}       {f(r['paper_pvo'])} {f(r['here_pvo'])} {d2:>6}   {t0} {r['tcr0_here']:6.2f}")
    print(f"S1-S3, six closest distances: root mean square of the relative differences {100 * rms:.1f} %")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k2", type=float, nargs="*", help="values of the weight k2 to try (default: the one of configs/baselines.json)")
    ap.add_argument("--json", help="write the rows to this file")
    o = ap.parse_args()
    out = []
    for k2 in (o.k2 or [B["hbpvo"]["k2"]]):
        c = dict(B["hbpvo"], k2=k2)
        rows, rms = table(c)
        show(rows, rms, c)
        out.append(dict(k2=k2, rms=rms, rows=rows))
        print()
    if o.json:
        Path(o.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
