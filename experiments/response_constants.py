"""Constants of the ship-response model quoted in the paper (Section 4.2 and Table 1, evidence 'R').

The own ships of the study (results/<run>/encounters.parquet: own length L_own and plan speed U_plan_kn) under the response model of
TERN (configs/method.json -> response): first-order heading with time constant T = t_head L / U and a largest rate of turn
U / (k_rate L). After the order delay, a turn of TURN deg is executed with a 1 s step, and for every own ship:

    T              the yaw time constant t_head L / U (s)
    reach_2deg     time from the start of the turn until the course is 2 deg off the old course (the onset threshold), s
    settle_1deg    time from the start of the turn until the course is within 1 deg of the new course, s

The paper quotes the median own ship (189 m, 11.9 kn), the median and interquartile range of T over the own ships (36 s, 29-45 s),
and the two times of the median own ship (19 s and 58 s). The quartiles of the two times over the own ships are written as well.

This script was written for this repository from the definitions in the paper; on the encounters of the paper it gives the numbers
quoted there.

    tern experiments --only response      or      python experiments/response_constants.py
Writes results/<run>/response_constants.json and prints it.
"""
import json

import numpy as np
import pandas as pd

from _common import OUT, config                                         # noqa: F401
from tern.config import KN

TURN = 5.0                                                               # deg


def times(L, U, t_head, k_rate, turn=TURN, dt=1.0, t_max=600.0):
    """(time to 2 deg off the old course, time to within 1 deg of the new course) for one ship, in s."""
    Tp, rmax, target = max(t_head * L / U, 1.0), U / (k_rate * L), np.radians(turn)
    psi, t, reach, settle = 0.0, 0.0, None, None
    while t < t_max and (reach is None or settle is None):
        e = target - psi
        psi += np.sign(e) * min(abs(e) * (1 - np.exp(-dt / Tp)), rmax * dt)
        t += dt
        if reach is None and np.degrees(psi) >= 2.0:
            reach = t
        if settle is None and np.degrees(target - psi) <= 1.0:
            settle = t
    return reach, settle


def main(workers=1):
    r = config.M["response"]
    E = pd.read_parquet(OUT / "encounters.parquet", columns=["date", "enc", "L_own", "U_plan_kn"]).dropna()
    L, U = E["L_own"].to_numpy(float), E["U_plan_kn"].to_numpy(float) * KN
    T = r["t_head"] * L / U
    tt = np.array([times(l, u, r["t_head"], r["k_rate"]) for l, u in zip(L, U)], float)
    q = lambda v: [float(x) for x in np.nanquantile(v, [0.25, 0.5, 0.75])]
    res = dict(encounters=len(E), own_length_median_m=float(np.median(L)), own_speed_median_kn=float(np.median(E["U_plan_kn"])),
               T_s_quartiles=q(T), T_at_median_ship_s=float(r["t_head"] * np.median(L) / (np.median(E["U_plan_kn"]) * KN)),
               turn_deg=TURN, median_ship=dict(zip(("reach_2deg_s", "settle_1deg_s"), times(np.median(L), np.median(E["U_plan_kn"]) * KN, r["t_head"], r["k_rate"]))),
               reach_2deg_s_quartiles=q(tt[:, 0]), settle_1deg_s_quartiles=q(tt[:, 1]))
    (OUT / "response_constants.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
