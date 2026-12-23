"""Manoeuvre onset on simulated AIS tracks (paper Section 4.2).

A ship at 6 m/s turns by `turn` degrees at t = 600 s (first-order heading response, rate of turn at most 0.4 deg/s). Its track is
sampled at 180 random instants over 30 min with position noise `sigma` (m), interpolated to the 10 s grid and smoothed over 60 s,
as the tracks of the study. The command plateaus are rebuilt with the rule of the data module (data/changes.py, configs/data.json),
and the onset of the turn is compared with the true start of the turn (the first instant the heading is 0.5 deg off):

    positions   onset found on a 30 s centred mean of the positions (what the study uses)
    velocities  onset found on the rate-of-turn ramp of the 60 s velocities of the tracks (the earlier rule)

For each noise level and turn: the median and the range over 20 seeds of (onset found - true start), in s.

    tern experiments --only onset      or      python experiments/onset_simulation.py
Writes results/<run>/onset_simulation.json and prints the table.
"""
import json

import numpy as np
import pandas as pd

from _common import OUT, config                                         # noqa: F401
from tern.data.changes import plateaus

SIGMAS, TURNS, SEEDS = (3, 5, 10), (10, 20, 30, 40), 20


def track(seed, sig, turn):
    rng = np.random.default_rng(seed)
    T = np.arange(0, 1800, 1.0)
    psi, r, X, Y, x, y = np.zeros_like(T), 0.0, [], [], 0.0, 0.0
    cmd = np.where(T >= 600, np.radians(turn), 0.0)
    for i in range(len(T)):
        if i:
            r = np.clip(r + ((cmd[i] - psi[i - 1]) / 40 - r) / 10, -np.radians(0.4), np.radians(0.4))
            psi[i] = psi[i - 1] + r
        x += 6 * np.sin(psi[i])
        y += 6 * np.cos(psi[i])
        X.append(x)
        Y.append(y)
    ta = np.sort(rng.uniform(0, 1800, 180))
    xa = np.interp(ta, T, X) + rng.normal(0, sig, 180)
    ya = np.interp(ta, T, Y) + rng.normal(0, sig, 180)
    tg = np.arange(10, 1790, 10.0)
    xg, yg = np.interp(tg, ta, xa), np.interp(tg, ta, ya)
    cm = lambda a: pd.Series(a).rolling(6, center=True, min_periods=1).mean().to_numpy()
    vx, vy = np.gradient(cm(xg), 10), np.gradient(cm(yg), 10)
    return tg, xg, yg, np.degrees(np.arctan2(vx, vy)) % 360, np.hypot(vx, vy) / 0.5144, T[np.argmax(np.abs(psi) > np.radians(0.5))]


def main(workers=1):
    c = config.D["changes"]
    rows = []
    for sig in SIGMAS:
        for turn in TURNS:
            new, old = [], []
            for s in range(SEEDS):
                tg, x, y, cog, sp, t0 = track(s, sig, turn)
                p1, p0 = plateaus(cog, sp, 10, c, x, y), plateaus(cog, sp, 10, c)
                if len(p1) > 1:
                    new.append(tg[p1[1]["on"]] - t0)
                if len(p0) > 1:
                    old.append(tg[p0[1]["on"]] - t0)
            rows.append(dict(sigma_m=sig, turn_deg=turn, n=len(new), positions_median_s=float(np.median(new)), positions_min_s=float(np.min(new)),
                             positions_max_s=float(np.max(new)), velocities_median_s=float(np.median(old)), velocities_min_s=float(np.min(old)),
                             velocities_max_s=float(np.max(old))))
    (OUT / "onset_simulation.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
