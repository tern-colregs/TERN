"""The data module: manoeuvre onset on simulated tracks, roles of ships on the same course, the command plane."""
import numpy as np

from tern import config
from tern.data.changes import plateaus


def _track(seed, sig, turn):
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
    cm = lambda a: np.convolve(np.pad(a, 3, mode="edge"), np.ones(6) / 6, "same")[3:-3]
    vx, vy = np.gradient(cm(xg), 10), np.gradient(cm(yg), 10)
    return tg, xg, yg, np.degrees(np.arctan2(vx, vy)) % 360, np.hypot(vx, vy) / 0.5144, T[np.argmax(np.abs(psi) > np.radians(0.5))]


def test_onset_close_to_true_start():
    c = config.D["changes"]
    for sig, turn in ((3, 20), (10, 20), (5, 40)):
        lag = []
        for s in range(20):
            tg, x, y, cog, sp, t0 = _track(s, sig, turn)
            p = plateaus(cog, sp, 10, c, x, y)
            lag.append(tg[p[1]["on"]] - t0)
        assert -10 <= np.median(lag) <= 20, (sig, turn, np.median(lag))


def test_same_way_ships_are_not_crossing():
    from tern.core import Ship, colregs_role
    D = np.pi / 180
    o = Ship("o", np.array([0.0, 0.0]), 0.0, 6.0)
    assert colregs_role(o, Ship("t", np.array([600.0, 0.0]), 5 * D, 7.0)) == "OVERTAKEN"     # abeam, faster
    assert colregs_role(o, Ship("t", np.array([600.0, 0.0]), 5 * D, 5.0)) == "OVERTAKING"    # abeam, slower
    assert colregs_role(o, Ship("t", np.array([3000.0, 3000.0]), 270 * D, 6.0)) == "CROSS_GIVEWAY"


def test_command_plane_grid():
    from tern.data.command_plane import PlaneParams, grid
    ps, us = grid(PlaneParams())
    assert len(ps) == 61 and ps[0] == -90 and ps[-1] == 90
    assert len(us) == 21 and abs(us[0] - 0.2) < 1e-9 and abs(us[-1] - 1.2) < 1e-9
