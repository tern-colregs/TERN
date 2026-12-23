"""
Tracks of one day as arrays sorted by ship and time; a lookup is a binary search.
"""
import numpy as np

KN_TRACKS = 0.514444        # knot in m/s as written in the track cleaning (data/clean.py); speed_kn below uses the same
                            # value, so that the command changes found from it are those of the paper


class TrackStore:
    """Columns of tracks.parquet used: mmsi, k (time step of 10 s), seg (segment of the track), x, y (m), vx, vy (m/s).
    svx, svy = observed velocity (set_obs_window): backward mean of the last n points of the same ship and segment."""

    def __init__(self, tr):
        tr = tr.sort_values(["mmsi", "k"], kind="stable")
        for c in ("mmsi", "k", "seg", "x", "y", "vx", "vy"):
            setattr(self, c, tr[c].to_numpy())
        u, s, n = np.unique(self.mmsi, return_index=True, return_counts=True)
        self.index = {int(m): (int(a), int(a + b)) for m, a, b in zip(u, s, n)}
        self.order_k = np.argsort(self.k, kind="stable")
        ku, ks, kn = np.unique(self.k[self.order_k], return_index=True, return_counts=True)
        self.time_index = {int(k): (int(a), int(a + b)) for k, a, b in zip(ku, ks, kn)}
        self.speed_kn = np.hypot(self.vx, self.vy) / KN_TRACKS                 # course and speed from the velocity
        self.course_deg = np.degrees(np.arctan2(self.vx, self.vy)) % 360
        self.svx, self.svy = self.vx, self.vy
        self.ovx, self.ovy = self.vx, self.vy               # own-ship velocity returned by plane.Day.own (set_obs_causal changes it)
        self.n_fallback = 0

    def _runs_start(self):
        """Index of the first row of the contiguous run (same ship, same segment, k increasing by 1) of every row."""
        N = len(self.k)
        new = np.ones(N, bool)
        new[1:] = (self.mmsi[1:] != self.mmsi[:-1]) | (self.seg[1:] != self.seg[:-1]) | (np.diff(self.k) != 1)
        return np.maximum.accumulate(np.where(new, np.arange(N), 0))

    def causal_velocity(self, n, dt=10.0):
        """Velocity from the positions of the last n steps only: (p(k) - p(k - n)) / (n dt), fewer steps at the start of a run.
        The positions are those of tracks.parquet (linear interpolation between AIS reports), so no smoothed velocity enters.
        Returns (vx, vy, fallback): fallback marks the first row of a run, where the stored velocity is kept."""
        N = len(self.k)
        if N == 0:
            return self.vx, self.vy, np.zeros(0, bool)
        i = np.arange(N)
        lo = np.maximum(i - max(1, int(n)), self._runs_start())
        fb = lo == i
        span = np.where(fb, 1.0, (self.k[i] - self.k[lo]) * dt)
        vx = np.where(fb, self.vx, (self.x[i] - self.x[lo]) / span)
        vy = np.where(fb, self.vy, (self.y[i] - self.y[lo]) / span)
        return vx, vy, fb

    def set_obs_causal(self, n_other, n_own, dt=10.0):
        """Causal observation: other ships' velocity over the last n_other steps, own ship's over the last n_own steps."""
        self.svx, self.svy, fb = self.causal_velocity(n_other, dt)
        self.ovx, self.ovy, _ = self.causal_velocity(n_own, dt)
        self.n_fallback = int(fb.sum())

    def set_obs_window(self, n):
        """Observed velocity = backward mean of the last n points of the same ship and segment (fewer at the start)."""
        n = max(1, int(n))
        if n == 1:
            self.svx, self.svy = self.vx, self.vy
            return
        N = len(self.k)
        if N == 0:
            self.svx, self.svy = self.vx, self.vy
            return
        new = np.ones(N, bool)
        new[1:] = (self.mmsi[1:] != self.mmsi[:-1]) | (self.seg[1:] != self.seg[:-1]) | (np.diff(self.k) != 1)
        start = np.maximum.accumulate(np.where(new, np.arange(N), 0))
        i = np.arange(N)
        lo = np.maximum(i - n + 1, start)

        def f(a):
            cs = np.concatenate([[0.0], np.cumsum(np.asarray(a, float))])
            return (cs[i + 1] - cs[lo]) / (i + 1 - lo)
        self.svx, self.svy = f(self.vx), f(self.vy)

    def rows(self, mmsi, k0, k1):
        s, e = self.index[int(mmsi)]
        kk = self.k[s:e]
        return s + int(np.searchsorted(kk, k0, "left")), s + int(np.searchsorted(kk, k1, "right"))

    def covered(self, mmsi, k0, k1):
        """True if the ship has a point at every step of [k0, k1], all in one segment."""
        if int(mmsi) not in self.index:
            return False
        i0, i1 = self.rows(mmsi, k0, k1)
        return (i1 - i0 == k1 - k0 + 1) and i1 > i0 and self.seg[i0] == self.seg[i1 - 1]

    def contiguous_from(self, mmsi, k0):
        """(i0, i1): from k0 on, the longest run with k increasing by 1 in one segment; (0, 0) if k0 is absent."""
        s, e = self.index[int(mmsi)]
        i0 = s + int(np.searchsorted(self.k[s:e], k0, "left"))
        if i0 >= e or self.k[i0] != k0:
            return 0, 0
        kk, sg = self.k[i0:e], self.seg[i0:e]
        brk = np.flatnonzero((np.diff(kk) != 1) | (sg[1:] != sg[0]))
        return i0, (i0 + int(brk[0]) + 1) if len(brk) else e

    def snapshot(self, k):
        if int(k) not in self.time_index:
            return np.array([], int)
        a, b = self.time_index[int(k)]
        return self.order_k[a:b]
