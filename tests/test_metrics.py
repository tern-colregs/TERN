"""Energy distance (Szekely and Rizzo 2013): zero for the same sample, larger for a shifted one."""
import numpy as np

from tern.metrics import ci, day_sums, energy, energy_days
from tern.util import clean, quant


def test_energy_distance():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(200, 2)), rng.normal(size=(200, 2))
    assert energy(A, A) == 0
    assert 0 <= energy(A, B) < 0.05                              # same distribution: only sampling noise
    assert energy(A, B + 1.0) > 0.5                              # shifted by one standard deviation in both columns
    assert abs(energy(A, B + 1.0) - energy(B + 1.0, A)) < 1e-12


def test_energy_by_days_and_intervals():
    """The sums by day give the same energy distance as all points together; drawing the days again gives an interval around it."""
    rng = np.random.default_rng(1)
    nd = 12
    A, B = rng.normal(size=(300, 2)), rng.normal(size=(500, 2)) + 0.5
    da, db = rng.integers(0, nd, 300), rng.integers(0, nd, 500)
    W = np.vstack([np.ones(nd), rng.multinomial(nd, np.full(nd, 1 / nd), size=400)]).astype(float)
    E = energy_days(W, day_sums(A, da, B, db, nd), day_sums(A, da, A, da, nd), day_sums(B, db, B, db, nd),
                    np.bincount(da, minlength=nd).astype(float), np.bincount(db, minlength=nd).astype(float))
    assert abs(E[0] - energy(A, B)) < 1e-9
    lo, hi = ci(E[1:])
    assert lo < E[0] < hi and hi - lo < 0.5


def test_small_helpers():
    assert quant([1, 2, 3, np.nan]) == [1.5, 2.0, 2.5]
    assert clean({"a": np.float64("nan"), 1: np.int64(3), "b": [np.bool_(True), np.inf]}) == {"a": None, "1": 3, "b": [True, None]}
