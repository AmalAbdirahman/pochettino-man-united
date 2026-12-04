"""Dixon-Coles correction: no-op at rho 0, more low-score draws for rho < 0, rho recovered from simulation."""

import numpy as np
import pytest
from scipy.stats import poisson

from pochettino_fit import dixon_coles as DC
from pochettino_fit import market as M


def test_rho_zero_is_plain_poisson() -> None:
    lh, la = np.array([[1.6, 0.9]]), np.array([[1.1, 1.3]])
    assert np.allclose(DC.wdl(lh, la, 0.0, 12), M.poisson_1x2(lh[0], la[0], 12))
    assert np.allclose(DC.tau(np.array([2]), np.array([3]), 1.5, 1.2, 0.1), 1.0)


def test_negative_rho_adds_draws() -> None:
    lh, la = np.array([[1.3]]), np.array([[1.1]])
    p0, p1 = DC.wdl(lh, la, 0.0, 12), DC.wdl(lh, la, -0.1, 12)
    assert p1[0, 1] > p0[0, 1]
    assert p1.sum() == pytest.approx(1.0)


def test_rho_is_recovered_from_simulated_scores() -> None:
    rng = np.random.default_rng(3)
    n, true = 20000, -0.1
    lh, la = rng.uniform(1.0, 1.8, n), rng.uniform(0.8, 1.4, n)
    x, y = np.empty(n, int), np.empty(n, int)
    g = np.arange(11)
    for i in range(n):
        joint = np.outer(poisson.pmf(g, lh[i]), poisson.pmf(g, la[i]))
        joint[0, 0] *= 1 - lh[i] * la[i] * true
        joint[0, 1] *= 1 + lh[i] * true
        joint[1, 0] *= 1 + la[i] * true
        joint[1, 1] *= 1 - true
        k = rng.choice(joint.size, p=(joint / joint.sum()).ravel())
        x[i], y[i] = divmod(k, g.size)
    rho = DC.estimate_rho(x, y, lh, la, np.ones(n), [-0.2, 0.15])
    assert rho == pytest.approx(true, abs=0.03)
