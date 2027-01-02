"""Market ratings: score chances, odds to goal rates, the penalised fit and Dixon-Coles sampling."""

import numpy as np
import pytest
from scipy.stats import poisson

from pochettino_fit import market as M
from pochettino_fit import ratings as R


def brute(lh: float, la: float, rho: float) -> list[float]:
    g = np.arange(40)
    j = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    j[0, 0] *= 1 - lh * la * rho
    j[0, 1] *= 1 + lh * rho
    j[1, 0] *= 1 + la * rho
    j[1, 1] *= 1 - rho
    tot = g[:, None] + g[None, :]
    return [np.tril(j, -1).sum(), np.trace(j), np.triu(j, 1).sum(), j[tot > 2].sum()]


@pytest.mark.parametrize("rho", [0.0, -0.06])
def test_chances_match_brute_force(rho: float) -> None:
    for lh, la in [(1.5, 1.1), (3.2, 0.4), (0.3, 2.8)]:
        got = R.chances(np.array([lh]), np.array([la]), rho)[0]
        assert got == pytest.approx(brute(lh, la, rho), abs=1e-7)


def test_goal_rates_are_recovered_from_chances_with_and_without_totals() -> None:
    lh, la = np.array([1.5, 2.6, 0.7]), np.array([1.1, 0.6, 1.9])
    p = R.chances(lh, la, -0.06)
    over = p[:, 3].copy()
    over[1] = np.nan  # no over/under price: the 1X2 chances alone must do
    got = R.goal_rates(p[:, :3], over, -0.06)
    assert got == pytest.approx(np.stack([lh, la], 1), abs=1e-5)


def test_fast_shin_equals_the_published_method() -> None:
    odds = np.array([[2.0, 3.4, 4.0], [1.05, 15.0, 41.0], [8.7, 5.79, 1.56]])
    assert R.shin(odds) == pytest.approx(M.shin(odds), abs=1e-9)


def league(n: int, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    hi, ai = np.array([(h, a) for h in range(n) for a in range(n) if h != a]).T
    att, dfn = rng.normal(0, 0.25, n), rng.normal(0, 0.25, n)
    att, dfn = att - att.mean(), dfn - dfn.mean()
    y = np.stack([0.2 + 0.25 + att[hi] - dfn[ai], 0.2 + att[ai] - dfn[hi]], 1)
    return hi, ai, y


def test_fit_recovers_rates_and_ridge_shrinks_teams_together() -> None:
    hi, ai, y = league(8, np.random.default_rng(1))
    z = np.zeros((len(hi), 4))
    w = np.ones(len(hi))
    f = R.fit(hi, ai, y, w, z, 8, ridge=1e-6)
    assert R.log_rates(f, hi, ai, z) == pytest.approx(y, abs=1e-4)
    g = R.fit(hi, ai, y, w, z, 8, ridge=50.0)
    assert np.ptp(R.log_rates(g, hi, ai, z)[:, 0]) < np.ptp(y[:, 0])


def test_a_team_without_matches_is_rated_by_its_covariates() -> None:
    """A promoted team with no data gets the average of its kind, not an error and not zero skill."""
    hi, ai, y = league(8, np.random.default_rng(2))
    value = np.linspace(-1, 1, 9)
    y = np.stack([0.4 + 0.5 * value[hi] - 0.5 * value[ai], 0.2 + 0.5 * value[ai] - 0.5 * value[hi]], 1)
    z = np.stack([value[hi], value[ai], 0 * hi, 0 * ai], 1)
    f = R.fit(hi, ai, y, np.ones(len(hi)), z, 9, ridge=5.0)
    new = np.array([[value[8], value[0], 0, 0]])
    strong = R.log_rates(f, np.array([8]), np.array([0]), new)[0]
    assert strong[0] > strong[1] + 0.5


def test_dixon_coles_sampling_has_the_right_score_chances() -> None:
    rng = np.random.default_rng(3)
    lh, la = np.full(400_000, 1.3), np.full(400_000, 1.0)
    gh, ga = R.sample_goals(lh, la, -0.1, rng)
    want = R.chances(lh[:1], la[:1], -0.1)[0]
    got = [np.mean(gh > ga), np.mean(gh == ga), np.mean(gh < ga), np.mean(gh + ga > 2)]
    assert got == pytest.approx(want.tolist(), abs=0.003)
    assert gh.mean() == pytest.approx(1.3, abs=0.01) and ga.mean() == pytest.approx(1.0, abs=0.01)


def test_positive_rho_is_refused_when_sampling() -> None:
    with pytest.raises(ValueError):
        R.sample_goals(np.ones(1), np.ones(1), 0.1, np.random.default_rng(0))
