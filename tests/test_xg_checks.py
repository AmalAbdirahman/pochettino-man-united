"""xG source checks and calibration: agreement summaries and the FPL-on-Understat regression."""

import numpy as np
import pandas as pd
import pytest

from pochettino_fit import xg_checks as X


def test_agreement_summary() -> None:
    a, b = pd.Series([1.0, 2.0, 3.0]), pd.Series([1.0, 2.5, 2.0])
    s = X.agreement(a, b)
    assert s["n"] == 3 and s["mean_a"] == pytest.approx(2.0) and s["mean_b"] == pytest.approx(5.5 / 3)
    assert s["mean_abs_diff"] == pytest.approx(0.5) and s["max_abs_diff"] == pytest.approx(1.0)


def test_united_sides_pick_for_and_against() -> None:
    t = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-08-22", "2026-08-30"]),
            "home_fpl": ["Man Utd", "Arsenal"],
            "away_fpl": ["Spurs", "Man Utd"],
            "home_xg_fpl": [1.5, 2.0],
            "away_xg_fpl": [0.5, 0.25],
        }
    )
    u = X.united_sides(t, "Man Utd")
    assert u.xg_for.tolist() == [1.5, 0.25] and u.xg_against.tolist() == [0.5, 2.0]
    assert u.opponent.tolist() == ["Spurs", "Arsenal"]


def test_calibration_recovers_a_known_line() -> None:
    rng = np.random.default_rng(1)
    x = rng.gamma(2.0, 0.7, size=4000)
    y = 0.1 + 0.9 * x + rng.normal(0, 0.1, size=x.size)
    c = X.calibrate(pd.Series(y), pd.Series(x), level=0.9)
    assert c["slope"] == pytest.approx(0.9, abs=0.01) and c["intercept"] == pytest.approx(0.1, abs=0.01)
    assert c["slope_interval"][0] < 0.9 < c["slope_interval"][1] and c["n"] == 4000


def test_bootstrap_by_match_keeps_both_sides_together() -> None:
    rng = np.random.default_rng(2)
    x = rng.gamma(2.0, 0.7, size=400)
    y = 0.9 * x + rng.normal(0, 0.1, size=400)
    match = np.repeat(np.arange(200), 2)
    lo, hi = X.bootstrap_slope(pd.Series(y), pd.Series(x), match, level=0.9, draws=300, seed=1)
    assert lo < 0.9 < hi and hi - lo < 0.1


def test_pair_sides_stacks_home_and_away() -> None:
    j = pd.DataFrame(
        {
            "match_id": [7],
            "home_xg_fpl": [1.2],
            "away_xg_fpl": [0.4],
            "home_xg_us": [1.0],
            "away_xg_us": [0.5],
        }
    )
    p = X.pair_sides(j)
    assert (
        p.fpl.tolist() == [1.2, 0.4] and p.understat.tolist() == [1.0, 0.5] and p.match_id.tolist() == [7, 7]
    )


def test_scale_summary_bounds_the_slope() -> None:
    rng = np.random.default_rng(3)
    true = rng.gamma(2.0, 0.7, size=3000)
    pairs = pd.DataFrame(
        {"understat": true + rng.normal(0, 0.3, 3000), "fpl": true + rng.normal(0, 0.3, 3000)}
    )
    s = X.scale_summary(pairs)
    ols = X.calibrate(pairs.fpl, pairs.understat, 0.9)["slope"]
    assert ols < 1.0 < s["slope_from_reverse_regression"]
    assert s["sd_ratio_fpl_over_understat"] == pytest.approx(1.0, abs=0.05)
