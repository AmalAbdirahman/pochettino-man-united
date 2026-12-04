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
