"""Back-test against closing odds: finite log scores, appointment bootstrap, and scoring on shared matches."""

import numpy as np
import pandas as pd
import pytest

from pochettino_fit import odds_backtest as O


def test_floor_keeps_chances_positive_and_summing_to_one() -> None:
    q = O.floor(np.array([[1.0, 0.0, 0.0]]), 2000)
    assert (q > 0).all() and q.sum() == pytest.approx(1.0)
    assert q[0, 0] > 0.999


def test_bootstrap_over_appointments_brackets_the_mean() -> None:
    d = pd.DataFrame({"case": [0, 0, 1, 2, 2, 3], "x": [0.1, 0.3, -0.2, 0.0, 0.2, 0.1]})
    lo, hi = O.boot_diff(d, "x", 500, 1, 0.9)
    assert lo <= d.x.mean() <= hi


def test_score_uses_only_matches_with_odds_and_signs_the_difference() -> None:
    sim = pd.DataFrame(
        {
            "case": [0, 0],
            "model": ["xg_raw", "xg_raw"],
            "match_id": ["a", "b"],
            "p0": [0.5, 0.5],
            "p1": [0.25, 0.25],
            "p2": [0.25, 0.25],
            "league": "ENG",
            "season": "2020-21",
            "home_team": [1, 3],
            "away_team": [2, 4],
            "home_goals": [1, 0],
            "away_goals": [0, 0],
        }
    )
    odds = pd.DataFrame(
        {
            "league": "ENG",
            "season": "2020-21",
            "home_team": [1],
            "away_team": [2],
            **{f"pinnacle_closing_{i}": [v] for i, v in enumerate([0.8, 0.1, 0.1])},
            **{f"average_closing_{i}": [np.nan] for i in range(3)},
        }
    )
    cfg = {"backtest": {"draws": 100, "seed": 1}, "xg_calibration": {"level": 0.9}}
    r = O.score(sim, odds, cfg)["pinnacle_closing"]["xg_raw"]
    assert r["matches"] == 1  # match b has no odds
    assert r["log_loss_difference"] == pytest.approx(-np.log(0.5) + np.log(0.8))
    assert r["log_loss_difference"] > 0  # the market gave the home win more: market did better
    assert O.score(sim, odds, cfg)["average_closing"] == {}
