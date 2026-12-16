import numpy as np
import pandas as pd

from pochettino_fit.penalty_check import compare, team_view


def _matches(pens: list[tuple[int, int]]) -> pd.DataFrame:
    n = len(pens)
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-08-01", periods=n, freq="7D"),
            "home_team": [1] * n,
            "away_team": [2] * n,
            "home_xg": [1.5] * n,
            "away_xg": [1.0] * n,
            "home_pen_attempts": [h for h, _ in pens],
            "away_pen_attempts": [a for _, a in pens],
        }
    )


def test_team_view_subtracts_penalty_xg_per_attempt():
    tv = team_view(_matches([(1, 0), (0, 0)]), pen_xg=0.79)
    home = tv[tv.team == 1].sort_values("date")
    assert np.allclose(home.xg_diff, [0.5, 0.5])
    assert np.allclose(home.npxg_diff, [0.5 - 0.79, 0.5])
    away = tv[tv.team == 2].sort_values("date")
    assert np.allclose(away.npxg_diff, [-0.5 + 0.79, -0.5])


def test_no_penalties_means_no_flips_and_no_shift():
    r = compare(team_view(_matches([(0, 0)] * 10), 0.79), sigma=1.0, pred_sd=1.0, prior_sd=0.2, block=5)
    assert r["team_matches_with_penalty_share"] == 0
    assert r["interval_flips"] == 0
    assert r["effect_shift"]["max_abs"] == 0


def test_one_penalty_moves_the_effect_by_the_normal_update_amount():
    r = compare(
        team_view(_matches([(1, 0)] + [(0, 0)] * 4), 0.79), sigma=1.0, pred_sd=1.0, prior_sd=0.2, block=5
    )
    prec = 1 / 0.2**2 + 5 / 1.0**2
    assert np.isclose(r["effect_shift"]["max_abs"], 0.79 / prec)
    assert r["error_abs_max"] == 0.79
