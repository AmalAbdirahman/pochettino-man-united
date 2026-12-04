"""xG sensitivity runs: the scale map, which rows each variant changes, and the 2026-27-only window."""

import numpy as np
import pandas as pd
import pytest

from pochettino_fit import sensitivity as Sv


def test_scale_map_matches_mean_and_spread() -> None:
    mp = Sv.ScaleMap.fit(opta=pd.Series([1.0, 2.0, 3.0]), understat=pd.Series([2.0, 4.0, 6.0]))
    assert mp.apply(np.array([2.0]))[0] == pytest.approx(4.0)
    assert mp.apply(np.array([3.0]))[0] == pytest.approx(6.0)


def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": ["tm1", "tm2", "fd3", "fd4"],
            "season": ["2025-26", "2025-26", "2026-27", "2026-27"],
            "date": pd.to_datetime(["2025-09-01", "2026-05-01", "2026-09-01", "2026-09-02"]),
            "xg_source": ["understat", None, None, "fotmob"],
            "home_npxg": [1.1, np.nan, 0.9, 1.5],
            "away_npxg": [0.7, np.nan, 1.3, 0.5],
        }
    )


def test_calibrated_rows_replace_gap_and_opta_rows_only() -> None:
    fpl = pd.DataFrame(
        {
            "match_id": ["tm2", "fd3", "fd4"],
            "home_npxg_fpl": [2.0, 1.0, 9.9],
            "away_npxg_fpl": [1.0, 1.0, 9.9],
        }
    )
    mp = Sv.ScaleMap(mean_opta=1.0, mean_understat=1.5, sd_ratio=0.5)  # x -> 1.5 + (x - 1) / 0.5
    out = Sv.calibrated(frame(), fpl, mp).set_index("match_id")
    assert out.loc["tm1", "home_npxg"] == 1.1  # Understat row untouched
    assert out.loc["tm2", "home_npxg"] == pytest.approx(3.5)  # gap filled from FPL, mapped
    assert out.loc["fd3", "away_npxg"] == pytest.approx(1.5)  # 2026-27 FPL, mapped
    assert out.loc["fd4", "home_npxg"] == pytest.approx(2.5)  # United: FotMob value, mapped


def test_window_keeps_only_matches_from_start() -> None:
    w = Sv.window(frame(), "2026-07-01")
    assert w.match_id.tolist() == ["fd3", "fd4"]
