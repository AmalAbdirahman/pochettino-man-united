"""Coverage: xG source per month in the forecast's strength window."""

import numpy as np
import pandas as pd

from pochettino_fit import coverage as C


def test_window_xg_by_month_splits_sources_and_gaps() -> None:
    m = pd.DataFrame(
        {
            "league": ["ENG", "ENG", "ENG", "ENG", "ESP", "ENG"],
            "date": pd.to_datetime(
                ["2026-04-01", "2026-04-20", "2026-05-10", "2026-08-20", "2026-05-01", "2025-06-01"]
            ),
            "xg_source": ["understat", None, None, None, None, "understat"],
            "home_xg_fd": [np.nan, np.nan, np.nan, 1.2, np.nan, np.nan],
        }
    )
    t = C.window_xg_by_month(m, "ENG", "2025-07-01")
    assert t.month.tolist() == ["2026-04", "2026-05", "2026-08"]
    assert t.set_index("month").loc["2026-04"].tolist() == [2, 1, 0, 0, 1]
    assert t.set_index("month").loc["2026-08", "football_data_flat_penalty"] == 1
    assert t.no_xg.sum() == 2
