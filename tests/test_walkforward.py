"""Walk-forward harness: no look-ahead, settings chosen on tuning seasons only, coverage of whole points."""

import numpy as np
import pandas as pd
import pytest

from pochettino_fit import walkforward as W
from pochettino_fit.config import load_config


def test_blocks_run_friday_to_monday_and_tuesday_to_thursday() -> None:
    d = pd.Series(pd.to_datetime(["2026-12-25", "2026-12-28", "2026-12-29", "2026-12-31", "2027-01-01"]))
    got = W.block_start(d).dt.strftime("%m-%d").tolist()
    assert got == ["12-25", "12-25", "12-29", "12-29", "01-01"]


def season(seed: int, n: int = 8, years: tuple[int, ...] = (2015, 2016)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for y in years:
        pairs = [(h, a) for h in range(n) for a in range(n) if h != a]
        rng.shuffle(pairs)
        for i, (h, a) in enumerate(pairs):
            p = rng.dirichlet([5, 3, 4])
            rows.append(
                {
                    "league": "ENG",
                    "sy": y,
                    "date": pd.Timestamp(y, 8, 1) + pd.Timedelta(days=7 * (i // 4)),
                    "home": f"T{h}",
                    "away": f"T{a}",
                    "hg": int(rng.poisson(1.5)),
                    "ag": int(rng.poisson(1.1)),
                    **{f"p{k}": p[k] for k in range(3)},
                    "over": 0.5,
                    "zh": 0.0,
                    "za": 0.0,
                    "ph": 0.0,
                    "pa": 0.0,
                }
            )
    m = pd.DataFrame(rows)
    m["block"] = W.block_start(m.date)
    return m


def test_a_forecast_never_sees_its_own_block_or_later() -> None:
    m = season(1)
    s = {"rho": 0.0, "half_life_days": 30, "ridge": 1.0, "covariates": True}
    base = W.forecast(m, s, [2016])
    cut = m[m.sy == 2016].block.unique()[5]
    changed = m.copy()
    late = changed.block >= cut
    changed.loc[late, ["p0", "p1", "p2"]] = [0.9, 0.06, 0.04]
    changed.loc[late, "over"] = 0.9
    new = W.forecast(changed, s, [2016])
    first = base.block <= cut
    assert np.allclose(base.loc[first, ["lh", "la"]], new.loc[first, ["lh", "la"]])
    assert not np.allclose(base.loc[~first, ["lh", "la"]], new.loc[~first, ["lh", "la"]])


def test_tuning_and_test_seasons_are_separate_and_before_the_live_season() -> None:
    wf = load_config()["live"]["walkforward"]
    assert max(wf["tuning"]) < min(wf["test"])
    assert max(wf["test"]) < 2026


def test_coverage_counts_whole_points_fairly() -> None:
    """A perfectly calibrated whole-number forecast scores its nominal level, not more."""
    rng = np.random.default_rng(4)
    draws = rng.binomial(20, 0.5, 20_000)
    actual = rng.binomial(20, 0.5, 4_000)
    fair = np.mean([W.fair_cover(draws, y, 0.8) for y in actual])
    lo, hi = np.quantile(draws, [0.1, 0.9])
    assert fair == pytest.approx(0.8, abs=0.02)
    assert np.mean((actual >= lo) & (actual <= hi)) > 0.83


def test_config_matches_what_the_harness_chose() -> None:
    import json

    from pochettino_fit.config import ROOT

    cfg = load_config()
    bt = json.loads((ROOT / cfg["paths"]["docs_data"] / "live_backtest.json").read_text(encoding="utf-8"))
    for k in ("rho", "half_life_days", "ridge", "covariates", "strength_sd"):
        assert cfg["live"][k] == bt["chosen"][k], k
