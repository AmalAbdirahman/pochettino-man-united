"""Live league simulation: probability sums, the stronger team, append-only dated files, no odds published."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pochettino_fit import live as L
from pochettino_fit import ratings as R
from pochettino_fit.config import ROOT, load_config

TEAMS = [f"T{i}" for i in range(8)]
SETTINGS = {
    "half_life_days": 60,
    "ridge": 0.01,
    "rho": -0.06,
    "covariates": True,
    "strength_sd": 0.1,
    "simulations": 4000,
    "interval": 0.8,
}


def season(year: int, played: int, seed: int) -> pd.DataFrame:
    """Odds and results from known strengths: T0 is the strongest, T7 the weakest."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0.5, -0.5, 8)
    pairs = [(h, a) for h in range(8) for a in range(8) if h != a]
    rng.shuffle(pairs)
    rows = []
    for i, (h, a) in enumerate(pairs[:played]):
        lh, la = np.exp(0.35 + (s[h] - s[a]) / 1.5), np.exp(0.1 + (s[a] - s[h]) / 1.5)
        p = R.chances(np.array([lh]), np.array([la]), -0.06)[0]
        rows.append(
            {
                "date": pd.Timestamp(year, 8, 1) + pd.Timedelta(days=3 * i),
                "home": TEAMS[h],
                "away": TEAMS[a],
                "hg": int(rng.poisson(lh)),
                "ag": int(rng.poisson(la)),
                "p0": p[0],
                "p1": p[1],
                "p2": p[2],
                "over": p[3],
            }
        )
    return pd.DataFrame(rows)


def values(teams: list[str] = TEAMS) -> pd.DataFrame:
    rows = [("previous", t) for t in TEAMS] + [("current", t) for t in teams]
    return pd.DataFrame(rows, columns=["season", "team"]).assign(relative_log_value=0.0, promoted=0)


@pytest.fixture
def out() -> dict:
    return L.simulate_season(season(2025, 56, 1), season(2026, 20, 2), values(), SETTINGS, (2, 2), seed=5)


def test_every_team_and_every_position_sums_to_one(out: dict) -> None:
    pos = np.array([t["positions"] for t in out["teams"]])
    assert pos.shape == (8, 8)
    assert pos.sum(1) == pytest.approx(np.ones(8), abs=1e-9)
    assert pos.sum(0) == pytest.approx(np.ones(8), abs=1e-9)
    assert sum(t["p_title"] for t in out["teams"]) == pytest.approx(1)
    assert sum(t["p_relegation"] for t in out["teams"]) == pytest.approx(3)


def test_the_strongest_team_is_rated_best_and_most_likely_to_win(out: dict) -> None:
    """Per match still to play: points already won by luck must not hide the recovered strengths."""
    rate = {t["team"]: (t["expected_points"] - t["points"]) / (14 - t["played"]) for t in out["teams"]}
    assert max(rate, key=rate.get) == "T0"
    assert set(sorted(rate, key=rate.get)[:2]) == {"T6", "T7"}
    level = L.simulate_season(
        season(2025, 56, 1), season(2026, 8, 2).assign(hg=1, ag=1), values(), SETTINGS, (2, 2), seed=5
    )
    assert max(level["teams"], key=lambda t: t["p_title"])["team"] == "T0"


def test_points_already_won_are_kept_and_all_matches_are_played(out: dict) -> None:
    cur = season(2026, 20, 2)
    assert out["matches_played"] == 20 and out["matches_left"] == 36
    for t in out["teams"]:
        g = cur[(cur.home == t["team"]) | (cur.away == t["team"])]
        assert t["played"] == len(g)
        assert t["points"] <= t["points_80"][0] <= t["points_80"][1] <= t["points"] + 3 * (14 - len(g))


def test_points_deductions_are_applied() -> None:
    a = season(2025, 56, 1), season(2026, 20, 2), values(), SETTINGS
    plain = L.simulate_season(*a, (2, 2), seed=5)
    cut = L.simulate_season(*a, (2, 2), seed=5, deductions={"T0": 6})
    p = {t["team"]: t["points"] for t in plain["teams"]}
    c = {t["team"]: t["points"] for t in cut["teams"]}
    assert c["T0"] == p["T0"] - 6 and c["T1"] == p["T1"]


def test_same_seed_same_file() -> None:
    a = season(2025, 56, 1), season(2026, 20, 2), values(), SETTINGS
    assert L.simulate_season(*a, (2, 2), seed=5) == L.simulate_season(*a, (2, 2), seed=5)


def test_match_forecasts_stored_analytically_for_every_remaining_fixture(out: dict) -> None:
    fixtures = out["fixtures"]
    assert len(fixtures) == out["matches_left"] == 36
    assert [(f["home"], f["away"]) for f in fixtures] == sorted((f["home"], f["away"]) for f in fixtures)
    for f in fixtures:
        assert set(f) == {"home", "away", "p_home", "p_draw", "p_away"}
        probs = [f["p_home"], f["p_draw"], f["p_away"]]
        assert all(0.0 < p < 1.0 for p in probs)
        assert sum(probs) == pytest.approx(1.0, abs=1e-9)
    # analytic probabilities must not depend on the simulation RNG seed
    other = L.simulate_season(season(2025, 56, 1), season(2026, 20, 2), values(), SETTINGS, (2, 2), seed=99)
    assert other["fixtures"] == fixtures


def test_zero_remaining_fixtures_works() -> None:
    done = L.simulate_season(season(2025, 56, 1), season(2026, 56, 2), values(), SETTINGS, (2, 2), seed=5)
    assert done["matches_left"] == 0
    assert done["fixtures"] == []
    pos = np.array([t["positions"] for t in done["teams"]])
    assert pos.sum(1) == pytest.approx(np.ones(8), abs=1e-9)
    assert pos.sum(0) == pytest.approx(np.ones(8), abs=1e-9)


def test_dated_files_are_append_only(out: dict, tmp_path: Path) -> None:
    legacy = {k: v for k, v in out.items() if k != "fixtures"}
    assert L.publish(legacy, tmp_path, "2026-10-01") is not None
    first = (tmp_path / "2026-10-01.json").read_text(encoding="utf-8")
    later = out | {"matches_played": 24, "data_through": "2026-10-04"}
    with pytest.raises(FileExistsError):
        L.publish(later, tmp_path, "2026-10-01")
    assert (tmp_path / "2026-10-01.json").read_text(encoding="utf-8") == first
    # a new calendar day may publish match forecasts once even if matches_played has not moved
    assert L.publish(out, tmp_path, "2026-10-02") is not None
    assert L.publish(out, tmp_path, "2026-10-03") is None  # already has forecasts and no new result
    assert L.publish(later, tmp_path, "2026-10-05") is not None
    index = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert [r["date"] for r in index["runs"]] == ["2026-10-01", "2026-10-02", "2026-10-05"]
    assert [r.get("has_forecasts", False) for r in index["runs"]] == [False, True, True]


def test_a_team_without_a_squad_value_is_an_error() -> None:
    with pytest.raises(ValueError, match="T7"):
        L.simulate_season(
            season(2025, 56, 1), season(2026, 20, 2), values(TEAMS[:-1]), SETTINGS, (2, 2), seed=5
        )


def test_published_files_hold_no_market_data() -> None:
    d = ROOT / load_config()["live"]["dir"]
    runs = json.loads((d / "index.json").read_text(encoding="utf-8"))["runs"]
    assert runs
    for r in runs:
        f = json.loads((d / r["file"]).read_text(encoding="utf-8"))
        assert not {"matches", "odds", "ratings", "market", "market_p"} & set(f)
        for fx in f.get("fixtures", []):
            assert set(fx) == {"home", "away", "p_home", "p_draw", "p_away"}
            assert fx["p_home"] + fx["p_draw"] + fx["p_away"] == pytest.approx(1.0, abs=2e-3)
        assert len(f["teams"]) == 20
        pos = np.array([t["positions"] for t in f["teams"]])
        assert np.allclose(pos.sum(0), 1, atol=2e-3) and np.allclose(pos.sum(1), 1, atol=2e-3)
