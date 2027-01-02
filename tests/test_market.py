"""Market benchmark: margin removal, scores, goal rates from probabilities, and what is published."""

import numpy as np
import pandas as pd
import pytest

from pochettino_fit import market as M


def test_proportional_and_power_remove_the_margin() -> None:
    odds = np.array([[2.0, 3.4, 4.0], [1.3, 5.5, 11.0]])
    for p in (M.proportional(odds), M.power(odds)):
        assert np.allclose(p.sum(1), 1.0)
    # proportional keeps the ratios of 1/odds; power takes more off the longshot
    assert M.proportional(odds)[1, 0] / M.proportional(odds)[1, 2] == pytest.approx(11.0 / 1.3)
    assert M.power(odds)[1, 2] < M.proportional(odds)[1, 2]
    assert M.power(odds)[1, 0] > M.proportional(odds)[1, 0]


def test_fair_odds_are_unchanged_by_either_method() -> None:
    odds = np.array([[2.0, 4.0, 4.0]])
    assert np.allclose(M.power(odds), [[0.5, 0.25, 0.25]])
    assert np.allclose(M.proportional(odds), [[0.5, 0.25, 0.25]])


def test_scores() -> None:
    y = M.outcome(np.array([2, 1, 0]), np.array([0, 1, 3]))
    assert y.tolist() == [0, 1, 2]
    p = np.array([[1.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]])
    assert M.brier(p, np.array([0, 1])).tolist() == pytest.approx([0.0, 2 / 3])
    assert M.log_loss(p, np.array([0, 1])).tolist() == pytest.approx([0.0, np.log(3)])


def test_poisson_chances_and_their_inverse() -> None:
    p = M.poisson_1x2(np.array([1.5, 1.0]), np.array([1.0, 1.0]), 12)
    assert np.allclose(p.sum(1), 1.0)
    assert p[1, 0] == pytest.approx(p[1, 2])  # equal rates: home win as likely as away win
    rates = M.implied_rates(p, 12)
    assert rates[0] == pytest.approx([1.5, 1.0], abs=1e-4)


def test_ratings_recover_team_strengths() -> None:
    teams = ["A", "B", "C", "D"]
    att, dfn = (
        dict(zip(teams, [0.3, 0.1, -0.1, -0.3], strict=True)),
        dict(zip(teams, [0.2, 0.0, 0.0, -0.2], strict=True)),
    )
    rows, rates = [], []
    for h in teams:
        for a in teams:
            if h != a:
                rows.append({"date": pd.Timestamp("2026-10-01"), "home": h, "away": a})
                rates.append([np.exp(0.2 + 0.25 + att[h] - dfn[a]), np.exp(0.2 + att[a] - dfn[h])])
    r = M.fit_ratings(pd.DataFrame(rows), np.array(rates), pd.Timestamp("2026-10-02"), 180)
    assert M.predict_rates(r, "A", "D") == pytest.approx(tuple(rates[2]), rel=1e-6)


def test_points_distribution_is_exact() -> None:
    d = M.points_distribution(np.array([[0.5, 0.25, 0.25], [1.0, 0.0, 0.0]]))
    assert d.sum() == pytest.approx(1.0)
    assert d[3] == pytest.approx(0.25) and d[4] == pytest.approx(0.25) and d[6] == pytest.approx(0.5)
    s = M.dist_summary(d, 10, [0.8])
    assert s["mean"] == pytest.approx(10 + 0.25 * 3 + 0.25 * 4 + 0.5 * 6)


def frozen() -> dict:
    fx = lambda opp, tm, venue: {  # noqa: E731
        "opponent": opp,
        "opponent_tm_id": tm,
        "venue": venue,
        "p_win_draw_loss": [0.3, 0.2, 0.5],
    }
    return {"first_league_match": "2026-11-22", "united_fixtures": [fx("Liverpool FC", 31, "away")]}


def test_tracked_match_is_in_uniteds_view_and_skips_earlier_matches() -> None:
    season = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-08", "2026-11-22"]),
            "home": ["Man United", "Liverpool"],
            "away": ["Everton", "Man United"],
            "hg": [1, 4],
            "ag": [0, 0],
            "o1": [1.8, 1.7],
            "o2": [3.6, 4.0],
            "o3": [4.5, 4.6],
        }
    )
    rows = M.tracked_matches(frozen(), season, {31: "Liverpool"}, "Man United", "proportional")
    assert len(rows) == 1
    r = rows[0]
    assert (r["goals_for"], r["goals_against"], r["points"]) == (0, 4, 0)
    assert r["market_p"][2] > r["market_p"][0]  # United away at Liverpool: loss is the favourite
    assert r["market_p"] == pytest.approx(M.proportional(np.array([[1.7, 4.0, 4.6]]))[0][::-1].tolist())
    assert r["model_log_loss"] == pytest.approx(-np.log(0.5))


def test_public_rows_carry_no_market_probabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    row = {
        "date": "2026-11-22",
        "opponent": "Liverpool FC",
        "venue": "away",
        "goals_for": 0,
        "goals_against": 4,
        "points": 0,
        "model_p": [0.3, 0.2, 0.5],
        "market_p": [0.2, 0.2, 0.6],
        "market_p_check": [0.2, 0.2, 0.6],
        **{f"{w}_{n}": 0.5 for w in ("model", "market", "market_check") for n in ("brier", "log_loss")},
    }
    monkeypatch.setattr(M, "tracked_matches", lambda *a, **k: [row])
    monkeypatch.setattr(M, "market_points", lambda *a, **k: {"final_points": {}})
    monkeypatch.setattr(
        M,
        "load_odds",
        lambda *a, **k: pd.DataFrame({"date": pd.to_datetime(["2026-11-22"]), "home": ["x"], "away": ["y"]}),
    )
    monkeypatch.setattr(M, "fd_ids", lambda cfg: {})
    monkeypatch.setattr(M, "opp_alias", lambda *a: "Liverpool")
    from pochettino_fit.config import load_config

    public, local = M.run(load_config())
    text = repr(public)
    assert "market_p" not in text and "o1" not in text
    assert "market_p" in repr(local)
    assert "running" not in public and "running" in local  # averages by match give each match away
    assert "market_log_loss" not in text and "market_brier" not in text
    assert public["matches"][0]["better_log_score"] == "tie"
