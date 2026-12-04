"""FPL: player xG summed to team xG per fixture, and fixtures mapped to our match table."""

import pandas as pd
import pytest

from pochettino_fit import fpl as P


def raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teams = pd.DataFrame({"id": [1, 2, 3], "name": ["Man Utd", "Spurs", "Arsenal"]})
    fixtures = pd.DataFrame(
        {
            "id": [10, 11],
            "kickoff_time": ["2026-08-22T19:00:00Z", "2026-08-30T15:30:00Z"],
            "team_h": [1, 3],
            "team_a": [2, 1],
            "team_h_score": [2, 0],
            "team_a_score": [1, 0],
            "finished": [True, True],
        }
    )
    gw = pd.DataFrame(
        {
            "fixture": [10, 10, 10, 11, 11],
            "was_home": [True, True, False, True, False],
            "expected_goals": [0.5, 0.75, 0.25, 1.0, 0.0],
            "penalties_missed": [0, 1, 0, 0, 0],
        }
    )
    return gw, fixtures, teams


def test_team_xg_sums_players_by_side() -> None:
    t = P.team_xg(*raw(), season="2026-27")
    first = t.set_index("fixture").loc[10]
    assert first.home_xg_fpl == pytest.approx(1.25) and first.away_xg_fpl == pytest.approx(0.25)
    assert (
        first.home_pens_missed == 1
        and first.home_fpl == "Man Utd"
        and first.date == pd.Timestamp("2026-08-22")
    )
    assert t.set_index("fixture").loc[11].away_xg_fpl == 0.0


def matches() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "match_id": [100, 101],
            "league": "ENG",
            "season": "2026-27",
            "date": pd.to_datetime(["2026-08-22", "2026-08-31"]),
            "home_name": ["Manchester United", "Arsenal FC"],
            "away_name": ["Tottenham Hotspur", "Manchester United"],
            "home_goals": [2, 0],
            "away_goals": [1, 1],
        }
    )


def test_map_needs_names_and_date_and_reports_score_disagreement() -> None:
    aliases = {"Man Utd": "Manchester United", "Spurs": "Tottenham Hotspur"}
    t = P.team_xg(*raw(), season="2026-27")
    mapped, report = P.map_to_matches(t, matches(), aliases)
    assert mapped.set_index("fixture").match_id.to_dict() == {10: 100, 11: 101}  # 31 Aug is within one day
    assert report["fixtures"] == 2 and report["mapped"] == 2 and report["score_mismatch"] == 1
    assert report["clean"] == 1


def test_unknown_name_is_not_mapped() -> None:
    t = P.team_xg(*raw(), season="2026-27")
    mapped, report = P.map_to_matches(t, matches(), {})
    assert report["mapped"] == 0  # both names must match: "man utd" never matches "manchester united"
