"""Per-match penalty attempts: Transfermarkt penalty goals plus FPL missed penalties."""

import pandas as pd

from pochettino_fit import penalties as Pn


def test_penalty_goals_by_side_from_events() -> None:
    games = pd.DataFrame({"game_id": [1, 2], "home_club_id": [10, 30], "away_club_id": [20, 10]})
    events = pd.DataFrame(
        {
            "game_id": [1, 1, 1, 2],
            "type": ["Goals", "Goals", "Cards", "Goals"],
            "club_id": [10, 10, 20, 10],
            "description": [", Penalty, 1. Goal", ", Header, 2. Goal", ", Penalty", ", Penalty, 3. Goal"],
        }
    )
    g = Pn.penalty_goals(events, games).set_index("match_id")
    assert g.loc["tm1"].tolist() == [1, 0] and g.loc["tm2"].tolist() == [0, 1]


def test_attempts_add_missed_and_keep_matches_without_penalties() -> None:
    goals = pd.DataFrame(
        {"match_id": ["tm1", "tm2"], "home_pen_goals_tm": [1, 0], "away_pen_goals_tm": [0, 0]}
    )
    fpl = pd.DataFrame(
        {"match_id": ["tm1", "tm2", "fd9"], "home_pens_missed": [1, 0, 1], "away_pens_missed": [0, 2, 0]}
    )
    a = Pn.attempts(goals, fpl).set_index("match_id")
    assert "fd9" not in a.index  # no penalty-goal source for that match: no count, not a zero
    assert a.loc["tm1", "home_pen_attempts"] == 2 and a.loc["tm1", "away_pen_attempts"] == 0
    assert a.loc["tm2", "away_pen_attempts"] == 2 and a.loc["tm2", "home_pen_attempts"] == 0
