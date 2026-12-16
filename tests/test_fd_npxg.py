"""v2 session 1: United npxG from football-data xG minus penalty xG, with a red-card flag."""

import pandas as pd
import pytest

from pochettino_fit import sources as S

U = "Man United"


def fd() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-11-08", "2026-11-22", "2026-11-28", "2026-12-05"]),
            "home": [U, "Liverpool", U, "Arsenal"],
            "away": ["Everton", U, "Brentford", "Chelsea"],
            "hg": [2, 4, 0, 1],
            "ag": [2, 0, 4, 1],
            "hxg": [1.5, 4.35, 2.39, 1.0],
            "axg": [0.9, 0.65, 2.43, 1.0],
            "hr": [0, 0, 0, 0],
            "ar": [0, 1, 0, 0],
        }
    )


def pens(rows: list[tuple]) -> pd.DataFrame:
    cols = ["date", "opponent", "venue", "pens_for", "pens_against", "source"]
    d = pd.DataFrame(rows, columns=cols)
    d["date"] = pd.to_datetime(d.date)
    return d


def test_penalty_attempts_are_subtracted_at_pen_xg_each() -> None:
    p = pens([("2026-11-08", "Everton", "home", 1, 0, "https://example.org/r1")])
    u = S.united_npxg_from_fd(fd(), p, U, pen_xg=0.79, flat_attempts=0.12)
    first = u.iloc[0]
    assert first.npxg_for == pytest.approx(1.5 - 0.79) and first.npxg_against == pytest.approx(0.9)
    assert first.npxg_basis == "exact"
    assert list(u.gameweek) == [1, 2, 3] and list(u.venue) == ["home", "away", "home"]
    assert list(u.opponent) == ["Everton", "Liverpool", "Brentford"]
    assert u.iloc[1].goals_for == 0 and u.iloc[1].goals_against == 4 and u.iloc[1].points == 0


def test_red_card_in_the_match_is_flagged() -> None:
    u = S.united_npxg_from_fd(fd(), pens([]), U, pen_xg=0.79, flat_attempts=0.12)
    assert list(u.red_card) == [False, True, False]


def test_match_without_a_penalty_record_is_estimated_not_assumed_zero() -> None:
    u = S.united_npxg_from_fd(fd(), pens([]), U, pen_xg=0.79, flat_attempts=0.12)
    row = u.iloc[2]
    assert row.npxg_basis == "estimated"
    # the flat rate, not zero, on each side; the difference is the xG difference
    assert row.npxg_for == pytest.approx(2.39 - 0.79 * 0.12)
    assert row.npxg_for - row.npxg_against == pytest.approx(2.39 - 2.43)


def test_a_zero_row_marks_a_checked_match_as_exact() -> None:
    p = pens([("2026-11-28", "Brentford", "home", 0, 0, "https://example.org/r3")])
    u = S.united_npxg_from_fd(fd(), p, U, pen_xg=0.79, flat_attempts=0.12)
    assert u.iloc[2].npxg_basis == "exact" and u.iloc[2].npxg_for == pytest.approx(2.39)


@pytest.mark.parametrize(
    "row",
    [
        ("2026-11-29", "Brentford", "home", 1, 0, "https://example.org/x"),  # no United match that day
        ("2026-11-28", "Brentford", "away", 1, 0, "https://example.org/x"),  # wrong venue
        ("2026-11-28", "Brentford", "home", 1, 0, ""),  # no source
    ],
)
def test_bad_penalty_rows_raise(row: tuple) -> None:
    with pytest.raises(ValueError):
        S.united_npxg_from_fd(fd(), pens([row]), U, pen_xg=0.79, flat_attempts=0.12)


def test_duplicate_penalty_rows_raise() -> None:
    r = ("2026-11-28", "Brentford", "home", 1, 0, "https://example.org/x")
    with pytest.raises(ValueError):
        S.united_npxg_from_fd(fd(), pens([r, r]), U, pen_xg=0.79, flat_attempts=0.12)


def test_missing_xg_raises() -> None:
    f = fd()
    f.loc[2, "hxg"] = float("nan")
    with pytest.raises(ValueError):
        S.united_npxg_from_fd(f, pens([]), U, pen_xg=0.79, flat_attempts=0.12)


def test_load_fd_season_reads_xg_and_red_cards(tmp_path) -> None:
    csv = (
        "﻿Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HxG,AxG,HR,AR\n"
        "E0,22/11/2026,Liverpool,Man United,4,0,4.35,0.65,0,1\n"
    )
    path = tmp_path / "ENG_2627.csv"
    path.write_bytes(b"\xef\xbb\xbf" + csv.encode())  # UTF-8 BOM, as in the live files
    d = S.load_fd_season(path)
    assert list(d.columns) == ["date", "home", "away", "hg", "ag", "hxg", "axg", "hr", "ar"]
    assert d.iloc[0].ar == 1 and d.iloc[0].hxg == pytest.approx(4.35)
    assert d.iloc[0].date == pd.Timestamp("2026-11-22")


def test_load_penalty_file_parses_dates(tmp_path) -> None:
    path = tmp_path / "p.csv"
    path.write_text(
        "date,opponent,venue,pens_for,pens_against,source\n2026-11-28,Brentford,home,0,1,https://x\n",
        encoding="utf-8",
    )
    p = S.load_penalty_file(path)
    assert p.iloc[0].date == pd.Timestamp("2026-11-28") and p.iloc[0].pens_against == 1
    assert S.load_penalty_file(tmp_path / "missing.csv").empty
