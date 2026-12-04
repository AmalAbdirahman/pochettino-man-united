"""Per-match penalty attempts (post-freeze, session 3).

python -m pochettino_fit.penalties   # -> data/processed/penalties.parquet, prints coverage

Attempts = penalty goals (Transfermarkt goal events marked "Penalty") + missed penalties (FPL, saves
included). Only matches the Transfermarkt events cover get a count: 2025-26 Premier League. The 2026-27 events
are not in any release we have, so those matches have no count and keep the flat penalty rate.
"""

from typing import Any

import pandas as pd

from pochettino_fit.config import ROOT, load_config


def penalty_goals(events: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Penalty goals per side for every game in `games` (zero where none)."""
    pen = events[(events.type == "Goals") & events.description.fillna("").str.contains("Penalty")]
    n = pen.groupby(["game_id", "club_id"]).size()
    out = pd.DataFrame({"match_id": "tm" + games.game_id.astype(str)})
    for side in ("home", "away"):
        keys = list(zip(games.game_id, games[f"{side}_club_id"], strict=True))
        out[f"{side}_pen_goals_tm"] = [int(n.get(k, 0)) for k in keys]
    return out


def attempts(goals: pd.DataFrame, fpl: pd.DataFrame) -> pd.DataFrame:
    """Goals plus missed, only for matches with a penalty-goal source."""
    a = goals.merge(fpl[["match_id", "home_pens_missed", "away_pens_missed"]], on="match_id")
    for side in ("home", "away"):
        a[f"{side}_pen_attempts"] = a[f"{side}_pen_goals_tm"] + a[f"{side}_pens_missed"]
    return a


def build(cfg: dict[str, Any]) -> pd.DataFrame:
    raw = ROOT / cfg["paths"]["raw"] / "transfermarkt"
    games = pd.read_csv(
        raw / "games.csv.gz", usecols=["game_id", "competition_id", "home_club_id", "away_club_id"]
    )
    games = games[games.competition_id == cfg["leagues"]["ENG"]["transfermarkt"]]
    events = pd.read_csv(raw / "game_events.csv.gz", usecols=["game_id", "type", "club_id", "description"])
    events = events[events.game_id.isin(games.game_id)]
    fpl = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "fpl_team_matches.parquet")
    return attempts(penalty_goals(events, games), fpl)


def main() -> None:
    cfg = load_config()
    a = build(cfg)
    a.to_parquet(ROOT / cfg["paths"]["processed"] / "penalties.parquet")
    m = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "matches.parquet")
    j = a.merge(m[["match_id", "season", "home_pen_goals", "away_pen_goals"]], on="match_id")
    print(j.groupby("season").size().rename("matches with a penalty count").to_string())
    both = j.dropna(subset=["home_pen_goals"])
    agree = (
        (both.home_pen_goals == both.home_pen_goals_tm) & (both.away_pen_goals == both.away_pen_goals_tm)
    ).mean()
    print(f"Transfermarkt vs Understat penalty goals, {len(both)} matches with both: {agree:.1%} agree")
    print(f"attempts per team-match: {pd.concat([j.home_pen_attempts, j.away_pen_attempts]).mean():.3f}")


if __name__ == "__main__":
    main()
