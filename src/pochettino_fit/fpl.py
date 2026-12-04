"""FPL team xG per Premier League match, from the vaastav/Fantasy-Premier-League archive (local only).

python -m pochettino_fit.fpl     # -> data/processed/fpl_team_matches.parquet, prints the mapping report

FPL's per-player expected_goals (Opta; penalties included) is summed by fixture and side. Each fixture is
mapped to our match table by both club names (with the aliases in config.yaml) and a kickoff date within one
day; a score that disagrees is reported. The Premier League owns this data: raw files stay in data/raw/fpl/
and nothing here is published except our own derived figures.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from pochettino_fit.config import ROOT, load_config
from pochettino_fit.tracker import same_club

SIDES = {True: "home", False: "away"}


def team_xg(gw: pd.DataFrame, fixtures: pd.DataFrame, teams: pd.DataFrame, season: str) -> pd.DataFrame:
    """One row per finished fixture: date, FPL club names, score, team xG and missed penalties per side."""
    g = gw.groupby(["fixture", "was_home"])[["expected_goals", "penalties_missed"]].sum().unstack("was_home")
    names = teams.set_index("id").name
    f = fixtures[fixtures.finished.astype(bool)].set_index("id")
    out = pd.DataFrame(
        {
            "fixture": f.index,
            "season": season,
            "date": pd.to_datetime(f.kickoff_time).dt.tz_localize(None).dt.normalize().to_numpy(),
            "home_fpl": names.reindex(f.team_h).to_numpy(),
            "away_fpl": names.reindex(f.team_a).to_numpy(),
            "home_goals_fpl": f.team_h_score.to_numpy(),
            "away_goals_fpl": f.team_a_score.to_numpy(),
        }
    )
    for flag, side in SIDES.items():
        out[f"{side}_xg_fpl"] = g[("expected_goals", flag)].reindex(f.index).fillna(0.0).to_numpy()
        out[f"{side}_pens_missed"] = (
            g[("penalties_missed", flag)].reindex(f.index).fillna(0).astype(int).to_numpy()
        )
    return out


def same(fpl_name: str, our_name: str, aliases: dict[str, str]) -> bool:
    return same_club(aliases.get(fpl_name, fpl_name), our_name)


def find_match(r: Any, m: pd.DataFrame, aliases: dict[str, str]) -> pd.Series | None:
    near = m[(m.date - r.date).abs() <= pd.Timedelta(days=1)]
    hit = near[
        [
            same(r.home_fpl, h, aliases) and same(r.away_fpl, a, aliases)
            for h, a in zip(near.home_name, near.away_name, strict=True)
        ]
    ]
    return hit.iloc[0] if len(hit) == 1 else None


def map_to_matches(t: pd.DataFrame, m: pd.DataFrame, aliases: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    """FPL rows with our match_id; report: fixtures, mapped, score_mismatch, clean (mapped and same score)."""
    rows, mismatch = [], 0
    for r in t.itertuples():
        hit = find_match(r, m[m.season == r.season], aliases)
        if hit is None:
            continue
        agree = (hit.home_goals, hit.away_goals) == (r.home_goals_fpl, r.away_goals_fpl)
        mismatch += not agree
        rows.append({"fixture": r.fixture, "match_id": hit.match_id, "score_agrees": agree})
    mapped = t.merge(pd.DataFrame(rows, columns=["fixture", "match_id", "score_agrees"]), on="fixture")
    report = {
        "fixtures": len(t),
        "mapped": len(mapped),
        "score_mismatch": mismatch,
        "clean": int(mapped.score_agrees.sum()),
    }
    return mapped, report


def load_season(raw: Path, season: str) -> pd.DataFrame:
    rd = lambda f: pd.read_csv(raw / f"{season}_{f}")  # noqa: E731
    return team_xg(rd("gws_merged_gw.csv"), rd("fixtures.csv"), rd("teams.csv"), season)


def build(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, dict]]:
    raw = ROOT / cfg["paths"]["raw"] / "fpl"
    m = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "matches.parquet")
    m = m[m.league == "ENG"]
    parts, reports = [], {}
    for season in cfg["sources"]["fpl"]["seasons"]:
        mapped, reports[season] = map_to_matches(load_season(raw, season), m, cfg["fpl"]["aliases"])
        parts.append(mapped)
    return pd.concat(parts, ignore_index=True), reports


def main() -> None:
    cfg = load_config()
    t, reports = build(cfg)
    path = ROOT / cfg["paths"]["processed"] / "fpl_team_matches.parquet"
    t.to_parquet(path)
    for season, r in reports.items():
        print(
            f"{season}: {r['fixtures']} finished fixtures, {r['mapped']} mapped to our matches, "
            f"{r['clean']} clean (score agrees), {r['score_mismatch']} with a different score"
        )
    print("written", path)


if __name__ == "__main__":
    main()
