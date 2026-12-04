"""Planned downloads: FPL season files."""

from pochettino_fit import fetch as F
from pochettino_fit.config import load_config


def test_fpl_files_planned_per_season() -> None:
    plan = [(s, u, f) for s, u, f in F.planned_downloads(load_config()) if s == "fpl"]
    names = {f for _, _, f in plan}
    assert {"2025-26_gws_merged_gw.csv", "2026-27_fixtures.csv", "2026-27_teams.csv"} <= names
    base = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/"
    assert all(u.startswith(base) for _, u, _ in plan)
