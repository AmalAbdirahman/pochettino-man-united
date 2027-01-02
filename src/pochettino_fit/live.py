"""Live Premier League season simulation (v2 session 3, 2027-01-02).

python -m pochettino_fit.live                    # docs/data/live/YYYY-MM-DD.json and index.json
python -m pochettino_fit.live --squad-values     # rebuild data/squad_values.csv (local only)

Mostly a market-based model: team ratings come from past closing odds (ratings.py), not from expected goals.
Each run refits the ratings on everything to the latest result, then plays the remaining fixtures 10,000
times. In every simulation each team's attack and defence are drawn afresh around the fitted rating (sd
live.strength_sd, chosen on past seasons by how well final points were predicted), so the ranges carry the
uncertainty about strengths as well as about results. Settings: walkforward.py, seasons before 2026-27 only.

Ties on points are broken by goal difference, then goals scored, then at random. The league's further rules
(head-to-head points, away goals in those matches, a play-off) are not modelled.

Reads the season files the daily job already downloads; no FotMob, no FPL API. Publishes one dated file per
run with new results, never overwritten, holding league-level chances and the model's pre-match chances for
every remaining fixture: no odds, ratings or market probabilities.
"""

import argparse
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pochettino_fit import ratings as R
from pochettino_fit import season_sim as sim
from pochettino_fit.config import ROOT, load_config

SETTINGS = ("half_life_days", "ridge", "rho", "covariates", "strength_sd", "simulations", "interval")


def simulate_season(
    previous: pd.DataFrame,
    current: pd.DataFrame,
    values: pd.DataFrame,
    s: dict[str, Any],
    places: tuple[int, int],
    seed: int,
    deductions: dict[str, int] | None = None,
    bottom: int = 3,
) -> dict[str, Any]:
    """League table chances. previous, current: season rows from ratings.load_season. values: squad value
    relative to the league and promotion, per season ("previous", "current") and team. places: the two
    "top n" counts to report."""
    teams = sorted(set(current.home) | set(current.away))
    n = len(teams)
    info = {(r.season, r.team): (r.relative_log_value, float(r.promoted)) for r in values.itertuples()}
    seasons = {"previous": previous, "current": current}
    missing = [(k, t) for k, d in seasons.items() for t in sorted({*d.home, *d.away}) if (k, t) not in info]
    if missing:
        raise ValueError(f"no squad value for {missing}")
    m = pd.concat([d.assign(season=k) for k, d in seasons.items()], ignore_index=True)
    m = m[m.p0.notna()].reset_index(drop=True)
    names = sorted(set(m.home) | set(m.away) | set(teams))
    ix = {t: i for i, t in enumerate(names)}

    def covariates(season: pd.Series, home: pd.Series, away: pd.Series) -> np.ndarray:
        """Home value, away value, home promoted, away promoted, each from the match's own season."""
        if len(home) == 0:
            return np.zeros((0, R.COVARIATES))
        h, a = [np.array([info[k] for k in zip(season, side, strict=True)]) for side in (home, away)]
        return np.stack([h[:, 0], a[:, 0], h[:, 1], a[:, 1]], 1) * float(s["covariates"])

    cut = current.date.max() + pd.Timedelta(days=1)
    rates = R.goal_rates(m[["p0", "p1", "p2"]].to_numpy(float), m.over.to_numpy(float), s["rho"])
    f = R.fit(
        m.home.map(ix).to_numpy(),
        m.away.map(ix).to_numpy(),
        np.log(rates),
        R.recency((cut - m.date).dt.days.to_numpy(), s["half_life_days"]),
        covariates(m.season, m.home, m.away),
        len(names),
        s["ridge"],
    )
    pos = {t: i for i, t in enumerate(teams)}
    played = current.rename(
        columns={"home": "home_team", "away": "away_team", "hg": "home_goals", "ag": "away_goals"}
    )
    fx = sim.remaining_fixtures(played, teams).sort_values(["home_team", "away_team"]).reset_index(drop=True)
    eta = R.log_rates(
        f,
        fx.home_team.map(ix).to_numpy(int),
        fx.away_team.map(ix).to_numpy(int),
        covariates(pd.Series(["current"] * len(fx)), fx.home_team, fx.away_team),
    )
    match_p = (
        R.chances(np.exp(eta[:, 0]), np.exp(eta[:, 1]), s["rho"])[:, :3] if len(fx) else np.zeros((0, 3))
    )
    fixtures = [
        {
            "home": str(h),
            "away": str(a),
            "p_home": float(p[0]),
            "p_draw": float(p[1]),
            "p_away": float(p[2]),
        }
        for h, a, p in zip(fx.home_team, fx.away_team, match_p, strict=True)
    ]
    hi, ai = fx.home_team.map(pos).to_numpy(int), fx.away_team.map(pos).to_numpy(int)
    rng, k = np.random.default_rng(seed), s["simulations"]
    gh, ga = R.simulate(eta, hi, ai, n, s["strength_sd"], s["rho"], k, rng)
    base = sim.current_table(played, teams)
    for t, d in (deductions or {}).items():
        base["pts"][pos[t]] -= d
    tab = sim.season_table(gh, ga, hi, ai, n, base, rng.random((k, n)))
    share = np.stack([(tab["pos"] == p + 1).mean(0) for p in range(n)], 1)
    count = pd.concat([current.home, current.away]).value_counts()
    lo, up = (1 - s["interval"]) / 2, (1 + s["interval"]) / 2
    rows = []
    for t, i in pos.items():
        pts = tab["pts"][:, i]
        rows.append(
            {
                "team": t,
                "played": int(count[t]),
                "points": int(base["pts"][i]),
                "goal_difference": int(base["gf"][i] - base["ga"][i]),
                "expected_points": round(float(pts.mean()), 1),
                f"points_{s['interval'] * 100:.0f}": [
                    int(q) for q in np.quantile(pts, [lo, up], method="inverted_cdf")
                ],
                "p_title": float(share[i, 0]),
                f"p_top{places[0]}": float(share[i, : places[0]].sum()),
                f"p_top{places[1]}": float(share[i, : places[1]].sum()),
                "p_relegation": float(share[i, n - bottom :].sum()),
                "positions": share[i].tolist(),
            }
        )
    rows.sort(key=lambda r: (-r["expected_points"], r["team"]))
    return {
        "data_through": str(current.date.max().date()),
        "matches_played": len(current),
        "matches_left": len(fx),
        "matches_rated": len(m),
        "seed": seed,
        "settings": {x: s[x] for x in SETTINGS},
        "teams": rows,
        "fixtures": fixtures,
    }


def publish(out: dict[str, Any], folder: Path, day: str) -> Path | None:
    """Write the dated file and add it to the index. Nothing is written without a new result (unless the
    previous run had no match forecasts yet), and a dated file is never overwritten."""
    folder.mkdir(parents=True, exist_ok=True)
    ipath = folder / "index.json"
    index = json.loads(ipath.read_text(encoding="utf-8")) if ipath.exists() else {"runs": []}
    last = index["runs"][-1] if index["runs"] else None
    has_forecasts = bool(out.get("fixtures"))
    if last and out["matches_played"] <= last["matches_played"]:
        if not has_forecasts or last.get("has_forecasts", False):
            return None
    path = folder / f"{day}.json"
    with path.open("x", encoding="utf-8") as f:  # "x": fails if the file exists
        f.write(json.dumps({"date": day, **out}, indent=1) + "\n")
    index["runs"].append(
        {
            "date": day,
            "file": path.name,
            "data_through": out["data_through"],
            "matches_played": out["matches_played"],
            "has_forecasts": has_forecasts,
        }
    )
    ipath.write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    return path


def squad_values(cfg: dict[str, Any]) -> pd.DataFrame:
    """Log squad value relative to the league average and promotion, for both seasons the ratings use, from
    the local match table. A team without a valuation gets the league's lowest, as in the back-test."""
    from pochettino_fit.market import fd_ids
    from pochettino_fit.walkforward import relative_values

    t = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "matches.parquet")
    t = t[t.league == "ENG"]
    names, out = fd_ids(cfg), []
    for season in cfg["market"]["live_seasons"]:
        before = set(t[t.season == max(x for x in t.season.unique() if x < season)].home_team)
        d = t[t.season == season].drop_duplicates("home_team")
        none = d.home_log_squad_value.isna()
        out.append(
            pd.DataFrame(
                {
                    "season": season,
                    "team": d.home_team.map(names),
                    "relative_log_value": relative_values(d.home_log_squad_value).round(3),
                    "promoted": (~d.home_team.isin(before)).astype(int),
                    "source": np.where(
                        none,
                        "no valuation: league minimum",
                        "transfermarkt-datasets (CC0), pre-season, relative to the league average",
                    ),
                }
            ).sort_values("team")
        )
    return pd.concat(out, ignore_index=True)


def run(cfg: dict[str, Any], day: str) -> dict[str, Any]:
    from pochettino_fit.market import live_path

    lc = cfg["live"]
    previous, current = [R.load_season(live_path(cfg, x)) for x in cfg["market"]["live_seasons"]]
    v = pd.read_csv(ROOT / lc["squad_values"])
    which = dict(zip(cfg["market"]["live_seasons"], ("previous", "current"), strict=True))
    out = simulate_season(
        previous,
        current,
        v.assign(season=v.season.map(which)),
        {k: lc[k] for k in SETTINGS},
        (4, 5),
        seed=int(day.replace("-", "")),
        deductions=lc.get("points_deductions") or {},
    )
    return {
        "what": "Chances for the rest of the Premier League season, from 10,000 simulations. A statistical "
        "model built mostly on past betting odds: team ratings fitted to closing odds of matches already "
        "played, with squad value and promotion steadying teams with few matches.",
        "ties": "goal difference, then goals scored, then at random",
        **out,
    }


def main() -> None:
    from pochettino_fit.export import refresh_manifest
    from pochettino_fit.market import rounded

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--squad-values", action="store_true", help="rebuild the squad value file (local only)")
    a = p.parse_args()
    cfg = load_config()
    if a.squad_values:
        squad_values(cfg).to_csv(ROOT / cfg["live"]["squad_values"], index=False, lineterminator="\n")
        return
    day = dt.datetime.now(dt.UTC).date().isoformat()
    folder = ROOT / cfg["live"]["dir"]
    if (folder / f"{day}.json").exists():
        print(f"{day}: already published today; dated files are never overwritten")
        return
    path = publish(rounded(run(cfg, day)), folder, day)
    print(f"written {path}" if path else "no new result since the last run: nothing written")
    if path:
        for t in json.loads(path.read_text(encoding="utf-8"))["teams"]:
            print(
                f"{t['team']:<16}{t['points']:>3}  {t['expected_points']:5.1f} {t['points_80']}  title "
                f"{t['p_title']:.3f}  top 4 {t['p_top4']:.3f}  down {t['p_relegation']:.3f}"
            )
    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
