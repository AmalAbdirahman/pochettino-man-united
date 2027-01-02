"""Market benchmark (post-freeze, FIX_PROMPT session 4).

python -m pochettino_fit.market          # docs/data/market.json (public) and data/processed/market_local.json
python -m pochettino_fit.market --fetch  # first download fresh season files into market.live_dir
python -m pochettino_fit.market --ids    # rebuild data/fd_team_ids.csv (football-data name -> TM id)

Closing 1X2 odds come from the football-data.co.uk season files (market-average closing odds for 2026-27).
The bookmaker margin is removed by the method in config.yaml (market.margin_method), chosen by log score on
pre-2026-27 seasons (scoring --choose-margin); proportional (or power, if proportional is chosen) is a check.

For each United league match after the freeze: the frozen forecast's win/draw/loss chances and the market's,
the result, Brier and log scores, and running averages. Market-implied expected points for the remaining
fixtures come from team ratings fitted to the closing odds (each match's odds -> two Poisson goal rates ->
a recency-weighted attack/defence fit), shown beside the frozen band.

Published: results, which forecast scored better per match and the market's points total. Per-match market
probabilities and odds stay local: the odds are not ours to republish. Match-by-match running averages stay
local too, and are not printed (the daily job's log is public): the change from one to the next gives that
match's probabilities. scoring.py publishes average scores for whole blocks of matches.
"""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import brentq, least_squares
from scipy.stats import poisson

from pochettino_fit import scoring as _scores
from pochettino_fit.config import ROOT, load_config
from pochettino_fit.fetch import football_data_season_code
from pochettino_fit.tracker import guarded_write, original_forecast

OUTCOMES = ("home win", "draw", "away win")


# ---------- margin removal ----------
def proportional(odds: np.ndarray) -> np.ndarray:
    """Margin-free probabilities: 1/odds scaled to sum to one."""
    q = 1.0 / np.asarray(odds, float)
    return q / q.sum(axis=1, keepdims=True)


def power(odds: np.ndarray) -> np.ndarray:
    """Power method: p_i = (1/o_i)^k with k chosen so the three sum to one (shades longshots more)."""
    q = 1.0 / np.asarray(odds, float)
    out = np.empty_like(q)
    for i, row in enumerate(q):
        k = brentq(lambda k, r=row: float(np.sum(r**k)) - 1.0, 0.05, 20.0)
        out[i] = row**k
    return out


def shin(odds: np.ndarray) -> np.ndarray:
    """Shin's method: a share z of insider money, solved per match so the chances sum to one.

    p_i = (sqrt(z^2 + 4 (1 - z) q_i^2 / S) - z) / (2 (1 - z)), q_i = 1/o_i, S = sum q_i (Shin 1993; the
    closed form as in Jullien and Salanie 1994). Shades longshots more than the proportional method.
    A row with no margin (1/odds summing to one or less, a data error in average odds) is scaled
    proportionally: Shin's model has nothing to remove there.
    """
    q = 1.0 / np.asarray(odds, float)
    out = np.empty_like(q)

    def chances(z: float, row: np.ndarray) -> np.ndarray:
        return (np.sqrt(z**2 + 4 * (1 - z) * row**2 / row.sum()) - z) / (2 * (1 - z))

    for i, row in enumerate(q):
        if row.sum() <= 1.0 + 1e-12:
            out[i] = row / row.sum()
            continue
        z = brentq(lambda z, r=row: float(chances(z, r).sum()) - 1.0, 0.0, 0.99)
        out[i] = chances(z, row)
    return out / out.sum(axis=1, keepdims=True)


MARGIN_METHODS = {"proportional": proportional, "power": power, "shin": shin}


def other_method(method: str) -> str:
    """The check beside the chosen method: proportional, or power if proportional is chosen."""
    return "power" if method == "proportional" else "proportional"


def devig(odds: np.ndarray, method: str) -> np.ndarray:
    return MARGIN_METHODS[method](odds)


# ---------- scores (defined in scoring.py; kept here so existing callers do not change) ----------
def outcome(goals_home: np.ndarray, goals_away: np.ndarray) -> np.ndarray:
    """0 home win, 1 draw, 2 away win."""
    gh, ga = np.asarray(goals_home), np.asarray(goals_away)
    return np.where(gh > ga, 0, np.where(gh == ga, 1, 2))


brier, log_loss = _scores.brier, _scores.log_loss


# ---------- goal rates from probabilities ----------
def poisson_1x2(lh: np.ndarray, la: np.ndarray, max_goals: int) -> np.ndarray:
    """Win/draw/loss chances for independent Poisson goals, from the home side's view."""
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], np.asarray(lh, float)[:, None])
    pa = poisson.pmf(g[None, :], np.asarray(la, float)[:, None])
    joint = ph[:, :, None] * pa[:, None, :]
    home = np.tril(np.ones((g.size, g.size)), -1)
    out = np.stack(
        [(joint * home).sum((1, 2)), np.trace(joint, axis1=1, axis2=2), (joint * home.T).sum((1, 2))], 1
    )
    return out / out.sum(1, keepdims=True)


def implied_rates(p: np.ndarray, max_goals: int) -> np.ndarray:
    """Per match, the two Poisson goal rates whose home-win and away-win chances match p."""
    out = np.empty((len(p), 2))
    for i, row in enumerate(np.asarray(p, float)):
        res = least_squares(
            lambda x, r=row: poisson_1x2(np.exp(x[:1]), np.exp(x[1:]), max_goals)[0, [0, 2]] - r[[0, 2]],
            x0=np.log([1.4, 1.1]),
        )
        out[i] = np.exp(res.x)
    return out


# ---------- market ratings ----------
def fit_ratings(rows: pd.DataFrame, rates: np.ndarray, ref: pd.Timestamp, half_life: float) -> dict[str, Any]:
    """log rate = c + home + attack(team) - defence(opponent): weighted least squares on market rates."""
    teams = sorted(set(rows.home) | set(rows.away))
    ix = {t: i for i, t in enumerate(teams)}
    n, k = len(rows), len(teams)
    x = np.zeros((2 * n, 2 + 2 * k))
    x[:, 0] = 1.0
    x[:n, 1] = 1.0
    for j, (h, a) in enumerate(zip(rows.home, rows.away, strict=True)):
        x[j, 2 + ix[h]], x[j, 2 + k + ix[a]] = 1.0, -1.0
        x[n + j, 2 + ix[a]], x[n + j, 2 + k + ix[h]] = 1.0, -1.0
    age = (ref - rows.date).dt.days.to_numpy(float)
    w = np.tile(0.5 ** (age / half_life), 2)
    y = np.log(np.concatenate([rates[:, 0], rates[:, 1]]))
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(x * sw[:, None], y * sw, rcond=None)[0]
    return {"teams": ix, "beta": beta, "k": k}


def predict_rates(r: dict[str, Any], home: str, away: str) -> tuple[float, float]:
    b, ix, k = r["beta"], r["teams"], r["k"]
    lh = b[0] + b[1] + b[2 + ix[home]] - b[2 + k + ix[away]]
    la = b[0] + b[2 + ix[away]] - b[2 + k + ix[home]]
    return float(np.exp(lh)), float(np.exp(la))


def points_distribution(pwdl: np.ndarray) -> np.ndarray:
    """Exact distribution of total points over independent matches with win/draw/loss chances."""
    dist = np.array([1.0])
    for pw, pd_, pl in np.asarray(pwdl, float):
        step = np.zeros(4)
        step[0], step[1], step[3] = pl, pd_, pw
        dist = np.convolve(dist, step)
    return dist


def dist_summary(dist: np.ndarray, offset: float, levels: list[float]) -> dict[str, Any]:
    pts = np.arange(dist.size) + offset
    cdf = np.cumsum(dist)
    q = lambda a: float(pts[np.searchsorted(cdf, a - 1e-12)])  # noqa: E731
    out: dict[str, Any] = {"mean": float(np.sum(pts * dist)), "median": q(0.5)}
    for lv in levels:
        out[f"{int(lv * 100)}"] = [q((1 - lv) / 2), q((1 + lv) / 2)]
    return out


# ---------- data ----------
def load_odds(path: Path, cols: list[str]) -> pd.DataFrame:
    """Results and one set of 1X2 odds from a football-data season file (rows without those odds dropped)."""
    d = pd.read_csv(path, encoding="latin-1").dropna(subset=["HomeTeam"])
    d.columns = [c.lstrip("﻿").lstrip("ï»¿") for c in d.columns]
    if not set(cols) <= set(d.columns):
        return pd.DataFrame(columns=["date", "home", "away", "hg", "ag", "o1", "o2", "o3"])
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(d.Date, dayfirst=True, format="mixed"),
            "home": d.HomeTeam,
            "away": d.AwayTeam,
            "hg": d.FTHG,
            "ag": d.FTAG,
            "o1": d[cols[0]],
            "o2": d[cols[1]],
            "o3": d[cols[2]],
        }
    )
    return (
        out.dropna(subset=["hg", "ag", "o1", "o2", "o3"])
        .astype({"hg": int, "ag": int})
        .reset_index(drop=True)
    )


def load_results(path: Path) -> pd.DataFrame:
    """Date, teams and score from a football-data season file (no odds)."""
    d = pd.read_csv(path, encoding="latin-1").dropna(subset=["HomeTeam", "FTHG", "FTAG"])
    d.columns = [c.lstrip("\ufeff").lstrip("ï»¿") for c in d.columns]
    return pd.DataFrame(
        {
            "date": pd.to_datetime(d.Date, dayfirst=True, format="mixed"),
            "home": d.HomeTeam,
            "away": d.AwayTeam,
            "hg": d.FTHG.astype(int),
            "ag": d.FTAG.astype(int),
        }
    ).reset_index(drop=True)


def live_path(cfg: dict[str, Any], season: str) -> Path:
    return ROOT / cfg["market"]["live_dir"] / f"ENG_{football_data_season_code(season)}.csv"


def fetch_live(cfg: dict[str, Any]) -> list[Path]:
    """Download the live season files (one request each) into market.live_dir. The football_data folder the
    frozen forecast read is never written to."""
    import urllib.request

    from pochettino_fit.fetch import USER_AGENT

    fd, out = cfg["sources"]["football_data"], []
    for season in cfg["market"]["live_seasons"]:
        url = f"{fd['base']}/{football_data_season_code(season)}/{fd['leagues']['ENG']}.csv"
        path = live_path(cfg, season)
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (fixed https URL from config)
            path.write_bytes(r.read())
        out.append(path)
    return out


def fd_ids(cfg: dict[str, Any]) -> dict[int, str]:
    """Transfermarkt id -> football-data team name (from data/fd_team_ids.csv)."""
    t = pd.read_csv(ROOT / cfg["market"]["ids_file"])
    return dict(zip(t.tm_id, t.alias, strict=True))


# ---------- the benchmark ----------
def united_view(p_home_view: np.ndarray, home: bool) -> np.ndarray:
    """Home-view [home win, draw, away win] -> United's [win, draw, loss]."""
    p = np.asarray(p_home_view, float)
    return p if home else p[::-1]


def tracked_matches(
    frozen: dict[str, Any], season: pd.DataFrame, names: dict[int, str], united: str, method: str
) -> list[dict[str, Any]]:
    """United matches on or after the first league match, each matched to its frozen fixture."""
    first = pd.Timestamp(frozen["first_league_match"])
    u = season[((season.home == united) | (season.away == united)) & (season.date >= first)]
    by_key = {(names[f["opponent_tm_id"]], f["venue"]): f for f in frozen["united_fixtures"]}
    rows = []
    for r in u.sort_values("date").itertuples():
        home = r.home == united
        fx = by_key.get((r.away if home else r.home, "home" if home else "away"))
        if fx is None:
            raise ValueError(f"no frozen fixture for {r.home} v {r.away} on {r.date.date()}")
        odds = np.array([[r.o1, r.o2, r.o3]])
        gf, ga = (r.hg, r.ag) if home else (r.ag, r.hg)
        y = int(outcome(np.array([gf]), np.array([ga]))[0])
        model = np.array(fx["p_win_draw_loss"], float)
        market = united_view(devig(odds, method)[0], home)
        check = united_view(devig(odds, other_method(method))[0], home)
        rows.append(
            {
                "date": str(r.date.date()),
                "opponent": fx["opponent"],
                "venue": fx["venue"],
                "goals_for": int(gf),
                "goals_against": int(ga),
                "points": 3 if gf > ga else 1 if gf == ga else 0,
                "model_p": model.tolist(),
                "market_p": market.tolist(),
                "market_p_check": check.tolist(),
                **{
                    f"{s}_{n}": float(fn(p[None], np.array([y]))[0])
                    for s, p in (("model", model), ("market", market), ("market_check", check))
                    for n, fn in (("brier", brier), ("log_loss", log_loss))
                },
            }
        )
    return rows


def running_scores(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for k in range(1, len(rows) + 1):
        s = rows[:k]
        out.append(
            {
                "matches": k,
                **{
                    f"{who}_{n}": float(np.mean([r[f"{who}_{n}"] for r in s]))
                    for who in ("model", "market", "market_check")
                    for n in ("brier", "log_loss")
                },
            }
        )
    return out


def better(r: dict[str, Any]) -> str:
    d = r["model_log_loss"] - r["market_log_loss"]
    return "tie" if abs(d) < 1e-9 else "model" if d < 0 else "market"


def market_points(
    frozen: dict[str, Any],
    odds: pd.DataFrame,
    names: dict[int, str],
    cutoff: pd.Timestamp,
    played: set[tuple[str, str]],
    points_so_far: float,
    mc: dict[str, Any],
    levels: list[float],
) -> dict[str, Any]:
    """Market-implied final points: ratings from closing odds before the cutoff, remaining fixtures exact."""
    rows = odds[odds.date < cutoff].reset_index(drop=True)
    p = devig(rows[["o1", "o2", "o3"]].to_numpy(), mc["margin_method"])
    rates = implied_rates(p, mc["max_goals"])
    rt = fit_ratings(rows, rates, cutoff, mc["half_life_days"])
    united, pw = mc["united_alias"], []
    for f in frozen["united_fixtures"]:
        opp = names[f["opponent_tm_id"]]
        if (opp, f["venue"]) in played:
            continue
        h, a = (united, opp) if f["venue"] == "home" else (opp, united)
        lh, la = predict_rates(rt, h, a)
        pw.append(
            united_view(poisson_1x2(np.array([lh]), np.array([la]), mc["max_goals"])[0], f["venue"] == "home")
        )
    dist = points_distribution(np.array(pw))
    return {
        "odds_before": str(cutoff.date()),
        "odds_matches_used": len(rows),
        "points_so_far": points_so_far,
        "remaining": len(pw),
        "expected_points_remaining": float(np.sum(np.array(pw) @ np.array([3.0, 1.0, 0.0]))),
        "final_points": dist_summary(dist, points_so_far, levels),
    }


def run(cfg: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    mc, levels = cfg["market"], cfg["forecast"]["interval_levels"]
    path, frozen = original_forecast(ROOT / cfg["paths"]["forecasts"])
    names = fd_ids(cfg)
    seasons = [load_odds(live_path(cfg, s), mc["odds_2026_27"]) for s in mc["live_seasons"]]
    odds = pd.concat(seasons, ignore_index=True)
    odds = odds[odds.date >= pd.Timestamp(cfg["forecast"]["window_start"])].reset_index(drop=True)
    current = seasons[-1]
    rows = tracked_matches(frozen, current, names, mc["united_alias"], mc["margin_method"])
    run_ = running_scores(rows)
    played = {(opp_alias(frozen, names, r), r["venue"]) for r in rows}
    freeze_pts = float(frozen["united_now"]["points"])
    at_freeze = market_points(
        frozen, odds, names, pd.Timestamp(frozen["frozen_on"]), set(), freeze_pts, mc, levels
    )
    latest_cut = odds.date.max() + pd.Timedelta(days=1)
    latest = market_points(
        frozen, odds, names, latest_cut, played, freeze_pts + sum(r["points"] for r in rows), mc, levels
    )
    fp = frozen["pochettino"]["final_points"]
    common = {
        "frozen_forecast": path.name,
        "odds": "football-data.co.uk market-average closing 1X2 odds (AvgCH/AvgCD/AvgCA)",
        "margin": f"{mc['margin_method']} (check: {other_method(mc['margin_method'])})",
        "frozen_final_points": {"median": fp["median"], "80": fp["80"]},
        "market_final_points": {"at_freeze": at_freeze, "latest": latest},
    }
    local = {**common, "matches": rows, "running": run_}
    public = {
        **common,
        "matches": [
            {k: r[k] for k in ("date", "opponent", "venue", "goals_for", "goals_against", "points")}
            | {"better_log_score": better(r)}
            for r in rows
        ],
        "note": "Derived from football-data.co.uk closing odds; no odds or per-match market probabilities "
        "are published. The market band covers match outcomes only (no rating uncertainty), so it is "
        "narrower than the frozen band, which also carries the model's parameter uncertainty.",
    }
    return rounded(public), local


def rounded(x: Any, digits: int = 4) -> Any:
    """Round every float, so the public file does not change on last-digit differences between machines."""
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v, digits) for v in x]
    return x


def opp_alias(frozen: dict[str, Any], names: dict[int, str], r: dict[str, Any]) -> str:
    f = next(
        f for f in frozen["united_fixtures"] if f["opponent"] == r["opponent"] and f["venue"] == r["venue"]
    )
    return names[f["opponent_tm_id"]]


def build_ids(cfg: dict[str, Any]) -> pd.DataFrame:
    """football-data team names -> Transfermarkt ids, from the same name matching as the dataset build."""
    from pochettino_fit import dataset as D
    from pochettino_fit import sources as S
    from pochettino_fit.fetch import seasons_from

    raw = ROOT / cfg["paths"]["raw"]
    seasons = seasons_from(cfg["scope"]["first_season"], cfg["appointment"]["season"])
    tm = S.load_tm_league_games(raw, {k: v["transfermarkt"] for k, v in cfg["leagues"].items()})
    fd = pd.concat(
        [S.load_football_data(raw, lg, football_data_season_code(s)) for s in seasons for lg in S.BIG5],
        ignore_index=True,
    )
    names = D.build_names(cfg, tm, S.load_understat_matches(raw), fd)
    out = names[names.source == "football_data"][["alias", "tm_id", "tm_name"]].copy()
    out["source"] = "name matching against Transfermarkt results (dataset.build_names)"
    return out.sort_values("alias").reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", action="store_true", help="rebuild data/fd_team_ids.csv")
    p.add_argument("--fetch", action="store_true", help="download fresh season files first")
    p.add_argument("--fetch-only", action="store_true", help="with --fetch: download and stop")
    a = p.parse_args()
    cfg = load_config()
    if a.fetch:
        for f in fetch_live(cfg):
            print("downloaded", f.relative_to(ROOT))
        if a.fetch_only:
            return
    if a.ids:
        out = build_ids(cfg)
        out.to_csv(ROOT / cfg["market"]["ids_file"], index=False)
        print(f"{len(out)} football-data names written")
        return
    fdir = ROOT / cfg["paths"]["forecasts"]
    public, local = run(cfg)
    guarded_write(ROOT / cfg["paths"]["processed"] / "market_local.json", local, fdir)
    guarded_write(ROOT / cfg["paths"]["docs_data"] / "market.json", public, fdir)
    print(f"{len(local['matches'])} matches tracked (running scores are in the local file only)")
    for k, v in public["market_final_points"].items():
        fpts = v["final_points"]
        print(
            f"market final points ({k}, odds before {v['odds_before']}): "
            f"median {fpts['median']:.0f}, 80% {fpts['80']}"
        )
    print("frozen:", public["frozen_final_points"])
    from pochettino_fit.export import refresh_manifest

    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
