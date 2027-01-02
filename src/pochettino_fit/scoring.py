"""Scores for three-way forecasts, and the data-driven choice of margin method (v2 session 2).

python -m pochettino_fit.scoring                  # docs/data/scoring.json (running forecast scores)
python -m pochettino_fit.scoring --choose-margin  # docs/data/margin_choice.json (pre-2026-27 seasons only)

Three scores, lower is better for each: Brier (squared error over the three outcomes), log score (minus the
log chance given to what happened) and the ranked probability score (RPS), which respects the order home
win < draw < away win, so a home-win forecast is punished less for a draw than for an away win.

The margin method (proportional, power or Shin) is chosen once, by the mean log score of de-margined
market-average closing odds over the big five leagues, seasons 2019-20 to 2025-26 (every season before
2026-27 whose files carry those odds). No 2026-27 match is used. The choice goes into config.yaml by hand,
with the scores, and a test checks the two agree.

Published contests:
- "frozen model vs market with later information": the forecast frozen on 2026-11-20 against closing odds
  set days or weeks later, with injuries, line-ups and form the model never saw. Not a fair contest.
- "live model refitted weekly vs closing odds": the fair contest; each completed Premier League match is
  scored using the latest live file dated strictly before match day, published in complete blocks of 10
  matches.

Only averages are published for the market, never per-match market probabilities or odds. The averages move
only when a whole block of matches is complete (config.yaml scoring.market_blocks): if they moved after every
match, subtracting one file's averages from the next would give that match's market chances.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from pochettino_fit.config import ROOT, load_config

SCORES = ("brier", "log_loss", "rps")
FROZEN_LABEL = "frozen model vs market with later information"
FAIR_LABEL = "live model refitted weekly vs closing odds"
RESULT = ("win", "draw", "loss")


# ---------- scores ----------
def brier(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Multi-class Brier score per match (0 best, 2 worst)."""
    p = np.asarray(p, float)
    return np.sum((p - np.eye(3)[np.asarray(y)]) ** 2, axis=1)


def log_loss(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Minus the log probability of what happened (lower is better)."""
    p = np.asarray(p, float)
    return -np.log(np.clip(p[np.arange(len(p)), np.asarray(y)], 1e-12, 1.0))


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked probability score per match: mean squared gap between cumulative forecast and outcome
    over the first two of the three ordered outcomes (0 best, 1 worst)."""
    p = np.asarray(p, float)
    cp = np.cumsum(p, axis=1)[:, :2]
    co = np.cumsum(np.eye(3)[np.asarray(y)], axis=1)[:, :2]
    return np.mean((cp - co) ** 2, axis=1)


FUNCS = {"brier": brier, "log_loss": log_loss, "rps": rps}


def all_scores(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    return {"matches": len(y), **{k: float(f(p, y).mean()) for k, f in FUNCS.items()}}


# ---------- margin method ----------
def compare_margin_methods(d: pd.DataFrame, by: str | None = None) -> dict[str, Any]:
    """Scores of each method's de-margined chances against results; the lowest mean log score wins."""
    from pochettino_fit import market as M

    odds = d[["o1", "o2", "o3"]].to_numpy(float)
    y = M.outcome(d.hg.to_numpy(), d.ag.to_numpy())
    probs = {m: M.devig(odds, m) for m in M.MARGIN_METHODS}
    methods = {m: all_scores(p, y) for m, p in probs.items()}
    out: dict[str, Any] = {
        "matches": len(d),
        "rule": "lowest mean log score",
        "chosen": min(methods, key=lambda m: methods[m]["log_loss"]),
        "methods": methods,
    }
    if by is not None:
        out[f"by_{by}"] = {
            str(g): {m: all_scores(p[ix], y[ix]) for m, p in probs.items()}
            for g, ix in d.groupby(by).indices.items()
        }
    return out


def paired_intervals(
    d: pd.DataFrame, chosen: str, draws: int, seed: int, level: float
) -> dict[str, dict[str, Any]]:
    """Mean log score of each other method minus the chosen one, with a paired bootstrap interval over
    matches (positive: the chosen method did better)."""
    from pochettino_fit import market as M

    odds = d[["o1", "o2", "o3"]].to_numpy(float)
    y = M.outcome(d.hg.to_numpy(), d.ag.to_numpy())
    base = log_loss(M.devig(odds, chosen), y)
    rng, out = np.random.default_rng(seed), {}
    idx = rng.integers(0, len(y), (draws, len(y)))
    lo, hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    for m in M.MARGIN_METHODS:
        if m == chosen:
            continue
        diff = log_loss(M.devig(odds, m), y) - base
        boots = diff[idx].mean(axis=1)
        out[m] = {
            "log_loss_difference": float(diff.mean()),
            "interval": np.percentile(boots, [lo, hi]).tolist(),
        }
    return out


def odds_seasons(cfg: dict[str, Any], cols: list[str], seasons: list[str]) -> pd.DataFrame:
    """Results and closing odds from the cached big-five season files (read only)."""
    from pochettino_fit import market as M
    from pochettino_fit import sources as S
    from pochettino_fit.fetch import football_data_season_code

    raw, parts = ROOT / cfg["paths"]["raw"] / "football_data", []
    for season in seasons:
        if season >= cfg["forecast"]["season"]:
            raise ValueError(f"{season} is not before {cfg['forecast']['season']}: no tuning on live data")
        for lg in S.BIG5:
            o = M.load_odds(raw / f"{lg}_{football_data_season_code(season)}.csv", cols)
            if o.empty:
                raise ValueError(f"{lg} {season}: columns {cols} missing")
            parts.append(o.assign(league=lg, season=season))
    return pd.concat(parts, ignore_index=True)


def with_margin(d: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop matches whose 1/odds sum to one or less (no margin to remove: a data error); return the count."""
    ok = (1.0 / d[["o1", "o2", "o3"]]).sum(axis=1) > 1.0
    return d[ok].reset_index(drop=True), int((~ok).sum())


def choose_margin(cfg: dict[str, Any]) -> dict[str, Any]:
    sc = cfg["scoring"]["margin_choice"]
    main, dropped = with_margin(odds_seasons(cfg, sc["odds"], sc["seasons"]))
    out = compare_margin_methods(main, by="league")
    out["by_season"] = compare_margin_methods(main, by="season")["by_season"]
    out["dropped_no_margin"] = dropped
    out["versus_chosen"] = {
        "what": f"other method minus the chosen one, mean log score per match; {sc['level']:.0%} paired "
        "bootstrap interval over matches; positive means the chosen method did better",
        **paired_intervals(main, out["chosen"], sc["draws"], sc["seed"], sc["level"]),
    }
    chk, dropped_chk = with_margin(odds_seasons(cfg, sc["check_odds"], sc["check_seasons"]))
    check = compare_margin_methods(chk) | {"dropped_no_margin": dropped_chk}
    return {
        "what": "Which way of removing the bookmaker margin gives the best-scoring chances, on seasons "
        "before 2026-27 only. Lower is better for every score.",
        "odds": f"football-data.co.uk market-average closing 1X2 odds ({'/'.join(sc['odds'])}), "
        "big five leagues",
        "seasons": sc["seasons"],
        **out,
        "check": {
            "odds": f"Pinnacle closing 1X2 odds ({'/'.join(sc['check_odds'])}), big five leagues",
            "seasons": sc["check_seasons"],
            **check,
        },
        "note": "Aggregate scores only; no odds or per-match probabilities are published.",
    }


# ---------- contests ----------
MIN_BLOCK = 4  # three published scores for two unknown chances per match: short blocks can be solved exactly


def published_matches(n: int, first: int = 8, block: int = 5) -> int:
    """How many of n tracked matches the published market averages cover: none before the first block, then
    whole blocks only."""
    if min(first, block) < MIN_BLOCK:
        raise ValueError(f"blocks shorter than {MIN_BLOCK} matches can reveal per-match market chances")
    return 0 if n < first else first + block * ((n - first) // block)


def outcomes(rows: list[dict[str, Any]]) -> np.ndarray:
    """United's view: 0 win, 1 draw, 2 loss (ordered, like home win, draw, away win)."""
    return np.array(
        [
            0 if r["goals_for"] > r["goals_against"] else 1 if r["goals_for"] == r["goals_against"] else 2
            for r in rows
        ]
    )


def t_interval(d: np.ndarray, level: float) -> list[float] | None:
    if len(d) < 2:
        return None
    half = student_t.ppf((1 + level) / 2, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [float(d.mean() - half), float(d.mean() + half)]


def frozen_vs_market(rows: list[dict[str, Any]], level: float = 0.9) -> dict[str, Any]:
    """Model and market scores on the tracked matches, and model minus market with a paired t interval over
    matches. (A percentile bootstrap, used until 2027-01-02, is too narrow with few matches: at 8 its 90%
    interval covers 81 to 82%.)"""
    base = {"label": FROZEN_LABEL, "matches": len(rows)}
    note = (
        "The frozen forecast was set on 2026-11-20; closing odds are set minutes before kick-off with team "
        "news the model never saw. Differences are model minus market: positive means the market did better."
    )
    if not rows:
        return base | {
            "model": None,
            "market": None,
            "difference": None,
            "difference_interval": None,
            "note": note,
        }
    y = outcomes(rows)
    pm, pk = np.array([r["model_p"] for r in rows]), np.array([r["market_p"] for r in rows])
    diffs = {k: f(pm, y) - f(pk, y) for k, f in FUNCS.items()}
    return base | {
        "model": all_scores(pm, y),
        "market": all_scores(pk, y),
        "difference": {k: float(d.mean()) for k, d in diffs.items()},
        "difference_interval": {k: t_interval(d, level) for k, d in diffs.items()},
        "interval": f"{level:.0%} paired t interval over matches",
        "note": note,
    }


def model_per_match(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        gf, ga = r["goals_for"], r["goals_against"]
        y = outcomes([r])
        p = np.array([r["model_p"]])
        out.append(
            {
                "date": r["date"],
                "opponent": r["opponent"],
                "venue": r["venue"],
                "result": f"{RESULT[int(y[0])]} {gf}-{ga}",
                **{k: float(f(p, y)[0]) for k, f in FUNCS.items()},
            }
        )
    return out


def load_live_forecasts(folder: Path) -> list[dict[str, Any]]:
    """Dated live runs that hold pre-match fixture chances, sorted by run date ascending."""
    ipath = folder / "index.json"
    if not ipath.exists():
        return []
    index = json.loads(ipath.read_text(encoding="utf-8"))
    runs = []
    for entry in index.get("runs", []):
        data = json.loads((folder / entry["file"]).read_text(encoding="utf-8"))
        fx = data.get("fixtures")
        if not fx:
            continue
        runs.append(
            {
                "date": str(data["date"]),
                "data_through": str(data["data_through"]),
                "fixtures": {(f["home"], f["away"]): [f["p_home"], f["p_draw"], f["p_away"]] for f in fx},
            }
        )
    runs.sort(key=lambda r: r["date"])
    return runs


def match_live_forecasts(
    season: pd.DataFrame, runs: list[dict[str, Any]], method: str
) -> list[dict[str, Any]]:
    """Pair completed Premier League matches with the latest live file dated strictly before match day.

    Stays in memory only; never written to docs/data/. Matches without valid closing odds (or without a
    prior forecast-bearing file) are skipped."""
    from pochettino_fit import market as M

    if season.empty or not runs:
        return []
    d, _ = with_margin(season.dropna(subset=["date", "home", "away", "hg", "ag", "o1", "o2", "o3"]))
    if d.empty:
        return []
    d = d.sort_values(["date", "home", "away"], kind="stable").reset_index(drop=True)
    market_p = M.devig(d[["o1", "o2", "o3"]].to_numpy(float), method)
    y = M.outcome(d.hg.to_numpy(), d.ag.to_numpy())
    ordered = sorted(runs, key=lambda r: r["date"])
    rows = []
    for i, r in enumerate(d.itertuples()):
        day = str(pd.Timestamp(r.date).date())
        pair = (str(r.home).strip(), str(r.away).strip())
        chosen = None
        for run in ordered:
            if run["date"] < day and run["data_through"] < day and pair in run["fixtures"]:
                chosen = run
        if chosen is None:
            continue
        rows.append(
            {
                "date": day,
                "home": pair[0],
                "away": pair[1],
                "outcome": int(y[i]),
                "model_p": chosen["fixtures"][pair],
                "market_p": market_p[i].tolist(),
                "forecast_date": chosen["date"],
            }
        )
    return rows


def live_vs_market(
    rows: list[dict[str, Any]], level: float = 0.9, blocks: dict[str, int] | None = None
) -> dict[str, Any]:
    """Fair contest: live league model vs closing odds, published only in complete blocks of matches."""
    from pochettino_fit.market import rounded

    cfg_blocks = blocks or {"first": 10, "block": 10}
    block_size = cfg_blocks["block"]
    pub = published_matches(len(rows), **cfg_blocks)
    note = (
        "Each match uses the latest live file dated strictly before match day, compared with closing odds "
        "on the same matches. Differences are live model minus market: positive means closing odds did "
        f"better. Market averages update only in complete blocks of {block_size} matches."
    )
    base = {
        "label": FAIR_LABEL,
        "matches": pub,
        "matches_waiting": len(rows) - pub,
        "block_size": block_size,
        "interval": f"{level:.0%} paired t interval over matches",
        "note": note,
    }
    if not pub:
        return base | {
            "status": "pending",
            "model": None,
            "market": None,
            "difference": None,
            "difference_interval": None,
        }
    used = rows[:pub]
    y = np.array([r["outcome"] for r in used])
    pm = np.array([r["model_p"] for r in used])
    pk = np.array([r["market_p"] for r in used])
    diffs = {k: f(pm, y) - f(pk, y) for k, f in FUNCS.items()}
    return rounded(
        base
        | {
            "status": "active",
            "model": all_scores(pm, y),
            "market": all_scores(pk, y),
            "difference": {k: float(d.mean()) for k, d in diffs.items()},
            "difference_interval": {k: t_interval(d, level) for k, d in diffs.items()},
        },
        3,
    )


def build(
    rows: list[dict[str, Any]],
    margin: dict[str, Any],
    level: float = 0.9,
    blocks: dict[str, int] | None = None,
    live_rows: list[dict[str, Any]] | None = None,
    live_blocks: dict[str, int] | None = None,
) -> dict[str, Any]:
    """The public file, rows in date order: both contests cover whole blocks, our own scores every match."""
    from pochettino_fit.market import rounded

    contest = frozen_vs_market(rows[: published_matches(len(rows), **(blocks or {}))], level)
    fair = live_vs_market(live_rows or [], level, live_blocks)
    return {
        "what": "Running scores of the frozen forecast, the live league model and the betting market. Lower "
        "is better: Brier (0 to 2), log score (0 upwards), ranked probability score (0 to 1; it treats a "
        "draw as closer to a win than a loss is).",
        "margin_method": margin.get("chosen"),
        "frozen_vs_market": rounded(contest, 3),
        "market_blocks": "Market averages are updated only when a whole block of matches is complete, so "
        "that no single match's market chances can be worked out from them.",
        "fair_contest": fair,
        "model_per_match": model_per_match(rows),
    }


def main() -> None:
    from pochettino_fit.export import refresh_manifest
    from pochettino_fit.market import rounded
    from pochettino_fit.tracker import guarded_write

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--choose-margin", action="store_true", help="score the margin methods on pre-2026-27 seasons"
    )
    a = p.parse_args()
    cfg = load_config()
    data, fdir = ROOT / cfg["paths"]["docs_data"], ROOT / cfg["paths"]["forecasts"]
    if a.choose_margin:
        out = choose_margin(cfg)
        guarded_write(data / "margin_choice.json", rounded(out, 5), fdir)
        for m, s in out["methods"].items():
            print(
                f"{m:>12}: log {s['log_loss']:.5f}  Brier {s['brier']:.5f}  "
                f"RPS {s['rps']:.5f}  ({s['matches']})"
            )
        for m, s in out["check"]["methods"].items():
            print(f"{'check ' + m:>18}: log {s['log_loss']:.5f}  ({s['matches']})")
        print("chosen:", out["chosen"], "| config.yaml market.margin_method:", cfg["market"]["margin_method"])
    else:
        from pochettino_fit import market as M

        local = json.loads(
            (ROOT / cfg["paths"]["processed"] / "market_local.json").read_text(encoding="utf-8")
        )
        margin = json.loads((data / "margin_choice.json").read_text(encoding="utf-8"))
        if margin["chosen"] != cfg["market"]["margin_method"]:
            raise ValueError("config.yaml market.margin_method differs from margin_choice.json")
        mc = cfg["scoring"]["margin_choice"]
        season_path = M.live_path(cfg, cfg["forecast"]["season"])
        season_odds = (
            M.load_odds(season_path, cfg["market"]["odds_2026_27"])
            if season_path.exists()
            else pd.DataFrame()
        )
        runs = load_live_forecasts(ROOT / cfg["live"]["dir"])
        live_rows = match_live_forecasts(season_odds, runs, cfg["market"]["margin_method"])
        out = rounded(
            build(
                local["matches"],
                margin,
                mc["level"],
                cfg["scoring"]["market_blocks"],
                live_rows,
                cfg["scoring"]["live_blocks"],
            )
        )
        guarded_write(data / "scoring.json", out, fdir)
        c = out["frozen_vs_market"]
        if c["matches"]:
            for who in ("model", "market"):
                s = c[who]
                print(
                    f"{who:>6}: Brier {s['brier']:.3f}  log {s['log_loss']:.3f}  "
                    f"RPS {s['rps']:.3f}  ({c['matches']})"
                )
        fc = out["fair_contest"]
        if fc["matches"]:
            for who in ("model", "market"):
                s = fc[who]
                print(
                    f"live {who:>6}: Brier {s['brier']:.3f}  log {s['log_loss']:.3f}  "
                    f"RPS {s['rps']:.3f}  ({fc['matches']})"
                )
        else:
            print(f"live contest: pending ({fc['matches_waiting']} of {fc['block_size']} matches waiting)")
    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
