"""Back-test against closing odds (post-freeze, FIX_PROMPT session 4).

python -m pochettino_fit.odds_backtest   # -> docs/data/odds_backtest.json

Same appointments, data cut and random draws as the points back-test (backtest.py): at every past mid-season
appointment the model's win/draw/loss chances for each of the club's remaining league matches come from the
simulated goals, and are scored with the same rules as the market's closing odds on the same matches.

Odds: Pinnacle closing (PSCH/PSCD/PSCA), the only closing odds in every back-test season; market-average
closing (AvgC*, from 2019-20) as a check. Margin removed as in market.py. Raw odds files are only read;
only average scores are written.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from pochettino_fit import backtest as B
from pochettino_fit import market as M
from pochettino_fit import sources as S
from pochettino_fit.config import ROOT, load_config
from pochettino_fit.fetch import football_data_season_code

BOOKS = {"pinnacle_closing": ["PSCH", "PSCD", "PSCA"], "average_closing": ["AvgCH", "AvgCD", "AvgCA"]}
KEY = ["league", "season", "home_team", "away_team"]


def odds_table(cfg: dict[str, Any]) -> pd.DataFrame:
    """Margin-free closing probabilities per back-test match, keyed by Transfermarkt ids."""
    ids = pd.read_csv(ROOT / cfg["market"]["ids_file"])
    to_id = dict(zip(ids.alias, ids.tm_id, strict=True))
    method, raw = cfg["market"]["margin_method"], ROOT / cfg["paths"]["raw"] / "football_data"
    parts = []
    for season in cfg["backtest"]["seasons"]:
        for lg in S.BIG5:
            path = raw / f"{lg}_{football_data_season_code(season)}.csv"
            base = None
            for book, cols in BOOKS.items():
                o = M.load_odds(path, cols)
                if o.empty:
                    continue
                p = M.devig(o[["o1", "o2", "o3"]].to_numpy(), method)
                o = o.assign(**{f"{book}_{i}": p[:, i] for i in range(3)})
                o = o.drop(columns=["o1", "o2", "o3", "hg", "ag"])
                base = o if base is None else base.merge(o, on=["date", "home", "away"], how="outer")
            if base is not None:
                parts.append(base.assign(league=lg, season=season))
    t = pd.concat(parts, ignore_index=True)
    t["home_team"], t["away_team"] = t.home.map(to_id), t.away.map(to_id)
    t = t.dropna(subset=["home_team", "away_team"]).astype({"home_team": int, "away_team": int})
    return t.drop_duplicates(KEY, keep=False)


def floor(p: np.ndarray, n: int) -> np.ndarray:
    """Simulated chances can be exactly 0; add half a draw to each outcome so log scores stay finite."""
    q = (p * n + 0.5) / (n + 1.5)
    return q / q.sum(1, keepdims=True)


def collect(cfg: dict[str, Any]) -> pd.DataFrame:
    """Every (case, remaining match) with the model's chances, exactly as the points back-test draws them."""
    bc = cfg["backtest"]
    m = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "matches.parquet")
    m = m[m.home_npxg.notna() & m.away_npxg.notna() & m.home_manager.notna() & m.away_manager.notna()]
    cases = B.appointments(m[m.season.isin(bc["seasons"])], bc["min_before"], bc["min_after"])
    rng = np.random.default_rng(bc["seed"])
    rows = []
    for ci, case in enumerate(cases.itertuples()):
        r = B.case_samples(m[m.league == case.league], case, bc, rng)
        if r is None:
            continue
        rng.random()  # the points back-test draws one PIT uniform per case here: keep the streams aligned
        for name, p in r["probs"].items():
            q = floor(p, bc["draws"])
            rows.append(
                pd.DataFrame(
                    {
                        "case": ci,
                        "model": name,
                        "match_id": r["match_ids"],
                        "p0": q[:, 0],
                        "p1": q[:, 1],
                        "p2": q[:, 2],
                    }
                )
            )
    out = pd.concat(rows, ignore_index=True)
    info = m[["match_id", *KEY, "home_goals", "away_goals"]]
    return out.merge(info, on="match_id", how="left")


def boot_diff(d: pd.DataFrame, col: str, draws: int, seed: int, level: float) -> list[float]:
    """Interval for a mean difference, resampling whole appointments (matches within one are related)."""
    rng = np.random.default_rng(seed)
    g = d.groupby("case")[col].agg(["sum", "size"])
    s, n = g["sum"].to_numpy(), g["size"].to_numpy()
    idx = rng.integers(0, len(g), size=(draws, len(g)))
    means = s[idx].sum(1) / n[idx].sum(1)
    return [float(q) for q in np.quantile(means, [(1 - level) / 2, (1 + level) / 2])]


def score(sim: pd.DataFrame, odds: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    bc, lv = cfg["backtest"], cfg["xg_calibration"]["level"]
    j = sim.merge(odds, on=KEY, how="inner")
    y = M.outcome(j.home_goals.to_numpy(), j.away_goals.to_numpy())
    pm = j[["p0", "p1", "p2"]].to_numpy()
    j["model_brier"], j["model_log_loss"] = M.brier(pm, y), M.log_loss(pm, y)
    out: dict[str, Any] = {}
    for book in BOOKS:
        cols = [f"{book}_{i}" for i in range(3)]
        ok = j[cols].notna().all(axis=1).to_numpy()
        pk = j.loc[ok, cols].to_numpy()
        jj = j[ok].copy()
        jj["market_brier"], jj["market_log_loss"] = M.brier(pk, y[ok]), M.log_loss(pk, y[ok])
        res = {}
        for name, d in jj.groupby("model"):
            d = d.assign(d_brier=d.model_brier - d.market_brier, d_log=d.model_log_loss - d.market_log_loss)
            res[name] = {
                "matches": len(d),
                "cases": int(d.case.nunique()),
                "model_brier": float(d.model_brier.mean()),
                "market_brier": float(d.market_brier.mean()),
                "model_log_loss": float(d.model_log_loss.mean()),
                "market_log_loss": float(d.market_log_loss.mean()),
                "brier_difference": float(d.d_brier.mean()),
                "brier_difference_interval": boot_diff(d, "d_brier", bc["draws"], bc["seed"], lv),
                "log_loss_difference": float(d.d_log.mean()),
                "log_loss_difference_interval": boot_diff(d, "d_log", bc["draws"], bc["seed"], lv),
            }
        out[book] = res
    return out


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    sim = collect(cfg)
    odds = odds_table(cfg)
    fc = cfg["forecast"]
    used = next(k for k, v in B.MODELS.items() if v == (fc["shock"], fc["calibrate"]))
    sc = score(sim, odds, cfg)
    n_sim = sim[sim.model == used].shape[0]
    return {
        "what": "Per-match win/draw/loss chances at past mid-season appointments: the forecast machinery "
        "against closing odds, on the same matches. Lower is better for both scores; differences are "
        "model minus market, so a positive difference means the market did better.",
        "forecast_model": used,
        "margin_method": cfg["market"]["margin_method"],
        "interval_level": cfg["xg_calibration"]["level"],
        "interval_method": "bootstrap over appointments",
        "model_matches": n_sim,
        "matched_share": sc["pinnacle_closing"][used]["matches"] / n_sim,
        **sc,
        "sources": "Closing odds from football-data.co.uk season files (read locally; no odds published).",
    }


def main() -> None:
    cfg = load_config()
    out = run(cfg)
    path = ROOT / cfg["paths"]["docs_data"] / "odds_backtest.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    u = out["forecast_model"]
    for book in BOOKS:
        r = out[book][u]
        print(
            f"{book}: {r['matches']} matches in {r['cases']} appointments; "
            f"Brier model {r['model_brier']:.4f} "
            f"vs market {r['market_brier']:.4f} (diff {r['brier_difference']:+.4f}, "
            f"{r['brier_difference_interval']}); log loss {r['model_log_loss']:.4f} vs "
            f"{r['market_log_loss']:.4f} (diff {r['log_loss_difference']:+.4f}, "
            f"{r['log_loss_difference_interval']})"
        )
    print("written", path)
    from pochettino_fit.export import refresh_manifest

    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
