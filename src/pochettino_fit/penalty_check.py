"""What a flat penalty rate costs the tracker, measured on 2025-26 (v2 session 1, before the source change).

python -m pochettino_fit.penalty_check   # -> docs/data/penalty_check.json

The tracker checks a match's npxG DIFFERENCE. A flat penalty rate subtracts the same amount from both
sides, so it cancels: the flat-rate difference is the xG difference with penalties left in. The error
against the exact figure is PEN_XG x (attempts for - attempts against). On 2025-26 Premier League matches
with a penalty count (Transfermarkt penalty goals + FPL misses, `penalties`), with Opta (FPL) team xG:
- how often a match has a penalty and how large the error is;
- how often the tracker's 80% inside/outside call flips. Stand-in forecast for each team-match: the
  team's mean exact npxG difference at that venue over the rest of the season (leave one out);
  predictive sd as the tracker's (frozen expected-value sd from the average frozen interval, plus
  match noise sigma);
- how far the effect update moves over blocks of consecutive matches, with the frozen prior and sigma.
Red-card matches are left out, as in the tracker's headline update. Pre-2026-27 data only.
"""

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from pochettino_fit.config import ROOT, load_config
from pochettino_fit.dataset import PEN_XG


def team_view(m: pd.DataFrame, pen_xg: float) -> pd.DataFrame:
    """One row per team-match: xG difference (penalties in) and exact npxG difference."""
    rows = []
    for me, op, venue in (("home", "away", "home"), ("away", "home", "away")):
        xg = m[f"{me}_xg"] - m[f"{op}_xg"]
        pens = m[f"{me}_pen_attempts"] - m[f"{op}_pen_attempts"]
        rows.append(
            pd.DataFrame(
                {
                    "date": m.date,
                    "team": m[f"{me}_team"],
                    "venue": venue,
                    "xg_diff": xg,
                    "pen_diff": pens,
                    "npxg_diff": xg - pen_xg * pens,
                }
            )
        )
    return pd.concat(rows, ignore_index=True).sort_values(["team", "date"]).reset_index(drop=True)


def compare(tv: pd.DataFrame, sigma: float, pred_sd: float, prior_sd: float, block: int) -> dict[str, Any]:
    err = tv.xg_diff - tv.npxg_diff  # flat-rate figure minus exact figure
    g = tv.groupby(["team", "venue"]).npxg_diff
    n = g.transform("size")
    centre = (g.transform("sum") - tv.npxg_diff) / (n - 1).where(n > 1)
    z = float(norm.ppf(0.9))
    ok = centre.notna()
    inside_exact = (tv.npxg_diff - centre).abs() <= z * pred_sd
    inside_flat = (tv.xg_diff - centre).abs() <= z * pred_sd
    flips = int((inside_exact != inside_flat)[ok].sum())

    prec = 1 / prior_sd**2 + block / sigma**2
    post_sd = prec**-0.5
    shifts = []
    for _, t in tv.groupby("team"):
        e = err.loc[t.index].to_numpy()
        for k in range(0, len(e) - block + 1, block):
            shifts.append(e[k : k + block].sum() / sigma**2 / prec)
    s = np.abs(np.array(shifts)) if shifts else np.zeros(1)
    return {
        "team_matches": len(tv),
        "team_matches_with_penalty_share": float((tv.pen_diff != 0).mean()),
        "error_sd": float(err.std(ddof=0)),
        "error_abs_max": float(err.abs().max()),
        "interval_checks": int(ok.sum()),
        "interval_flips": flips,
        "interval_flip_share": flips / max(int(ok.sum()), 1),
        "effect_shift": {
            "block_matches": block,
            "blocks": len(shifts),
            "posterior_sd": post_sd,
            "median_abs": float(np.median(s)),
            "p90_abs": float(np.quantile(s, 0.9)),
            "max_abs": float(s.max()),
            "max_abs_in_posterior_sd": float(s.max() / post_sd),
        },
    }


def load(cfg: dict[str, Any]) -> pd.DataFrame:
    proc = ROOT / cfg["paths"]["processed"]
    pens = pd.read_parquet(proc / "penalties.parquet")
    fpl = pd.read_parquet(proc / "fpl_team_matches.parquet")
    m = pd.read_parquet(proc / "matches.parquet")[["match_id", "home_team", "away_team", "red_known"]]
    d = pens.merge(fpl[["match_id", "date", "home_xg_fpl", "away_xg_fpl"]], on="match_id").merge(
        m, on="match_id"
    )
    d = d[d.red_known.astype(bool)].rename(columns={"home_xg_fpl": "home_xg", "away_xg_fpl": "away_xg"})
    return d.assign(date=pd.to_datetime(d.date))


def main() -> None:
    cfg = load_config()
    frozen = json.loads((ROOT / cfg["paths"]["forecasts"] / "2026-11-20.json").read_text(encoding="utf-8"))
    d = frozen["detectability"]
    z = float(norm.ppf(0.9))
    widths = [f["npxg_diff_interval"][1] - f["npxg_diff_interval"][0] for f in frozen["united_fixtures"]]
    pred_sd = float(np.hypot(np.mean(widths) / (2 * z), d["sigma"]))
    m = load(cfg)
    tv = team_view(m, PEN_XG)
    out = {
        "what": "cost of a flat penalty rate in the tracker's npxG difference, 2025-26 Premier League",
        "data": "Opta team xG (FPL); penalty attempts = Transfermarkt penalty goals + FPL misses; "
        "red-card matches excluded",
        "matches": len(m),
        "pen_xg": PEN_XG,
        "sigma": d["sigma"],
        "predictive_sd": pred_sd,
        "prior_sd": d["effect_sd_now"],
    }
    runs = {b: compare(tv, d["sigma"], pred_sd, d["effect_sd_now"], b) for b in (5, 10, 19)}
    out["match_level"] = {k: v for k, v in runs[5].items() if k != "effect_shift"}
    out["effect_shift_by_block"] = [r["effect_shift"] for r in runs.values()]
    path = ROOT / cfg["paths"]["docs_data"] / "penalty_check.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
