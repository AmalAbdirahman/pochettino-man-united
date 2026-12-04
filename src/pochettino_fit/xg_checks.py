"""Compare xG sources and calibrate FPL (Opta) xG against Understat (post-freeze, session 3).

python -m pochettino_fit.xg_checks            # local checks, printed only (FotMob values are never written)

Checks: FPL against the FotMob notes for United 2026-27, and FPL against football-data for 2026-27.
Calibration: on 2025-26 matches with both Understat and FPL xG, FPL team xG = a + b * Understat team xG
(both include penalties), one row per team-match.
"""

import argparse
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from pochettino_fit import fpl as P
from pochettino_fit import sources as S
from pochettino_fit.config import ROOT, load_config


def agreement(a: pd.Series, b: pd.Series) -> dict[str, float]:
    d = (a.to_numpy() - b.to_numpy()).astype(float)
    return {
        "n": len(d),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "corr": float(np.corrcoef(a, b)[0, 1]),
        "mean_abs_diff": float(np.abs(d).mean()),
        "max_abs_diff": float(np.abs(d).max()),
    }


def united_sides(t: pd.DataFrame, fpl_name: str) -> pd.DataFrame:
    """United's FPL rows as for/against, in date order."""
    u = t[(t.home_fpl == fpl_name) | (t.away_fpl == fpl_name)].sort_values("date")
    home = u.home_fpl == fpl_name
    return pd.DataFrame(
        {
            "date": u.date.to_numpy(),
            "opponent": u.away_fpl.where(home, u.home_fpl).to_numpy(),
            "xg_for": u.home_xg_fpl.where(home, u.away_xg_fpl).to_numpy(),
            "xg_against": u.away_xg_fpl.where(home, u.home_xg_fpl).to_numpy(),
        }
    )


def calibrate(y: pd.Series, x: pd.Series, level: float) -> dict[str, Any]:
    """Ordinary least squares y = a + b x with t intervals at the given level."""
    xv, yv = x.to_numpy(float), y.to_numpy(float)
    X = np.column_stack([np.ones_like(xv), xv])
    coef, res, *_ = np.linalg.lstsq(X, yv, rcond=None)
    n, k = X.shape
    s2 = float(np.sum((yv - X @ coef) ** 2) / (n - k))
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t = float(stats.t.ppf((1 + level) / 2, n - k))
    iv = [[float(c - t * e), float(c + t * e)] for c, e in zip(coef, se, strict=True)]
    return {
        "n": n,
        "level": level,
        "intercept": float(coef[0]),
        "intercept_interval": iv[0],
        "slope": float(coef[1]),
        "slope_interval": iv[1],
        "residual_sd": s2**0.5,
        "r2": float(1 - s2 * (n - k) / np.sum((yv - yv.mean()) ** 2)),
    }


def fotmob_check(fpl: pd.DataFrame, cfg: dict[str, Any]) -> str:
    fm = S.load_fotmob_united(ROOT / cfg["paths"]["raw"]).sort_values("gameweek")
    u = united_sides(fpl[fpl.season == cfg["appointment"]["season"]], "Man Utd")
    fm = fm.head(len(u)).reset_index(drop=True)
    aliases = cfg["fpl"]["aliases"]
    if not all(P.same(o, f, aliases) for o, f in zip(u.opponent, fm.opponent, strict=True)):
        return "opponents do not line up; check skipped"
    s = agreement(pd.concat([u.xg_for, u.xg_against]), pd.concat([fm.xg_for, fm.xg_against]))
    return f"FPL vs FotMob, United 2026-27 (team-matches; a = FPL, b = FotMob): {fmt(s)}"


def fd_check(fpl: pd.DataFrame, m: pd.DataFrame) -> str:
    j = fpl.merge(m[["match_id", "home_xg_fd", "away_xg_fd"]], on="match_id").dropna(subset=["home_xg_fd"])
    s = agreement(pd.concat([j.home_xg_fpl, j.away_xg_fpl]), pd.concat([j.home_xg_fd, j.away_xg_fd]))
    return f"FPL vs football-data, 2026-27 (team-matches; a = FPL, b = football-data): {fmt(s)}"


def fmt(s: dict[str, float]) -> str:
    return (
        f"n {s['n']}, means {s['mean_a']:.3f} vs {s['mean_b']:.3f}, correlation {s['corr']:.3f}, "
        f"mean abs diff {s['mean_abs_diff']:.3f}, max abs diff {s['max_abs_diff']:.3f}"
    )


def load(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    proc = ROOT / cfg["paths"]["processed"]
    return pd.read_parquet(proc / "fpl_team_matches.parquet"), pd.read_parquet(proc / "matches.parquet")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = load_config()
    fpl, m = load(cfg)
    print(fotmob_check(fpl, cfg))
    print(fd_check(fpl, m))


if __name__ == "__main__":
    main()
