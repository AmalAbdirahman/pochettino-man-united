"""Compare xG sources and calibrate FPL (Opta) xG against Understat (post-freeze, session 3).

python -m pochettino_fit.xg_checks            # local checks, printed only (FotMob values are never written)
python -m pochettino_fit.xg_checks --calibrate  # also docs/data/xg_calibration.json and a local scatter plot

Checks: FPL against the FotMob notes for United 2026-27, and FPL against football-data for 2026-27.
Calibration: on 2025-26 matches with both Understat and FPL xG, FPL team xG = a + b * Understat team xG
(both include penalties), one row per team-match.
"""

import argparse
import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from pochettino_fit import fpl as P
from pochettino_fit import sources as S
from pochettino_fit.config import ROOT, load_config
from pochettino_fit.export import refresh_manifest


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


def bootstrap_slope(
    y: pd.Series, x: pd.Series, match: np.ndarray, level: float, draws: int, seed: int
) -> list[float]:
    """Slope interval resampling whole matches, so a match's two team rows stay together."""
    rng = np.random.default_rng(seed)
    ids = np.unique(match)
    rows = {i: np.flatnonzero(match == i) for i in ids}
    xv, yv, out = x.to_numpy(float), y.to_numpy(float), []
    for _ in range(draws):
        idx = np.concatenate([rows[i] for i in rng.choice(ids, size=ids.size)])
        out.append(np.polyfit(xv[idx], yv[idx], 1)[0])
    return [float(q) for q in np.quantile(out, [(1 - level) / 2, (1 + level) / 2])]


def pair_sides(j: pd.DataFrame) -> pd.DataFrame:
    """One row per team-match: FPL xG and Understat xG for the same side."""
    parts = [
        pd.DataFrame({"match_id": j.match_id, "fpl": j[f"{s}_xg_fpl"], "understat": j[f"{s}_xg_us"]})
        for s in ("home", "away")
    ]
    return pd.concat(parts, ignore_index=True).sort_values("match_id", kind="stable").reset_index(drop=True)


def understat_xg(cfg: dict[str, Any]) -> pd.DataFrame:
    """Understat total xG (penalties included) per match, by understat_id."""
    md = pd.read_parquet(ROOT / cfg["paths"]["raw"] / "understat_archive" / "understat_metadata.parquet")
    md = md.drop_duplicates("understat_id")
    return pd.DataFrame(
        {
            "understat_id": md.understat_id.astype(int),
            "home_xg_us": md.home_xg.astype(float),
            "away_xg_us": md.away_xg.astype(float),
        }
    )


def calibration_pairs(cfg: dict[str, Any], fpl: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    season = cfg["xg_calibration"]["season"]
    mm = m[(m.season == season) & m.understat_id.notna()][["match_id", "understat_id"]]
    mm = mm.astype({"understat_id": int}).merge(understat_xg(cfg), on="understat_id")
    return pair_sides(fpl[fpl.season == season].merge(mm, on="match_id"))


def scale_summary(pairs: pd.DataFrame) -> dict[str, float]:
    """Both sources are noisy, so the OLS slope of FPL on Understat is pulled towards zero. Report the
    reverse-regression slope (the other bound) and the ratio of spreads, which is free of that pull."""
    rev = np.polyfit(pairs.fpl, pairs.understat, 1)[0]
    return {
        "mean_fpl": float(pairs.fpl.mean()),
        "mean_understat": float(pairs.understat.mean()),
        "sd_ratio_fpl_over_understat": float(pairs.fpl.std() / pairs.understat.std()),
        "slope_from_reverse_regression": float(1 / rev),
    }


def calibration_run(cfg: dict[str, Any], fpl: pd.DataFrame, m: pd.DataFrame) -> dict[str, Any]:
    c = cfg["xg_calibration"]
    pairs = calibration_pairs(cfg, fpl, m)
    fit = calibrate(pairs.fpl, pairs.understat, c["level"])
    fit["slope_interval_match_bootstrap"] = bootstrap_slope(
        pairs.fpl, pairs.understat, pairs.match_id.to_numpy(), c["level"], c["bootstrap_draws"], c["seed"]
    )
    fit.update(scale_summary(pairs))
    out = {
        "what": "FPL team xG = intercept + slope * Understat team xG, penalties included, one row per "
        "team-match",
        "season": c["season"],
        "matches": int(pairs.match_id.nunique()),
        **fit,
        "sources": "FPL via vaastav/Fantasy-Premier-League (data: Premier League); Understat archive. "
        "Derived coefficients only; no match values are published.",
    }
    scatter(pairs, fit, ROOT / cfg["paths"]["processed"] / "xg_calibration_scatter.png")
    return out


def scatter(pairs: pd.DataFrame, fit: dict[str, Any], path: Any) -> None:
    """Local only (per-match values are third-party data)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pairs.understat, pairs.fpl, s=6, alpha=0.4)
    lim = [0, float(max(pairs.understat.max(), pairs.fpl.max()))]
    ax.plot(lim, lim, color="grey", lw=1, label="y = x")
    ax.plot(lim, [fit["intercept"] + fit["slope"] * v for v in lim], lw=1.5, label="fitted line")
    ax.set(xlabel="Understat team xG", ylabel="FPL team xG", title="2025-26, one point per team-match")
    ax.legend()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--calibrate", action="store_true")
    a = p.parse_args()
    cfg = load_config()
    fpl, m = load(cfg)
    print(fotmob_check(fpl, cfg))
    print(fd_check(fpl, m))
    if a.calibrate:
        out = calibration_run(cfg, fpl, m)
        path = ROOT / cfg["paths"]["docs_data"] / "xg_calibration.json"
        path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in out.items() if k not in ("what", "sources")}, indent=1))
        refresh_manifest(cfg)


if __name__ == "__main__":
    main()
