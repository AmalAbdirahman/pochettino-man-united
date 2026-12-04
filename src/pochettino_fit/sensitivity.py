"""How much do the xG inputs move the forecast? Three re-runs of the frozen forecast's code (post-freeze).

python -m pochettino_fit.sensitivity   # -> docs/data/sensitivity_xg.json

(a) current inputs: must reproduce the frozen forecast exactly, or nothing is written;
(b) calibrated and gap-filled: FPL (Opta) npxG fills the late-2025-26 matches with no Understat xG and
    replaces the flat-penalty football-data values for 2026-27; every Opta-based value (United's FotMob notes
    included) is mapped onto Understat's scale by matching mean and spread on 2025-26; penalties per match
    where known;
(c) 2026-27 data only (strength window from 1 July 2026), current inputs.
The frozen file is only read. Same seed and code path as forecast.run, via spread.rerun.
"""

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from pochettino_fit import forecast as F
from pochettino_fit.config import ROOT, load_config
from pochettino_fit.export import refresh_manifest
from pochettino_fit.spread import mismatches, rerun

SIDES = ("home", "away")


@dataclass(frozen=True)
class ScaleMap:
    """Opta npxG -> Understat scale: same mean and spread as Understat on the matches both cover."""

    mean_opta: float
    mean_understat: float
    sd_ratio: float  # sd(Opta) / sd(Understat)

    @classmethod
    def fit(cls, opta: pd.Series, understat: pd.Series) -> "ScaleMap":
        return cls(float(opta.mean()), float(understat.mean()), float(opta.std() / understat.std()))

    def apply(self, x: np.ndarray) -> np.ndarray:
        return self.mean_understat + (np.asarray(x, float) - self.mean_opta) / self.sd_ratio


def fpl_npxg(cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """FPL npxG per match: xG minus penalty xG per attempt, or a flat rate where attempts are unknown."""
    proc, sv = ROOT / cfg["paths"]["processed"], cfg["sensitivity"]
    f = pd.read_parquet(proc / "fpl_team_matches.parquet")
    pen = pd.read_parquet(proc / "penalties.parquet")
    f = f.merge(pen[["match_id", "home_pen_attempts", "away_pen_attempts"]], on="match_id", how="left")
    rate = float(pd.concat([pen.home_pen_attempts, pen.away_pen_attempts]).mean())
    flat = sv["opta_penalty_xg"] * rate
    for s in SIDES:
        known = f[f"{s}_pen_attempts"].notna()
        sub = np.where(known, sv["opta_penalty_xg"] * f[f"{s}_pen_attempts"].fillna(0), flat)
        f[f"{s}_npxg_fpl"] = (f[f"{s}_xg_fpl"] - sub).clip(lower=0.05)
    known = int(f.home_pen_attempts.notna().sum())
    return f, {
        "matches_with_penalty_counts": known,
        "fpl_matches_with_flat_penalty_rate_incl_united": len(f) - known,
        "flat_opta_penalty_xg_per_team_match": flat,
    }


def stack(df: pd.DataFrame, cols: tuple[str, str]) -> pd.Series:
    return pd.concat([df[cols[0]], df[cols[1]]], ignore_index=True)


def fit_map(m: pd.DataFrame, f: pd.DataFrame, season: str) -> ScaleMap:
    j = m[(m.season == season) & (m.xg_source == "understat")].merge(f, on="match_id")
    return ScaleMap.fit(stack(j, ("home_npxg_fpl", "away_npxg_fpl")), stack(j, ("home_npxg", "away_npxg")))


def calibrated(m: pd.DataFrame, f: pd.DataFrame, mp: ScaleMap) -> pd.DataFrame:
    """Understat rows unchanged; rows without Understat xG take FPL npxG; Opta values mapped to Understat."""
    out = m.copy()
    fi = f.set_index("match_id")
    fill = out.xg_source.isna() & out.match_id.isin(fi.index)
    fot = out.xg_source == "fotmob"
    for s in SIDES:
        col = f"{s}_npxg"
        out.loc[fill, col] = mp.apply(fi.loc[out.match_id[fill], f"{s}_npxg_fpl"].to_numpy())
        out.loc[fot, col] = mp.apply(out.loc[fot, col].to_numpy())
    return out


def window(m: pd.DataFrame, start: str) -> pd.DataFrame:
    return m[m.date >= pd.Timestamp(start)].reset_index(drop=True)


def summary(out: dict[str, Any]) -> dict[str, Any]:
    p, c = out["pochettino"]["final_points"], out["contribution"]["points"]
    return {
        "final_points_median": p["median"],
        "final_points_80": p["80"],
        "contribution_mean": c["mean"],
        "contribution_80": c["80"],
    }


def run_all(cfg: dict[str, Any]) -> dict[str, Any]:
    frozen = json.loads(
        sorted((ROOT / cfg["paths"]["forecasts"]).glob("*.json"))[0].read_text(encoding="utf-8")
    )
    m, pen_rate, pen_xg = F.league_matches(cfg)
    a, _, _ = rerun(cfg)
    if bad := mismatches(a, frozen):
        raise SystemExit(f"current inputs do not reproduce the frozen forecast ({bad}); nothing written")
    f, pen_note = fpl_npxg(cfg)
    mp = fit_map(m, f, cfg["sensitivity"]["map_season"])
    b, _, _ = rerun(cfg, (calibrated(m, f, mp), pen_rate, pen_xg))
    c, _, _ = rerun(cfg, (window(m, cfg["sensitivity"]["only_2026_27_from"]), pen_rate, pen_xg))
    return {
        "frozen_forecast": frozen["frozen_on"],
        "variants": {
            "a_current_inputs": {**summary(a), "reproduces_frozen": True},
            "b_calibrated_gap_filled": summary(b),
            "c_2026_27_only": summary(c),
        },
        "scale_map": mp.__dict__,
        "penalties": pen_note,
        "note": "Re-runs with the frozen forecast's code, seed and squad; the frozen file is unchanged. "
        "Derived figures only: no third-party xG values are published.",
    }


def main() -> None:
    cfg = load_config()
    out = run_all(cfg)
    path = ROOT / cfg["paths"]["docs_data"] / "sensitivity_xg.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    for k, v in out["variants"].items():
        print(
            f"{k}: final points {v['final_points_median']:.0f} (80% {v['final_points_80'][0]:.0f} to "
            f"{v['final_points_80'][1]:.0f}); his contribution {v['contribution_mean']:+.2f} "
            f"(80% {v['contribution_80'][0]:+.1f} to {v['contribution_80'][1]:+.1f})"
        )
    print("written", path)
    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
