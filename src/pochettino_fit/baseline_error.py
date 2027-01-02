"""How uncertain the frozen baseline itself is, fixture by fixture (2027-01-02, post-freeze analysis).

python -m pochettino_fit.baseline_error   -> docs/data/baseline_error.json   (local only)

The tracker estimates his effect as (actual npxG difference) minus (frozen baseline expectation). The
baseline is an estimate too: if United are a little better than the frozen ratings say, every match is
off in the same direction, and that must not be read as his effect. The frozen file stores the baseline's
mean only, so this re-runs the frozen forecast in memory (spread.rerun), refuses to write anything unless
the re-run reproduces the frozen file exactly, and records the covariance between fixtures of the baseline
expectation and its covariance with his effect. Model output only; the frozen file is not touched.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from pochettino_fit import forecast as F
from pochettino_fit import season_sim as sim
from pochettino_fit import spread
from pochettino_fit.config import ROOT, load_config


def key(fx: dict[str, Any]) -> str:
    return f"{fx['opponent']} ({fx['venue']})"


def covariances(base: np.ndarray, effect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """base (draws, fixtures), effect (draws,): fixture covariance, and each fixture's with the effect."""
    c = np.cov(np.column_stack([effect, base]).T)
    return c[1:, 1:], c[0, 1:]


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    path = sorted((ROOT / cfg["paths"]["forecasts"]).glob("*.json"))[0]
    frozen = json.loads(path.read_text(encoding="utf-8"))
    out, runs, _ = spread.rerun(cfg)
    bad = spread.mismatches(out, frozen)
    if bad:
        raise SystemExit(f"re-run does not reproduce {path.name} in {bad}; nothing written")
    m, _, _ = F.league_matches(cfg)
    played = m[
        (m.season == cfg["forecast"]["season"]) & (m.date <= pd.Timestamp(cfg["features"]["data_cutoff"]))
    ]
    fix = sim.remaining_fixtures(played, sorted(set(played.home_team) | set(played.away_team)))
    utd = cfg["profile"]["team_tm_id"]
    ix = np.flatnonzero((fix.home_team == utd) | (fix.away_team == utd))
    sign = np.where(fix.home_team.to_numpy()[ix] == utd, 1, -1)
    diff = {r: (runs[r]["lh"][:, ix] - runs[r]["la"][:, ix]) * sign for r in ("baseline", "pochettino")}
    frozen_means = [f["baseline_npxg_diff_mean"] for f in frozen["united_fixtures"]]
    if not np.allclose(diff["baseline"].mean(0), frozen_means, atol=1e-9):
        raise SystemExit("fixtures are not in the frozen file's order; nothing written")
    cov, with_effect = covariances(diff["baseline"], spread_effect(cfg, m))
    return {
        "what": "Uncertainty of the frozen baseline expectation (npxG difference, United with an average "
        "new coach): covariance between United's remaining fixtures, and with his estimated effect.",
        "source": f"re-run of forecasts/{path.name}, reproduced exactly",
        "fixtures": [key(f) for f in frozen["united_fixtures"]],
        "covariance": np.round(cov, 5).tolist(),
        "covariance_with_effect": np.round(with_effect, 5).tolist(),
        "sd_mean": round(float(np.sqrt(np.diag(cov)).mean()), 3),
    }


def spread_effect(cfg: dict[str, Any], m: pd.DataFrame) -> np.ndarray:
    """His effect draws, as the frozen forecast used them."""
    from pochettino_fit.strength_model import fit_strength
    from pochettino_fit.united_effects import manager_draws

    cutoff = pd.Timestamp(cfg["features"]["data_cutoff"])
    st = fit_strength(m[m.date <= cutoff], cutoff + pd.Timedelta(days=1), cfg["forecast"]["half_life_days"])
    return manager_draws(cfg, m, st, cfg["profile"]["team_tm_id"])["theta_p"]


def main() -> None:
    from pochettino_fit.export import refresh_manifest

    cfg = load_config()
    out = run(cfg)
    path = ROOT / cfg["paths"]["docs_data"] / "baseline_error.json"
    path.write_text(json.dumps(out) + "\n", encoding="utf-8")
    c = np.array(out["covariance"])
    s = np.sqrt(np.diag(c))
    print(f"baseline sd per fixture {s.min():.2f} to {s.max():.2f}; {len(s)} fixtures; written {path}")
    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
