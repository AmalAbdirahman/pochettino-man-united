"""Tracker (methods section 7): compare each new United league match with the frozen forecast.

python -m pochettino_fit.tracker                  # local: as below, plus the FotMob cross-check
python -m pochettino_fit.tracker --results-only   # daily job: the same tracker, never reads FotMob

Reads the ORIGINAL frozen forecast (the earliest file in docs/forecasts/, never written to), the live
football-data season file and the hand penalty file (tracker.penalties_file). United's npxG per match is
football-data xG minus PEN_XG per penalty attempt (sources.united_npxg_from_fd, v2 session 1); a match
with no row in the penalty file gets the flat penalty rate and is marked "estimated". Every gameweek after
the freeze is matched to its frozen fixture. Writes data/processed/tracker_local.json (everything) and
docs/data/tracker.json (publishable fields only: per-match xG values stay local). tracker.publication
picks what else is public: derived_only (results, frozen bands and our model outputs) or results_only.
See docs/tracker_plan.md.

His effect is updated with a normal update between full refits (methods 7): each match gives one noisy
observation of his effect, actual npxG difference minus the frozen baseline-run expectation, with the
manager model's match noise sd sigma. The model's unit is 11 v 11 and football-data has no red-card
minute, so matches with a red card are left out of the headline update; `effect_with_red_cards` keeps
them, as a sensitivity line. The local FotMob notes are optional: if present (and not --results-only),
the per-match gap in npxG difference between football-data and FotMob goes to the local file only.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from pochettino_fit import sources as S
from pochettino_fit.config import ROOT, load_config
from pochettino_fit.export import refresh_manifest
from pochettino_fit.features import name_key

# per-match third-party xG values and the FotMob cross-check: kept local in every mode
LOCAL_FIELDS = ("actual_npxg_diff", "observed_effect", "chance_quality_conceded", "fotmob_check")
# our model outputs computed from xG (published under derived_only, dropped under results_only)
MODEL_FIELDS = (
    "effect",
    "effect_with_red_cards",
    "effect_through_match",
    "inside_interval",
    "inside_interval_share",
)
MODES = ("derived_only", "results_only")
NOTES = {
    "derived_only": "Per-match xG values (football-data.co.uk) are kept local. This file holds results, the "
    "frozen bands and our own model outputs only. npxG = football-data xG minus 0.79 per penalty attempt; "
    "'estimated' marks a match with no penalty record (flat penalty rate).",
    "results_only": "Results and the frozen bands only. Nothing computed from xG is published.",
}
STRIP = ("afc", "fc", "&", "and", "hove", "albion")


def club_key(name: str) -> str:
    """'Brighton & Hove Albion' and 'Brighton' both become 'brighton'; 'AFC Bournemouth' -> 'bournemouth'."""
    return " ".join(w for w in name_key(name).split() if w not in STRIP)


def guarded_write(path: Path, obj: Any, forecasts_dir: Path) -> None:
    """Write JSON, refusing any path inside the frozen forecasts folder."""
    if path.resolve().is_relative_to(forecasts_dir.resolve()):
        raise PermissionError(f"refusing to write {path}: frozen forecasts are never touched")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def original_forecast(forecasts_dir: Path) -> tuple[Path, dict[str, Any]]:
    files = sorted(forecasts_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"no frozen forecast in {forecasts_dir}: run forecast --freeze first")
    return files[0], json.loads(files[0].read_text(encoding="utf-8"))


def same_club(a: str, b: str) -> bool:
    """Equal club keys, or one key's words start the other's ('newcastle' and 'newcastle united')."""
    wa, wb = club_key(a).split(), club_key(b).split()
    n = min(len(wa), len(wb))
    return n > 0 and wa[:n] == wb[:n]


def match_fixture(fixtures: list[dict[str, Any]], opponent: str, venue: str) -> int:
    """The one frozen fixture with this venue and club; exact names win over short-name matches."""
    at_venue = [(i, f) for i, f in enumerate(fixtures) if f["venue"] == venue]
    hits = [i for i, f in at_venue if club_key(f["opponent"]) == club_key(opponent)]
    if not hits:
        hits = [i for i, f in at_venue if same_club(f["opponent"], opponent)]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} frozen fixtures match {opponent} ({venue})")
    return hits[0]


def predictive_interval(fx: dict[str, Any], sigma: float) -> list[float]:
    """Interval for the match's ACTUAL npxG difference: the frozen interval covers the expected value only
    (parameter uncertainty), so add the match noise sigma; normal approximation at the same level."""
    z = float(norm.ppf((1 + fx["interval"]) / 2))
    lo, hi = fx["npxg_diff_interval"]
    sd = float(np.hypot((hi - lo) / (2 * z), sigma))
    return [fx["npxg_diff_mean"] - z * sd, fx["npxg_diff_mean"] + z * sd]


def per_match(row: pd.Series, fx: dict[str, Any], sigma: float) -> dict[str, Any]:
    actual = float(row.npxg_for - row.npxg_against)
    lo, hi = predictive_interval(fx, sigma)
    return {
        "gameweek": int(row.gameweek),
        "opponent": fx["opponent"],
        "venue": fx["venue"],
        "goals_for": int(row.goals_for),
        "goals_against": int(row.goals_against),
        "points": int(row.points),
        "expected_points": fx["expected_points"],
        "p_win_draw_loss": fx["p_win_draw_loss"],
        "forecast_npxg_diff_mean": fx["npxg_diff_mean"],
        "frozen_expected_npxg_diff_interval": fx["npxg_diff_interval"],
        "predictive_npxg_diff_interval": [lo, hi],
        "interval": fx["interval"],
        "inside_interval": bool(lo <= actual <= hi),
        "actual_npxg_diff": actual,
        "observed_effect": actual - fx["baseline_npxg_diff_mean"],
        "red_card": bool(getattr(row, "red_card", False)),
        "npxg_basis": str(getattr(row, "npxg_basis", "exact")),
    }


def points_band(
    fixtures: list[dict[str, Any]], idx: list[int], actual: int, levels: list[float]
) -> dict[str, Any]:
    """Frozen-forecast distribution of United's points over the fixtures played so far."""
    digits = [np.frombuffer(fixtures[i]["points_draws"].encode(), np.uint8) - 48 for i in idx]
    draws = np.sum(digits, axis=0)
    out: dict[str, Any] = {
        "matches": len(idx),
        "actual": actual,
        "forecast_median": float(np.median(draws)),
        "forecast_mean": float(draws.mean()),
        "pit": float(np.mean(draws < actual) + 0.5 * np.mean(draws == actual)),
    }
    for lv in levels:
        out[f"{int(lv * 100)}"] = [float(q) for q in np.quantile(draws, [(1 - lv) / 2, (1 + lv) / 2])]
    out["inside_80"] = bool(out["80"][0] <= actual <= out["80"][1]) if "80" in out else None
    return out


def effect_update(
    prior_mean: float,
    prior_sd: float,
    sigma: float,
    obs: list[float],
    base_cov: np.ndarray | None = None,
    base_effect_cov: np.ndarray | None = None,
) -> dict[str, Any]:
    """Normal update of his effect. Each observation is effect + error of the frozen baseline + match noise.

    base_cov (matches, matches): covariance of the baseline errors; they are shared between matches (the
    same United rating), so they do not average out. base_effect_cov: their covariance with his effect.
    Without them the baseline is taken as exact and every match adds 1/sigma^2 of precision."""
    n = len(obs)
    k_ = np.zeros((n, n)) if base_cov is None else np.asarray(base_cov, float)
    c = np.zeros(n) if base_effect_cov is None else np.asarray(base_effect_cov, float)
    with_obs = prior_sd**2 + c  # covariance of his effect with each observation
    total = prior_sd**2 + c[:, None] + c[None, :] + k_ + sigma**2 * np.eye(n)
    gain = np.linalg.solve(total, with_obs) if n else np.zeros(0)
    mean = float(prior_mean + gain @ (np.asarray(obs, float) - prior_mean))
    sd = float(np.sqrt(prior_sd**2 - gain @ with_obs))
    k = float(norm.ppf(0.9))
    return {
        "matches": len(obs),
        "mean": mean,
        "sd": sd,
        "80": [mean - k * sd, mean + k * sd],
        "p_positive": float(norm.cdf(mean / sd)),
        "prior_mean": prior_mean,
        "prior_sd": prior_sd,
        "sigma": sigma,
        "baseline_error": base_cov is not None,
        "method": "normal update between refits (methods section 7)",
    }


def chance_quality(fm: pd.DataFrame) -> dict[str, float]:
    return {
        "matches": len(fm),
        "npxg_per_shot_against": float(fm.npxg_against.sum() / fm.shots_against.sum()),
        "big_chances_against_per_match": float(fm.big_chances_against.mean()),
        "npxg_against_per_match": float(fm.npxg_against.mean()),
    }


def track(
    frozen: dict[str, Any], fm: pd.DataFrame, levels: list[float], base_err: dict[str, Any] | None = None
) -> dict[str, Any]:
    """base_err: docs/data/baseline_error.json, the uncertainty of the frozen baseline by fixture."""
    fixtures, first = frozen["united_fixtures"], frozen["united_now"]["played"] + 1
    fm = fm.sort_values("gameweek")
    before, after = fm[fm.gameweek < first], fm[fm.gameweek >= first]
    idx = [match_fixture(fixtures, r.opponent, r.venue) for r in after.itertuples()]
    if len(set(idx)) != len(idx):
        raise ValueError("the same frozen fixture matched twice")
    d = frozen["detectability"]
    rows = [per_match(r, fixtures[i], d["sigma"]) for (_, r), i in zip(after.iterrows(), idx, strict=True)]
    prior = (d["effect_mean"], d["effect_sd_now"], d["sigma"])
    cov, cov_e = (None, None)
    if base_err is not None:
        if base_err["fixtures"] != [f"{f['opponent']} ({f['venue']})" for f in fixtures]:
            raise ValueError("baseline_error.json does not list the frozen fixtures in order")
        cov, cov_e = np.array(base_err["covariance"]), np.array(base_err["covariance_with_effect"])

    def upd(keep: list[bool]) -> dict[str, Any]:
        obs = [r["observed_effect"] for r, k in zip(rows, keep, strict=True) if k]
        j = [i for i, k in zip(idx, keep, strict=True) if k]
        errs = () if cov is None else (cov[np.ix_(j, j)], cov_e[j])
        return effect_update(*prior, obs, *errs)

    out: dict[str, Any] = {
        "matches": rows,
        "effect_through_match": len(rows),
        "effect": {
            **upd([not r["red_card"] for r in rows]),
            "red_card_matches_left_out": sum(r["red_card"] for r in rows),
        },
        "effect_with_red_cards": upd([True] * len(rows)),
    }
    if cov is not None:
        every = effect_update(*prior, [prior[0]] * len(fixtures), cov, cov_e)
        out["effect_sd_at_season_end"] = every["sd"]
    if rows:
        out["cumulative_points"] = points_band(fixtures, idx, sum(r["points"] for r in rows), levels)
        pts = np.cumsum([r["points"] for r in rows])
        out["cumulative_by_match"] = [
            points_band(fixtures, idx[:k], int(pts[k - 1]), levels) for k in range(1, len(rows) + 1)
        ]
        out["inside_interval_share"] = float(np.mean([r["inside_interval"] for r in rows]))
        if {"shots_against", "big_chances_against"} <= set(fm.columns):
            out["chance_quality_conceded"] = {
                "before": chance_quality(before),
                "since": chance_quality(after),
            }
    return out


def frozen_names(frozen: dict[str, Any], fdu: pd.DataFrame, names: dict[int, str]) -> pd.DataFrame:
    """Rename football-data opponents after the freeze to the frozen fixture's name (by Transfermarkt id)."""
    fixtures, first = frozen["united_fixtures"], frozen["united_now"]["played"] + 1
    by_key = {(names[f["opponent_tm_id"]], f["venue"]): f["opponent"] for f in fixtures}
    out = fdu.copy()
    for i, r in out[out.gameweek >= first].iterrows():
        key = (r.opponent, r.venue)
        if key not in by_key:
            raise ValueError(f"no frozen fixture for {r.opponent} ({r.venue})")
        out.at[i, "opponent"] = by_key[key]
    return out


def fotmob_check(fdu: pd.DataFrame, fm: pd.DataFrame) -> list[dict[str, Any]]:
    """Per gameweek in both: football-data npxG difference minus the FotMob one (local file only)."""
    j = fdu.merge(fm, on="gameweek", suffixes=("", "_fm"))
    out = []
    for r in j.itertuples():
        if (r.goals_for, r.goals_against) != (r.goals_for_fm, r.goals_against_fm):
            raise ValueError(f"gameweek {r.gameweek}: football-data and FotMob scores differ")
        gap = (r.npxg_for - r.npxg_against) - (r.npxg_for_fm - r.npxg_against_fm)
        basis = getattr(r, "npxg_basis", "exact")
        out.append({"gameweek": int(r.gameweek), "npxg_basis": basis, "npxg_diff_gap": float(gap)})
    return out


def lags_published(published: dict[str, Any], out: dict[str, Any]) -> bool:
    """True if the new run has fewer matches than the published file (results file behind): keep the published
    one. A score that differs from the published one for the same match is an error."""
    for old, new in zip(published["matches"], out["matches"], strict=False):
        same = (old["opponent"], old["venue"]) == (new["opponent"], new["venue"])
        if not same or (old["goals_for"], old["goals_against"]) != (new["goals_for"], new["goals_against"]):
            raise ValueError(f"{old['opponent']} ({old['venue']}): the tracker and football-data differ")
    return len(out["matches"]) < len(published["matches"])


README_START, README_END = "<!-- tracker-line", "<!-- /tracker-line -->"


def tracker_sentence(c: dict[str, Any]) -> str:
    """The headline's tracker sentence (the page builds the same words in trackerLine)."""
    n = "1 league match" if c["matches"] == 1 else f"{c['matches']} league matches"
    verdict = "inside the band" if c["inside_80"] else "outside the band, a miss"
    return (
        f"Since the freeze: {c['actual']} points from {n}, against a frozen 80% band of "
        f"{int(c['80'][0])} to {int(c['80'][1])}: {verdict}."
    )


def readme_with_tracker(readme: str, pub: dict[str, Any], today: str) -> str:
    """Rewrite the README's tracker bullet between its markers, naming the file and the copy date."""
    start, end = readme.index(README_START), readme.index(README_END)
    head = readme[start : readme.index("\n", start) + 1]
    if "cumulative_points" not in pub:
        return readme
    last = pub["matches"][-1]
    line = (
        f"- {tracker_sentence(pub['cumulative_points'])}\n"
        f"  (Tracker `docs/data/tracker.json`, copied {today}, "
        f"after {last['opponent']} {last['venue']}.)\n"
    )
    return readme[:start] + head + line + readme[end:]


def update_readme(pub: dict[str, Any]) -> bool:
    """Rewrite the bullet only if its content changed (not just the date), so daily runs do not churn."""
    import datetime as dt
    import re

    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    new = readme_with_tracker(text, pub, dt.date.today().isoformat())
    undated = lambda t: re.sub(r"copied \d{4}-\d{2}-\d{2}", "copied", t)  # noqa: E731
    if undated(new) == undated(text):
        return False
    path.write_text(new, encoding="utf-8")
    return True


def publishable(out: dict[str, Any], mode: str) -> dict[str, Any]:
    """The public tracker file. Per-match xG values are dropped in every mode; no mode keeps them."""
    if mode not in MODES:
        raise ValueError(f"tracker.publication must be one of {MODES}, not {mode!r}")
    drop = LOCAL_FIELDS + (MODEL_FIELDS if mode == "results_only" else ())
    pub = {k: v for k, v in out.items() if k not in drop}
    pub["matches"] = [{k: v for k, v in r.items() if k not in drop} for r in out["matches"]]
    pub["publication"], pub["note"] = mode, NOTES[mode]
    return pub


def main() -> None:
    from pochettino_fit import market as M
    from pochettino_fit.dataset import PEN_XG

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-only", action="store_true", help="never read the FotMob notes (daily job)")
    args = p.parse_args()
    cfg = load_config()
    tc, fdir = cfg["tracker"], ROOT / cfg["paths"]["forecasts"]
    path, frozen = original_forecast(fdir)
    fd = S.load_fd_season(M.live_path(cfg, cfg["forecast"]["season"]))
    pens = S.load_penalty_file(ROOT / tc["penalties_file"])
    fdu = S.united_npxg_from_fd(fd, pens, cfg["market"]["united_alias"], PEN_XG, tc["flat_penalty_attempts"])
    fdu = frozen_names(frozen, fdu, M.fd_ids(cfg))
    base_err = json.loads(
        (ROOT / cfg["paths"]["docs_data"] / "baseline_error.json").read_text(encoding="utf-8")
    )
    out = {
        "frozen_forecast": path.name,
        "frozen_on": frozen["frozen_on"],
        **track(frozen, fdu, cfg["forecast"]["interval_levels"], base_err),
    }
    notes = ROOT / cfg["paths"]["raw"] / "united_2026_27_fotmob.csv"
    if not args.results_only and notes.exists():
        out["fotmob_check"] = fotmob_check(fdu, S.load_fotmob_united(ROOT / cfg["paths"]["raw"]))
        for c in out["fotmob_check"]:
            print(f"  FotMob check gw {c['gameweek']:>2} ({c['npxg_basis']}): gap {c['npxg_diff_gap']:+.2f}")
    pub_path = ROOT / cfg["paths"]["docs_data"] / "tracker.json"
    published = json.loads(pub_path.read_text(encoding="utf-8")) if pub_path.exists() else {"matches": []}
    if lags_published(published, out):
        print(
            f"football-data is behind the published tracker ({len(out['matches'])} matches); nothing written"
        )
        return
    guarded_write(ROOT / cfg["paths"]["processed"] / "tracker_local.json", out, fdir)
    pub = publishable(out, tc["publication"])
    guarded_write(pub_path, pub, fdir)
    update_readme(pub)
    e, er = out["effect"], out["effect_with_red_cards"]
    print(
        f"{len(out['matches'])} matches since the freeze; effect over {e['matches']} without red cards "
        f"{e['mean']:+.3f} (80% {e['80'][0]:+.3f} to {e['80'][1]:+.3f}), P(>0) {e['p_positive']:.2f}; "
        f"with red cards ({er['matches']}) {er['mean']:+.3f}"
    )
    est = sum(m["npxg_basis"] == "estimated" for m in out["matches"])
    print(f"npxG checks: {len(out['matches'])} ({est} estimated, no penalty record)")
    if "cumulative_points" in out:
        c = out["cumulative_points"]
        print(f"points {c['actual']} vs frozen 80% band {c['80']} (PIT {c['pit']:.2f})")
    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
