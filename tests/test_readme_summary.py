"""The README's static summary must match the JSON it quotes."""

import json
from datetime import date

from pochettino_fit.config import ROOT


def long_date(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d:%B %Y}"


def test_readme_summary_matches_json() -> None:
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    fc = json.loads((ROOT / "docs/forecasts/2026-11-20.json").read_text(encoding="utf-8"))
    fit = json.loads((ROOT / "docs/data/fit.json").read_text(encoding="utf-8"))
    c, p = fc["contribution"]["points"], fc["pochettino"]
    lo, hi = (int(v) for v in p["final_points"]["80"])
    ppda, cb = fit["metrics"]["ppda"], fit["chance_baseline"]
    expected = [
        f"{c['mean']:+.1f} points",
        f"(80% range −{-int(c['80'][0])} to +{int(c['80'][1])})",
        f"on {int(p['final_points']['median'])} points (80% range {lo} to {hi})",
        f"median position of {int(p['median_position'])}th",
        f"from {ppda['united_now']['mean']:.1f} under Carrick",
        f"Understat data to {long_date(fit['outgoing_periods']['understat']['last'])})",
        f"to {ppda['united_under_pochettino']['mean']:.1f} under him",
        f"(about {cb['expected_by_chance']:.1f} of {cb['metrics']} would by chance alone)",
        f"about {round(fc['detectability']['matches_needed']['0.10'])} matches",
        f"rest of this season is {fc['united_now']['remaining']}.",
    ]
    if c["80"][0] <= 0 <= c["80"][1]:
        expected.append("‘no detectable effect’ means ‘not enough evidence’, not ‘average’.")
    tr = json.loads((ROOT / "docs/data/tracker.json").read_text(encoding="utf-8"))["cumulative_points"]
    n = "1 league match" if tr["matches"] == 1 else f"{tr['matches']} league matches"
    expected.append(
        f"Since the freeze: {tr['actual']} points from {n}, against a "
        f"frozen 80% band of {int(tr['80'][0])} to {int(tr['80'][1])}: "
        + ("inside the band" if tr["inside_80"] else "outside the band, a miss")
    )
    ob = json.loads((ROOT / "docs/data/odds_backtest.json").read_text(encoding="utf-8"))
    b = ob["pinnacle_closing"][ob["forecast_model"]]
    expected.append(f"in a back-test at {b['cases']} past appointments the market's log score was")
    expected.append(f"{b['log_loss_difference']:.3f} lower")
    mp = json.loads((ROOT / "docs/data/manager_persistence.json").read_text(encoding="utf-8"))
    expected.append(f"finds them (sd {mp['real']['club_season']['estimates']['sigma_xi']['mean']:.2f})")
    missing = [e for e in expected if e not in readme]
    assert not missing, missing
