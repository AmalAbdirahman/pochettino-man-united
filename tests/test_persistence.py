"""Manager persistence report: the second-forecast rule and the generated write-up."""

import pytest

pytest.importorskip("pymc")

from pochettino_fit import persistence as P  # noqa: E402


def iv(mean: float, lo: float, hi: float) -> dict:
    return {"mean": mean, "q05": lo, "q95": hi, "median": mean}


def fit(sigma_mu: float, poch_now: float) -> dict:
    est = {n: iv(0.1, 0.05, 0.15) for n in P.SCALARS}
    est["sigma_mu"] = iv(sigma_mu, sigma_mu / 2, sigma_mu * 1.5)
    who = {"mu": iv(0.0, -0.1, 0.1), "theta_now": iv(poch_now, poch_now - 0.37, poch_now + 0.37)}
    return {
        "estimates": est,
        "pochettino": who,
        "carrick": who,
        "diagnostics": {"divergences": 0, "max_rhat": 1.01},
    }


def test_rule_proposes_a_second_forecast_only_for_a_large_shift() -> None:
    small = P.differs_a_lot(fit(0.06, 0.03), fit(0.15, 0.10))
    assert small["sigma_mu_at_least_doubles"] and not small["propose_second_forecast"]
    big = P.differs_a_lot(fit(0.06, 0.03), fit(0.06, 0.50))
    assert big["propose_second_forecast"] and big["pochettino_now_shift"] == pytest.approx(0.47)


def test_markdown_reports_every_run_and_the_decision() -> None:
    syn = {
        f"{w}_{m}": {
            "estimates": fit(0.1, 0.0)["estimates"],
            "truth": {"sigma_mu": 0.15, "tau": 0.12, "gamma": 0.7, "half_life": 0.99, "sigma_xi": 0.15},
            "mu_recovery": {"cov90": 0.9},
            "diagnostics": {"divergences": 0, "max_rhat": 1.01},
        }
        for w in P.WORLDS
        for m in P.MODELS
    }
    r = {
        "real_data_counts": {
            "club_seasons": 1200,
            "club_seasons_with_mid_season_change": 150,
            "managers": 400,
            "managers_with_two_or_more_clubs": 120,
        },
        "synthetic": syn,
        "real": {"base": fit(0.06, 0.03), "club_season": fit(0.15, 0.05)},
        "rule": P.differs_a_lot(fit(0.06, 0.03), fit(0.15, 0.05)),
        "evaluated_at": "2026-11-18",
    }
    md = P.markdown(r, "2026-12-04")
    assert md.count("| shocks |") == 2 and md.count("| control |") == 2
    assert "150 had a mid-season managerial change" in md
    assert "No second forecast proposed" in md and "do not edit by hand" in md
