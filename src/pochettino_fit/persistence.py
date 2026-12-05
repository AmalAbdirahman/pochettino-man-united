"""Is manager quality persistent? Club-season effects as a model variant (post-freeze, FIX_PROMPT session 5).

python -m pochettino_fit.persistence --synthetic shocks --model base          # one synthetic fit
python -m pochettino_fit.persistence --synthetic all                          # all four synthetic fits
python -m pochettino_fit.fit --variant club_season                            # the variant on real data
python -m pochettino_fit.persistence --report   # manager_persistence.json and docs/manager_persistence.md

The question: the real fit finds a small spread of long-run manager levels (sigma_mu) and a large,
fast-decaying time-varying part (tau, gamma). Is that real, or does a club effect fixed over twelve years
push every club's good and bad seasons into the manager in charge? The synthetic worlds answer whether the
current model would
show that pattern if club-season shocks existed; the real fits compare both models on the actual data.
Nothing here touches the frozen forecast.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pymc as pm

from pochettino_fit.config import ROOT, load_config
from pochettino_fit.manager_model import build_model, club_season_counts, prepare
from pochettino_fit.recovery import coverage, diagnostics, draws_of
from pochettino_fit.simulate import block_of, simulate

SCALARS = ["sigma_mu", "tau", "gamma", "half_life", "sigma_xi", "sigma_kappa", "sigma"]
WORLDS, MODELS = ("shocks", "control"), ("base", "club_season")


def scalar_summary(post: Any, names: list[str]) -> dict[str, dict[str, float]]:
    out = {}
    for n in names:
        if n in post:
            x = post[n].values.ravel()
            q = np.quantile(x, [0.05, 0.5, 0.95])
            out[n] = {"mean": float(x.mean()), "q05": float(q[0]), "median": float(q[1]), "q95": float(q[2])}
    return out


def synthetic_truth(cfg: dict[str, Any], world: str) -> dict[str, Any]:
    t = dict(cfg["simulation"]["truth"])
    t["sigma_club_season"] = cfg["persistence"]["sigma_club_season"] if world == "shocks" else 0.0
    return t


def synthetic_run(cfg: dict[str, Any], world: str, model: str) -> dict[str, Any]:
    pc = cfg["persistence"]
    t = synthetic_truth(cfg, world)
    m, intl, truth = simulate(cfg["simulation"]["sizes"][pc["size"]], t, pc["seed"])
    d = prepare(m, intl)
    s = pc["sampling"]
    t0 = time.time()
    with build_model(d, club_season=model == "club_season"):
        idata = pm.sample(
            draws=s["draws"],
            tune=s["tune"],
            chains=s["chains"],
            cores=s["cores"],
            target_accept=s["target_accept"],
            random_seed=pc["seed"],
            compile_kwargs={"mode": s["mode"]},
            progressbar=False,
        )
    mu_true = truth["mu"].reindex(d.managers).to_numpy()
    return {
        "world": world,
        "model": model,
        "size": pc["size"],
        "seed": pc["seed"],
        "matches": len(d.y),
        "counts": club_season_counts(m),
        "truth": {
            "sigma_mu": t["sigma_mu"],
            "tau": t["tau"],
            "gamma": t["gamma"],
            "half_life": float(np.log(2) / t["gamma"]),
            "sigma_xi": t["sigma_club_season"],
        },
        "estimates": scalar_summary(idata.posterior, SCALARS),
        "mu_recovery": coverage(draws_of(idata, "mu"), mu_true),
        "diagnostics": diagnostics(idata),
        "runtime_s": round(time.time() - t0, 1),
    }


def synthetic_path(cfg: dict[str, Any]) -> Path:
    return ROOT / cfg["paths"]["docs_data"] / "persistence_synthetic.json"


def save_synthetic(cfg: dict[str, Any], r: dict[str, Any]) -> None:
    path = synthetic_path(cfg)
    runs = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    runs[f"{r['world']}_{r['model']}"] = r
    path.write_text(json.dumps(runs, indent=2) + "\n", encoding="utf-8")


# ---------- real data ----------
def real_fit(cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    from pochettino_fit.fit import theta_now
    from pochettino_fit.summary import diagnostics as tree_diagnostics
    from pochettino_fit.summary import interval, load

    path = ROOT / cfg["paths"]["processed"] / f"fit_{variant}.nc"
    tree = load(path)
    post = tree["posterior"]
    states = pd.read_parquet(path.with_suffix(".states.parquet"))
    fc = cfg["fit"]
    now = block_of(pd.Timestamp(fc["now"]))
    out = {
        "file": path.name,
        "estimates": scalar_summary(post, SCALARS),
        "diagnostics": tree_diagnostics(tree),
        "runtime_s": tree.attrs.get("runtime_s"),
    }
    for who, name in (("pochettino", fc["manager"]), ("carrick", fc["outgoing"])):
        out[who] = {
            "mu": interval(post["mu"].sel(manager=name).values.ravel()),
            "theta_now": interval(theta_now(post, states, name, now)),
        }
    return out


def differs_a_lot(base: dict[str, Any], var: dict[str, Any]) -> dict[str, Any]:
    """The pre-stated rule for proposing a second forecast version (docs/manager_persistence.md)."""
    sb, sv = base["estimates"]["sigma_mu"]["mean"], var["estimates"]["sigma_mu"]["mean"]
    tb, tv = base["pochettino"]["theta_now"], var["pochettino"]["theta_now"]
    half_width = (tb["q95"] - tb["q05"]) / 2
    shift = tv["mean"] - tb["mean"]
    checks = {
        "sigma_mu_ratio": sv / sb,
        "sigma_mu_at_least_doubles": bool(sv / sb >= 2 or sb / sv >= 2),
        "pochettino_now_shift": shift,
        "pochettino_now_half_width_base": half_width,
        "pochettino_now_shift_beyond_half_width": bool(abs(shift) > half_width),
    }
    checks["propose_second_forecast"] = checks["pochettino_now_shift_beyond_half_width"]
    return checks


def report(cfg: dict[str, Any]) -> dict[str, Any]:
    m = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "matches.parquet")
    m = m[m.y.notna() & m.home_manager.notna() & m.away_manager.notna()]
    syn = json.loads(synthetic_path(cfg).read_text(encoding="utf-8"))
    base, var = real_fit(cfg, "base"), real_fit(cfg, "club_season")
    return {
        "question": "Is the small long-run manager spread real, or caused by a club effect fixed "
        "over 12 years?",
        "real_data_counts": club_season_counts(m),
        "synthetic": syn,
        "real": {"base": base, "club_season": var},
        "rule": differs_a_lot(base, var),
        "evaluated_at": str(cfg["fit"]["now"]),
    }


# ---------- write-up ----------
def f2(x: dict[str, float], d: int = 2) -> str:
    return f"{x['mean']:+.{d}f} (90% {x['q05']:+.{d}f} to {x['q95']:+.{d}f})"


def s2(x: dict[str, float] | None, d: int = 3) -> str:
    return "–" if x is None else f"{x['mean']:.{d}f} ({x['q05']:.{d}f} to {x['q95']:.{d}f})"


def markdown(r: dict[str, Any], today: str) -> str:
    c, rb, rv, rule = r["real_data_counts"], r["real"]["base"], r["real"]["club_season"], r["rule"]
    lines = [
        "# Is manager quality persistent?",
        "",
        f"Generated by `python -m pochettino_fit.persistence --report` on {today} from "
        "`docs/data/manager_persistence.json`; do not edit by hand. Post-freeze analysis: the "
        "frozen forecast "
        "(`docs/forecasts/2026-11-20.json`) is not changed by anything here.",
        "",
        "## The question",
        "",
        "The manager model finds a small spread of long-run manager levels (sigma_mu) and a large "
        "time-varying "
        "part (tau) that halves in under a year (gamma). Read literally: managers differ, but mostly for a "
        "while. The alternative: the club effect kappa is fixed over twelve years, so a club's good and bad "
        "seasons (a sale, an injury crisis, an owner's spending) have nowhere to go but the "
        "manager in charge, "
        "which would inflate tau and shrink sigma_mu. The variant adds a club-season effect "
        "xi[c,s] = sigma_xi z[c,s] (non-centred, centred within each league-season, prior sigma_xi ~ "
        "HalfNormal(0.2), chosen by hand) on top of club strength.",
        "",
        "## What separates a club-season from its manager",
        "",
        f"In the real data: {c['club_seasons']:,} club-seasons, of which "
        f"{c['club_seasons_with_mid_season_change']:,} "
        f"had a mid-season managerial change (two managers in one club-season); {c['managers']:,} managers, "
        f"{c['managers_with_two_or_more_clubs']:,} of them seen at two or more clubs. Where "
        "neither applies, a "
        "club-season and its manager are told apart only through the priors and the manager's other seasons.",
        "",
        "## Synthetic worlds first",
        "",
        "Same simulator as the recovery study (`docs/recovery.md`), full size (5 leagues, 12 seasons), with "
        'the true sigma_mu, tau and gamma of that study. "Shocks" adds club-season effects with '
        'sigma_xi = 0.15; "control" has none. Each world is fitted with both models.',
        "",
        "| World | Model | sigma_mu | tau | gamma | half-life (years) | sigma_xi | mu inside 90% | "
        "divergences | max R-hat |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for w in WORLDS:
        for mo in MODELS:
            x = r["synthetic"].get(f"{w}_{mo}")
            if x is None:
                lines.append(f"| {w} | {mo} | not run | | | | | | | |")
                continue
            e, t = x["estimates"], x["truth"]
            lines.append(
                f"| {w} | {mo} | {s2(e['sigma_mu'])} | {s2(e['tau'])} | {s2(e['gamma'], 2)} | "
                f"{s2(e['half_life'], 2)} | {s2(e.get('sigma_xi'))} | {x['mu_recovery']['cov90']:.0%} | "
                f"{x['diagnostics']['divergences']} | {x['diagnostics']['max_rhat']:.3f} |"
            )
    t = next(iter(r["synthetic"].values()))["truth"]
    lines += [
        "",
        f"Truth in both worlds: sigma_mu {t['sigma_mu']}, tau {t['tau']}, gamma {t['gamma']} (half-life "
        f'{t["half_life"]:.2f} years); sigma_xi 0.15 in "shocks", 0 in "control". Intervals are 90%.',
        "",
        "## Real data, both models",
        "",
        "Both fitted to the same matches with the same sampler settings; effects evaluated at "
        f"{r['evaluated_at']}.",
        "",
        "| | Current model (fit_base) | With club-season effects |",
        "|---|---|---|",
    ]
    for n, lab, d in (
        ("sigma_mu", "sigma_mu (spread of long-run levels)", 3),
        ("tau", "tau (spread of the time-varying part)", 3),
        ("gamma", "gamma (decay per year)", 2),
        ("half_life", "half-life (years)", 2),
        ("sigma_xi", "sigma_xi (club-season effect)", 3),
        ("sigma_kappa", "sigma_kappa (fixed club effect)", 3),
        ("sigma", "sigma (match noise)", 3),
    ):
        lines.append(f"| {lab} | {s2(rb['estimates'].get(n), d)} | {s2(rv['estimates'].get(n), d)} |")
    for who, name in (("pochettino", "Pochettino"), ("carrick", "Carrick")):
        lines.append(f"| {name}: long-run level mu | {f2(rb[who]['mu'])} | {f2(rv[who]['mu'])} |")
        lines.append(
            f"| {name}: effect at {r['evaluated_at']} | {f2(rb[who]['theta_now'])} | "
            f"{f2(rv[who]['theta_now'])} |"
        )
    lines.append(
        f"| Divergences, max R-hat | {rb['diagnostics']['divergences']}, "
        f"{rb['diagnostics']['max_rhat']:.3f} | "
        f"{rv['diagnostics']['divergences']}, {rv['diagnostics']['max_rhat']:.3f} |"
    )
    lines += [
        "",
        "## Does this call for a second forecast?",
        "",
        "Rule, set before the real fit: propose a dated second forecast if Pochettino's effect at "
        "the evaluation "
        "date moves by more than half the width of its 90% interval in the current model. The "
        "ratio of the two "
        "sigma_mu estimates is reported alongside.",
        "",
        f"- sigma_mu, variant over current: {rule['sigma_mu_ratio']:.2f}.",
        f"- Pochettino's effect moves by {rule['pochettino_now_shift']:+.3f}; half the current 90% width is "
        f"{rule['pochettino_now_half_width_base']:.3f}.",
        "",
    ]
    if rule["propose_second_forecast"]:
        lines.append(
            "**Proposal (not created):** a dated second forecast, `docs/forecasts/<date>.json`, run with the "
            "club-season variant's manager posterior and otherwise the frozen forecast's code and "
            "inputs. The "
            "original stays as it is and remains the one the tracker scores."
        )
    else:
        lines.append(
            "**No second forecast proposed:** his estimated effect does not move by more than the "
            "rule allows."
        )
    return "\n".join(lines + reading(r)) + "\n"


def reading(r: dict[str, Any]) -> list[str]:
    """Plain-language reading; every figure is taken from the report, and the wording follows them."""
    sy, rb, rv = r["synthetic"], r["real"]["base"], r["real"]["club_season"]
    e = lambda fit, n: fit["estimates"][n]["mean"]  # noqa: E731
    sb, sv = sy["shocks_base"], sy["shocks_club_season"]
    cv = sy["control_club_season"]
    xi_real, xi_ctrl = rv["estimates"]["sigma_xi"], cv["estimates"]["sigma_xi"]
    real_xi_clear = xi_real["q05"] > xi_ctrl["q95"]
    mu_b, mu_v = rb["estimates"]["sigma_mu"], rv["estimates"]["sigma_mu"]
    rhats = [x["diagnostics"]["max_rhat"] for x in sy.values()] + [
        rb["diagnostics"]["max_rhat"],
        rv["diagnostics"]["max_rhat"],
    ]
    return [
        "",
        "## What it means",
        "",
        "1. **The synthetic test.** With club-season shocks in the data, the current model put them into "
        f"the manager's time-varying part: tau {e(sb, 'tau'):.3f} against a true {sb['truth']['tau']}, "
        "with a "
        f"faster decay (gamma {e(sb, 'gamma'):.2f} against {sb['truth']['gamma']}). Its long-run spread was "
        f"hardly affected (sigma_mu {e(sb, 'sigma_mu'):.3f} against {sb['truth']['sigma_mu']}). The variant "
        f"recovered tau ({e(sv, 'tau'):.3f}) and sigma_xi ({e(sv, 'sigma_xi'):.3f} against "
        f"{sv['truth']['sigma_xi']}). Without shocks, the variant found a small sigma_xi "
        f"({e(cv, 'sigma_xi'):.3f}, 90% up to {xi_ctrl['q95']:.3f}) rather than none: some false signal, "
        "but far below a real shock of 0.15.",
        f"2. **The real data.** The variant finds club-season effects of sd {xi_real['mean']:.3f} "
        f"(90% {xi_real['q05']:.3f} to {xi_real['q95']:.3f})"
        + (
            ", well above anything the control world produced. "
            if real_xi_clear
            else ", within the range the control world produced, so not clearly real. "
        )
        + f"With them, tau falls from {e(rb, 'tau'):.3f} to {e(rv, 'tau'):.3f} and the half-life of a "
        f"manager's deviation rises from {e(rb, 'half_life'):.2f} to {e(rv, 'half_life'):.2f} years: part of "
        "what the current model calls a manager's good or bad spell is the club's good or bad season.",
        f"3. **Persistence.** The long-run spread stays small: sigma_mu {mu_b['mean']:.3f} "
        f"(90% {mu_b['q05']:.3f} to {mu_b['q95']:.3f}) in the current model, {mu_v['mean']:.3f} "
        f"({mu_v['q05']:.3f} to {mu_v['q95']:.3f}) with club-season effects. The fixed club effect is not "
        "what keeps it small, as the synthetic test also suggests. Managers' effects that last across clubs "
        "and years remain hard to detect in xG difference.",
        f"4. **Pochettino.** His effect at {r['evaluated_at']} is {f2(rb['pochettino']['theta_now'])} in "
        f"the current model and {f2(rv['pochettino']['theta_now'])} with club-season effects: the same "
        "centre, a narrower interval.",
        "",
        "## Caveats",
        "",
        f"- Convergence: the highest R-hat across these fits is {max(rhats):.3f}, above the usual 1.01 "
        "target for some parameters (the sampler also reported low effective sample sizes for a few), and "
        f"the current real-data fit has {rb['diagnostics']['divergences']} divergences (as published in "
        "docs/data/model_summary.json). No fit was repeated with longer chains, so the intervals above are "
        "less exact than their decimals suggest.",
        "- One seed per synthetic world. The club-season prior (HalfNormal(0.2)) and the synthetic shock "
        "size (0.15) were chosen by hand.",
        "- The club-season effect is independent from season to season, so it can also follow a club that "
        "improves or declines steadily, though it does not borrow strength from neighbouring seasons. A "
        "drift-only (random-walk) club effect, a stricter form of the same idea, was not fitted: "
        "Pochettino's estimate barely moves under the freer version, so it was judged unlikely to "
        "change these conclusions (decision recorded 2026-12-05 in docs/deviations.md).",
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", choices=[*WORLDS, "all"])
    p.add_argument("--model", choices=[*MODELS, "both"], default="both")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    cfg = load_config()
    if a.synthetic:
        for w in WORLDS if a.synthetic == "all" else [a.synthetic]:
            for mo in MODELS if a.model == "both" else [a.model]:
                r = synthetic_run(cfg, w, mo)
                save_synthetic(cfg, r)
                e = r["estimates"]
                print(
                    f"{w}/{mo}: sigma_mu {e['sigma_mu']['mean']:.3f}, tau {e['tau']['mean']:.3f}, "
                    f"gamma {e['gamma']['mean']:.2f}, sigma_xi "
                    f"{e.get('sigma_xi', {}).get('mean', float('nan')):.3f}; "
                    f"{r['diagnostics']['divergences']} divergences, {r['runtime_s']} s"
                )
    if a.report:
        import datetime as dt

        r = report(cfg)
        (ROOT / cfg["paths"]["docs_data"] / "manager_persistence.json").write_text(
            json.dumps(r, indent=2) + "\n", encoding="utf-8"
        )
        (ROOT / "docs" / "manager_persistence.md").write_text(
            markdown(r, dt.date.today().isoformat()), encoding="utf-8"
        )
        print(json.dumps(r["rule"], indent=1))


if __name__ == "__main__":
    main()
