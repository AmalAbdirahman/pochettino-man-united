"""Dixon-Coles low-score correction: does it improve the back-test? (post-freeze, FIX_PROMPT session 4)

python -m pochettino_fit.dixon_coles   # -> docs/data/dixon_coles.json

Independent Poisson goals understate 0-0 and 1-1 and overstate 1-0 and 0-1 in many leagues. Dixon and Coles
(1997) multiply those four cells by tau(x, y) = 1 - l*m*rho, 1 + l*rho, 1 + m*rho, 1 - rho, so a negative
rho adds 0-0 and 1-1 draws and takes from 1-0 and 0-1. Here rho is
estimated at every past appointment by weighted maximum likelihood on the league's matches before the cut
(same window and recency weights as the strength fit, goal rates = fitted npxG + the penalty rate). Each
remaining match's win/draw/loss chances are then computed exactly (no simulation), averaged over the same
parameter draws, with and without the correction, and scored by log score and Brier. The rule (methods 8.3):
keep the correction only if the back-test log score improves. The frozen forecast is not touched either way.
"""

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson

from pochettino_fit import backtest as B
from pochettino_fit import market as M
from pochettino_fit.config import ROOT, load_config
from pochettino_fit.strength_model import fit_strength, recency


def tau(x: np.ndarray, y: np.ndarray, lh: np.ndarray, la: np.ndarray, rho: float) -> np.ndarray:
    """Dixon-Coles factor for observed scores (1 outside the four low-score cells)."""
    out = np.ones(np.broadcast(x, lh).shape)
    out = np.where((x == 0) & (y == 0), 1 - lh * la * rho, out)
    out = np.where((x == 0) & (y == 1), 1 + lh * rho, out)
    out = np.where((x == 1) & (y == 0), 1 + la * rho, out)
    return np.where((x == 1) & (y == 1), 1 - rho, out)


def estimate_rho(
    x: np.ndarray, y: np.ndarray, lh: np.ndarray, la: np.ndarray, w: np.ndarray, bounds: list[float]
) -> float:
    """Weighted ML for rho with the rates held fixed (the Poisson terms do not depend on rho)."""

    def nll(r: float) -> float:
        return -float(np.sum(w * np.log(np.clip(tau(x, y, lh, la, r), 1e-9, None))))

    return float(minimize_scalar(nll, bounds=tuple(bounds), method="bounded").x)


def wdl(lh: np.ndarray, la: np.ndarray, rho: float, max_goals: int) -> np.ndarray:
    """Exact home win / draw / away win for rate arrays of shape (draws, matches), averaged over draws."""
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g, lh[..., None])
    pa = poisson.pmf(g, la[..., None])
    joint = ph[..., :, None] * pa[..., None, :]
    if rho != 0.0:
        joint[..., 0, 0] *= 1 - lh * la * rho
        joint[..., 0, 1] *= 1 + lh * rho
        joint[..., 1, 0] *= 1 + la * rho
        joint[..., 1, 1] *= 1 - rho
        joint = np.clip(joint, 0, None)
    joint /= joint.sum((-2, -1), keepdims=True)
    lower = np.tril(np.ones((g.size, g.size)), -1)
    home = (joint * lower).sum((-2, -1))
    draw = np.trace(joint, axis1=-2, axis2=-1)
    away = (joint * lower.T).sum((-2, -1))
    return np.stack([home, draw, away], -1).mean(0)


def case_rows(
    lg: pd.DataFrame, case: Any, cfg: dict[str, Any], rng: np.random.Generator
) -> pd.DataFrame | None:
    bc, dc = cfg["backtest"], cfg["dixon_coles"]
    cut = pd.Timestamp(case.cutoff)
    win = lg[(lg.date < cut) & (lg.date >= cut - pd.Timedelta(days=bc["window_days"]))]
    season = lg[lg.season == case.season]
    rest = season[(season.date >= cut) & ((season.home_team == case.team) | (season.away_team == case.team))]
    st = fit_strength(win, cut, bc["half_life_days"])
    if not set(rest.home_team) | set(rest.away_team) <= set(st.teams):
        return None
    pen = float(pd.concat([win.home_pen_goals, win.away_pen_goals]).mean())
    # rho from the window, rates at the point estimate
    ok = win.home_team.isin(st.teams) & win.away_team.isin(st.teams)
    w_ = win[ok]
    k = len(st.teams) - 1
    a = np.concatenate([[0.0], st.coef[2 : 2 + k]])
    d = np.concatenate([[0.0], st.coef[2 + k :]])
    hi = np.array([st.index(t) for t in w_.home_team])
    ai = np.array([st.index(t) for t in w_.away_team])
    lh0 = np.exp(st.coef[0] + st.coef[1] + a[hi] - d[ai]) + pen
    la0 = np.exp(st.coef[0] + a[ai] - d[hi]) + pen
    rho = estimate_rho(
        w_.home_goals.to_numpy(),
        w_.away_goals.to_numpy(),
        lh0,
        la0,
        recency(w_.date, cut, bc["half_life_days"]),
        dc["rho_bounds"],
    )
    # remaining matches: exact chances over parameter draws
    par = st.draws(dc["draws"], rng)
    rh = np.array([st.index(t) for t in rest.home_team])
    ra = np.array([st.index(t) for t in rest.away_team])
    lh = np.exp(par["c"][:, None] + par["h"][:, None] + par["a"][:, rh] - par["d"][:, ra]) + pen
    la = np.exp(par["c"][:, None] + par["a"][:, ra] - par["d"][:, rh]) + pen
    p0, p1 = wdl(lh, la, 0.0, dc["max_goals"]), wdl(lh, la, rho, dc["max_goals"])
    y = M.outcome(rest.home_goals.to_numpy(), rest.away_goals.to_numpy())
    return pd.DataFrame(
        {
            "rho": rho,
            "poisson_log": M.log_loss(p0, y),
            "dc_log": M.log_loss(p1, y),
            "poisson_brier": M.brier(p0, y),
            "dc_brier": M.brier(p1, y),
            "draw_rate": (y == 1).astype(float),
            "poisson_draw": p0[:, 1],
            "dc_draw": p1[:, 1],
        }
    )


def run(cfg: dict[str, Any]) -> dict[str, Any]:
    from pochettino_fit.odds_backtest import boot_diff

    bc, dc = cfg["backtest"], cfg["dixon_coles"]
    m = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "matches.parquet")
    m = m[m.home_npxg.notna() & m.away_npxg.notna() & m.home_manager.notna() & m.away_manager.notna()]
    cases = B.appointments(m[m.season.isin(bc["seasons"])], bc["min_before"], bc["min_after"])
    rng = np.random.default_rng(dc["seed"])
    parts = []
    for ci, case in enumerate(cases.itertuples()):
        r = case_rows(m[m.league == case.league], case, cfg, rng)
        if r is not None:
            parts.append(r.assign(case=ci))
    t = pd.concat(parts, ignore_index=True)
    t["d_log"], t["d_brier"] = t.dc_log - t.poisson_log, t.dc_brier - t.poisson_brier
    rho = t.groupby("case").rho.first()
    lv = cfg["xg_calibration"]["level"]
    improves = bool(t.d_log.mean() < 0)
    return {
        "what": "Exact per-match win/draw/loss chances at past appointments, independent Poisson against "
        "the Dixon-Coles correction with rho estimated at each appointment. Differences are "
        "Dixon-Coles minus Poisson: negative means the correction helped.",
        "cases": int(t.case.nunique()),
        "matches": len(t),
        "rho_mean": float(rho.mean()),
        "rho_quantiles_10_50_90": [float(q) for q in rho.quantile([0.1, 0.5, 0.9])],
        "rho_at_bound_share": float(
            np.mean(np.isclose(rho, dc["rho_bounds"][0]) | np.isclose(rho, dc["rho_bounds"][1]))
        ),
        "poisson_log_score": float(t.poisson_log.mean()),
        "dixon_coles_log_score": float(t.dc_log.mean()),
        "log_score_difference": float(t.d_log.mean()),
        "log_score_difference_interval": boot_diff(t, "d_log", bc["draws"], dc["seed"], lv),
        "poisson_brier": float(t.poisson_brier.mean()),
        "dixon_coles_brier": float(t.dc_brier.mean()),
        "brier_difference": float(t.d_brier.mean()),
        "brier_difference_interval": boot_diff(t, "d_brier", bc["draws"], dc["seed"], lv),
        "observed_draw_rate": float(t.draw_rate.mean()),
        "poisson_mean_draw_chance": float(t.poisson_draw.mean()),
        "dixon_coles_mean_draw_chance": float(t.dc_draw.mean()),
        "interval_level": lv,
        "rule": "keep only if the back-test log score improves (methods 8.3)",
        "improves": improves,
        "decision": "kept for future forecasts (off in the frozen one)" if improves else "not kept",
    }


def main() -> None:
    cfg = load_config()
    out = run(cfg)
    path = ROOT / cfg["paths"]["docs_data"] / "dixon_coles.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "what"}, indent=1))


if __name__ == "__main__":
    main()
