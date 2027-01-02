"""Team ratings from past closing odds, for the live season simulation (v2, 2027-01-02).

Each past match's closing odds (win/draw/loss, and over/under 2.5 goals where priced) are turned into the two
goal rates that reproduce them under Poisson goals with one pooled Dixon-Coles correction rho. Then

    log rate = c + home + attack(team) - defence(opponent) + squad value and promoted-team terms

is fitted by recency-weighted least squares with a ridge penalty on attack and defence, so a team with few
matches is pulled towards what its squad value and promotion suggest. Everything is vectorised: one fit takes
well under a millisecond. Settings come from walkforward.py (seasons before 2026-27 only).

New code: the frozen forecast does not use this module.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln

MAX_GOALS = 15
_G = np.arange(MAX_GOALS + 1)
_LG = gammaln(_G + 1)
COVARIATES = 4  # attacker's value, attacker promoted, defender's value, defender promoted

ODDS_1X2 = (("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA"))  # first set priced wins, per match
ODDS_OU = (
    ("PC>2.5", "PC<2.5"),
    ("AvgC>2.5", "AvgC<2.5"),
    ("BbAv>2.5", "BbAv<2.5"),  # before 2019-20: collected before the close
    ("Avg>2.5", "Avg<2.5"),
)


# ---------- chances ----------
def _pmf(rate: np.ndarray) -> np.ndarray:
    return np.exp(_G * np.log(rate)[..., None] - rate[..., None] - _LG)


def chances(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> np.ndarray:
    """Home win, draw, away win and over-2.5-goals chances, shape (..., 4).

    Dixon-Coles moves exp(-lh - la) * lh * la * |rho| out of each of 1-0 and 0-1 and into 0-0 and 1-1; the
    chance of more than two goals does not change."""
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    ph, pa = _pmf(lh), _pmf(la)
    home = (ph[..., 1:] * np.cumsum(pa, -1)[..., :-1]).sum(-1)
    away = (pa[..., 1:] * np.cumsum(ph, -1)[..., :-1]).sum(-1)
    draw = (ph * pa).sum(-1)
    t = home + draw + away
    move = np.exp(-lh - la) * lh * la * rho
    tot = lh + la
    over = 1 - np.exp(-tot) * (1 + tot + tot**2 / 2)
    return np.stack([home / t + move, draw / t - 2 * move, away / t + move, over], -1)


def sample_goals(
    lh: np.ndarray, la: np.ndarray, rho: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Scores with exactly the Dixon-Coles chances for rho <= 0: independent Poisson goals, then 0-1 becomes
    0-0 with chance lh|rho| and 1-0 becomes 1-1 with chance la|rho| (each side's mean is unchanged)."""
    if rho > 0:
        raise ValueError("sampling is written for rho <= 0 (more low-scoring draws)")
    gh, ga = rng.poisson(lh), rng.poisson(la)
    if rho < 0:
        u = rng.random(gh.shape)
        a = (gh == 0) & (ga == 1) & (u < -rho * lh)
        b = (gh == 1) & (ga == 0) & (u < -rho * la)
        ga = ga - a + b
    return gh, ga


# ---------- odds ----------
def shin(odds: np.ndarray) -> np.ndarray:
    """market.shin for many rows at once (bisection on the insider share)."""
    q = 1.0 / np.asarray(odds, float)
    s = q.sum(1, keepdims=True)

    def p(z: np.ndarray) -> np.ndarray:
        return (np.sqrt(z**2 + 4 * (1 - z) * q**2 / s) - z) / (2 * (1 - z))

    lo, hi = np.zeros_like(s), np.full_like(s, 0.99)
    for _ in range(60):
        mid = (lo + hi) / 2
        up = p(mid).sum(1, keepdims=True) > 1
        lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
    out = np.where(s <= 1 + 1e-12, q / s, p((lo + hi) / 2))
    return out / out.sum(1, keepdims=True)


def goal_rates(p: np.ndarray, over: np.ndarray, rho: float, steps: int = 60) -> np.ndarray:
    """Per match, the two goal rates that best match the home, away and over-2.5 chances (least squares; a
    match with no over/under price uses the first two only). Gauss-Newton on log rates."""
    x = np.tile(np.log([1.45, 1.15]), (len(p), 1))
    has = np.isfinite(over)
    target = np.stack([p[:, 0], p[:, 2], np.where(has, over, 0.0)], 1)
    use = np.stack([np.ones(len(p)), np.ones(len(p)), has.astype(float)], 1)
    h = 1e-5

    def f(v: np.ndarray) -> np.ndarray:
        return chances(np.exp(v[:, 0]), np.exp(v[:, 1]), rho)[:, [0, 2, 3]] * use

    for _ in range(steps):
        r = f(x) - target
        jac = np.stack(
            [(f(x + [h, 0]) - f(x - [h, 0])) / (2 * h), (f(x + [0, h]) - f(x - [0, h])) / (2 * h)], 2
        )
        a = np.einsum("nij,nik->njk", jac, jac) + 1e-10 * np.eye(2)
        step = np.linalg.solve(a, np.einsum("nij,ni->nj", jac, r)[..., None])[..., 0]
        x = np.clip(x - np.clip(step, -0.5, 0.5), np.log(0.05), np.log(8.0))
        if np.abs(step).max() < 1e-9:
            break
    return np.exp(x)


def _first_priced(d: pd.DataFrame, sets: tuple[tuple[str, ...], ...]) -> np.ndarray:
    out = np.full((len(d), len(sets[0])), np.nan)
    for cols in sets:
        if set(cols) <= set(d.columns):
            v = d[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
            fill = np.isnan(out).any(1) & ~np.isnan(v).any(1) & (np.nan_to_num(v) > 1).all(1)
            out[fill] = v[fill]
    return out


def load_season(path: Path) -> pd.DataFrame:
    """Results and margin-free closing chances from one football-data season file (chances stay in memory)."""
    d = pd.read_csv(path, encoding="latin-1", on_bad_lines="skip")
    d.columns = [c.lstrip("\ufeff").lstrip("ï»¿") for c in d.columns]
    d = d.dropna(subset=["HomeTeam", "FTHG", "FTAG"]).reset_index(drop=True)
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(d.Date, dayfirst=True, format="mixed"),
            "home": d.HomeTeam.str.strip(),
            "away": d.AwayTeam.str.strip(),
            "hg": d.FTHG.astype(int),
            "ag": d.FTAG.astype(int),
        }
    )
    o, ou = _first_priced(d, ODDS_1X2), _first_priced(d, ODDS_OU)
    ok = ~np.isnan(o).any(1)
    p = np.full(o.shape, np.nan)
    if ok.any():
        p[ok] = shin(o[ok])
    q = 1 / ou
    return out.assign(p0=p[:, 0], p1=p[:, 1], p2=p[:, 2], over=q[:, 0] / q.sum(1))


# ---------- the fit ----------
def _rows(hi: np.ndarray, ai: np.ndarray, z: np.ndarray, n_teams: int) -> np.ndarray:
    """Design for home then away rows. z columns: home value, away value, home promoted, away promoted."""
    n, r = len(hi), np.arange(len(hi))
    x = np.zeros((2 * n, 2 + 2 * n_teams + COVARIATES))
    x[:, 0], x[:n, 1] = 1.0, 1.0
    x[r, 2 + hi], x[r, 2 + n_teams + ai] = 1.0, -1.0
    x[n + r, 2 + ai], x[n + r, 2 + n_teams + hi] = 1.0, -1.0
    x[:n, -COVARIATES:], x[n:, -COVARIATES:] = z[:, [0, 2, 1, 3]], z[:, [1, 3, 0, 2]]
    return x


def fit(
    hi: np.ndarray, ai: np.ndarray, y: np.ndarray, w: np.ndarray, z: np.ndarray, n_teams: int, ridge: float
) -> dict[str, Any]:
    """Weighted ridge least squares of log rates y (n, 2). The ridge is in matches' worth of weight."""
    x = _rows(hi, ai, z, n_teams)
    ww, yy = np.tile(w, 2), np.concatenate([y[:, 0], y[:, 1]])
    pen = np.full(x.shape[1], ridge)
    pen[:2], pen[-COVARIATES:] = 1e-8, 0.05  # covariate terms: barely shrunk, enough to be identified
    a = (x * ww[:, None]).T @ x + np.diag(pen)
    return {"beta": np.linalg.solve(a, x.T @ (ww * yy)), "n_teams": n_teams}


def log_rates(f: dict[str, Any], hi: np.ndarray, ai: np.ndarray, z: np.ndarray) -> np.ndarray:
    v = _rows(hi, ai, z, f["n_teams"]) @ f["beta"]
    return np.stack([v[: len(hi)], v[len(hi) :]], 1)


def recency(age_days: np.ndarray, half_life: float) -> np.ndarray:
    return 0.5 ** (np.asarray(age_days, float) / half_life)


# ---------- seasons from uncertain strengths ----------
def simulate(
    eta: np.ndarray,
    hi: np.ndarray,
    ai: np.ndarray,
    n_teams: int,
    sd: float,
    rho: float,
    n: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Goals (n sims, fixtures) for log rates eta (fixtures, 2). In every simulation each team's attack and
    defence move by their own normal error of size sd, kept for the whole season; expected goals are kept."""
    a, d = rng.normal(0, sd, (n, n_teams)), rng.normal(0, sd, (n, n_teams))
    lh = np.exp(np.minimum(eta[:, 0] + a[:, hi] - d[:, ai] - sd**2, 2.0))
    la = np.exp(np.minimum(eta[:, 1] + a[:, ai] - d[:, hi] - sd**2, 2.0))
    return sample_goals(lh, la, rho, rng)
