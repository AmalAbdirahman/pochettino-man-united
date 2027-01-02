"""Walk-forward test for the live simulation's ratings (v2 sessions 3 and 4, 2027-01-02).

python -m pochettino_fit.walkforward   -> docs/data/live_backtest.json   (local: needs season files)

Replays the big five leagues block by block (Friday to Monday, Tuesday to Thursday). Every match is forecast
from odds and results dated before its block. All settings are chosen on the tuning seasons by rules written
down in config.yaml (live.walkforward); the test seasons are only scored, with the chosen settings.
No match from 2026-27 is used.

Compared on the same matches: closing odds (the benchmark, which knows the line-ups), ratings from past odds
with the chosen settings, the same with the old 180-day half-life, and the frozen forecast's own method (npxG,
180 days) refitted before every block.

Only average scores are written, never odds or per-match chances.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one thread per worker process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pochettino_fit import ratings as R  # noqa: E402
from pochettino_fit import scoring as SC  # noqa: E402
from pochettino_fit.backtest import crps, fair_cover  # noqa: E402
from pochettino_fit.config import ROOT, load_config  # noqa: E402

LEAGUES = ("ENG", "ESP", "GER", "ITA", "FRA")
Z = ["zh", "za", "ph", "pa"]
MIN_MATCHES = 6  # "established": both teams have this many matches in the window (the npxG fit needs data)


def block_start(d: pd.Series) -> pd.Series:
    """First day of the match's block: Friday for Friday to Monday, Tuesday for Tuesday to Thursday."""
    off = d.dt.weekday.map({4: 0, 5: 1, 6: 2, 0: 3, 1: 0, 2: 1, 3: 2})
    return d - pd.to_timedelta(off, unit="D")


def relative_values(v: pd.Series) -> pd.Series:
    """Log squad value minus the league average; a team with no valuation gets the league's lowest."""
    return v.fillna(v.min()) - v.mean()


def load_league(lg: str, cfg: dict[str, Any]) -> pd.DataFrame:
    """One league, 2014-15 to 2025-26: results, margin-free chances, squad value and promotion, npxG."""
    wf = cfg["live"]["walkforward"]
    ids = pd.read_csv(ROOT / cfg["market"]["ids_file"])
    ids = dict(zip(ids.alias, ids.tm_id, strict=True))
    raw = ROOT / cfg["paths"]["raw"] / "football_data"
    parts = [
        R.load_season(raw / f"{lg}_{y % 100:02d}{(y + 1) % 100:02d}.csv").assign(league=lg, sy=y)
        for y in range(min(wf["tuning"]) - 1, max(wf["test"]) + 1)
    ]
    m = pd.concat(parts, ignore_index=True)
    m["home"], m["away"] = m.home.map(ids), m.away.map(ids)
    if m[["home", "away"]].isna().any().any():
        raise ValueError(f"{lg}: team names without an id")
    m = m.astype({"home": int, "away": int})
    t = pd.read_parquet(ROOT / cfg["paths"]["processed"] / "matches.parquet")
    t = t[t.league == lg].assign(sy=lambda d: d.season.str[:4].astype(int))
    cols = ["home_npxg", "away_npxg", "home_pen_goals", "away_pen_goals"]
    m = m.merge(
        t[["sy", "home_team", "away_team", *cols]].rename(columns={"home_team": "home", "away_team": "away"}),
        on=["sy", "home", "away"],
        how="left",
        validate="1:1",
    )
    sv = pd.concat(
        [
            t[["sy", f"{s}_team", f"{s}_log_squad_value"]].set_axis(["sy", "team", "v"], axis=1)
            for s in ("home", "away")
        ]
    ).drop_duplicates(["sy", "team"])
    sv["z"] = sv.groupby("sy").v.transform(relative_values)
    value = {(r.sy, r.team): r.z for r in sv.itertuples()}
    teams = {y: set(g.home) for y, g in m.groupby("sy")}
    for s, side in (("h", "home"), ("a", "away")):
        m[f"z{s}"] = [value.get(k, -1.0) for k in zip(m.sy, m[side], strict=True)]
        m[f"p{s}"] = [
            float(y - 1 in teams and t not in teams[y - 1]) for y, t in zip(m.sy, m[side], strict=True)
        ]
    m["block"] = block_start(m.date)
    return m.sort_values("date", kind="stable").reset_index(drop=True)


def window(m: pd.DataFrame, sy: int, cut: pd.Timestamp) -> np.ndarray:
    """Matches from 1 July of the previous season up to the day before the cut."""
    return ((m.date >= pd.Timestamp(sy - 1, 7, 1)) & (m.date < cut)).to_numpy()


def fit_window(m: pd.DataFrame, rates: np.ndarray, use: np.ndarray, cut: pd.Timestamp, ids, s: dict) -> dict:
    w = m[use]
    z = w[Z].to_numpy(float) if s["covariates"] else np.zeros((len(w), 4))
    return R.fit(
        w.home.map(ids).to_numpy(),
        w.away.map(ids).to_numpy(),
        np.log(rates[use]),
        R.recency((cut - w.date).dt.days.to_numpy(), s["half_life_days"]),
        z,
        len(ids),
        s["ridge"],
    )


def match_rates(m: pd.DataFrame, rho: float) -> np.ndarray:
    ok = m.p0.notna().to_numpy()
    out = np.full((len(m), 2), np.nan)
    out[ok] = R.goal_rates(m.loc[ok, ["p0", "p1", "p2"]].to_numpy(float), m.over.to_numpy(float)[ok], rho)
    return out


def forecast_grid(m: pd.DataFrame, settings: list[dict[str, Any]], seasons: list[int]) -> list[pd.DataFrame]:
    """Goal rates for every match of the seasons under each setting, each block from earlier data only."""
    rates = {rho: match_rates(m, rho) for rho in {s["rho"] for s in settings}}
    priced = m.p0.notna().to_numpy()
    homes, aways = m.home.to_numpy(), m.away.to_numpy()
    zall, days = m[Z].to_numpy(float), (m.date - m.date.min()).dt.days.to_numpy()
    got = np.full((len(settings), len(m), 2), np.nan)
    seen = np.zeros(len(m))
    for (sy, cut), g in m[m.sy.isin(seasons)].groupby(["sy", "block"]):
        use, ix = window(m, sy, cut) & priced, g.index.to_numpy()
        names = np.unique(np.concatenate([homes[use], aways[use], homes[ix], aways[ix]]))
        if use.sum() < 30:
            continue
        hi, ai = np.searchsorted(names, homes[use]), np.searchsorted(names, aways[use])
        hn, an = np.searchsorted(names, homes[ix]), np.searchsorted(names, aways[ix])
        count = np.bincount(hi, minlength=len(names)) + np.bincount(ai, minlength=len(names))
        seen[ix] = np.minimum(count[hn], count[an])
        age = (cut - m.date.min()).days - days[use]
        for k, s in enumerate(settings):
            on = float(s["covariates"])
            f = R.fit(
                hi,
                ai,
                np.log(rates[s["rho"]][use]),
                R.recency(age, s["half_life_days"]),
                zall[use] * on,
                len(names),
                s["ridge"],
            )
            got[k, ix] = np.exp(R.log_rates(f, hn, an, zall[ix] * on))
    keep = m.sy.isin(seasons).to_numpy()
    base = m.loc[keep].assign(seen=seen[keep])
    return [base.assign(lh=g[keep, 0], la=g[keep, 1]) for g in got]


def forecast(m: pd.DataFrame, s: dict[str, Any], seasons: list[int]) -> pd.DataFrame:
    return forecast_grid(m, [s], seasons)[0]


def npxg_forecast(m: pd.DataFrame, seasons: list[int], half_life: float) -> pd.DataFrame:
    """The frozen forecast's method (npxG attack/defence GLM, flat penalty rate), refitted for each block."""
    from pochettino_fit.strength_model import fit_strength

    d = m.rename(columns={"home": "home_team", "away": "away_team"})
    out = []
    for (sy, cut), g in d[d.sy.isin(seasons)].groupby(["sy", "block"]):
        w = d[window(d, sy, cut) & d.home_npxg.notna().to_numpy() & d.away_npxg.notna().to_numpy()]
        if len(w) < 100:
            continue
        st = fit_strength(w, cut, half_life)
        g = g[g.home_team.isin(st.teams) & g.away_team.isin(st.teams)]
        k = len(st.teams) - 1
        a, b = np.r_[0, st.coef[2 : 2 + k]], np.r_[0, st.coef[2 + k :]]
        ix = {t: i for i, t in enumerate(st.teams)}
        hi, ai = g.home_team.map(ix).to_numpy(int), g.away_team.map(ix).to_numpy(int)
        pen = float(pd.concat([w.home_pen_goals, w.away_pen_goals]).mean())
        out.append(
            pd.DataFrame(
                {
                    "xh": np.exp(st.coef[0] + st.coef[1] + a[hi] - b[ai]) + pen,
                    "xa": np.exp(st.coef[0] + a[ai] - b[hi]) + pen,
                },
                index=g.index,
            )
        )
    return pd.concat(out)


def season_points(
    m: pd.DataFrame, s: dict[str, Any], sds: list[float], seasons: list[int], wf: dict, seed: list[int]
) -> pd.DataFrame:
    """Final points simulated from several dates in each season, for each strength sd."""
    rates, rows, n = match_rates(m, s["rho"]), [], wf["simulations"]
    priced = m.p0.notna().to_numpy()
    rng = np.random.default_rng(seed)
    for sy in seasons:
        sea = m[m.sy == sy]
        nt = sea.home.nunique()
        if len(sea) < nt * (nt - 1) - 3:
            continue  # a season cut short (France 2019-20) has no final table to score
        blocks = np.sort(sea.block.unique())
        done = np.array([2 * (sea.date < b).sum() / nt for b in blocks])
        names = np.sort(sea.home.unique())
        for c in wf["rounds"]:
            cut = pd.Timestamp(blocks[np.argmax(done >= c)])
            use = window(m, sy, cut) & priced
            ids = {t: i for i, t in enumerate(sorted(set(m[use].home) | set(m[use].away) | set(names)))}
            f = fit_window(m, rates, use, cut, ids, s)
            past, rest = sea[sea.date < cut], sea[sea.date >= cut]
            z = rest[Z].to_numpy(float) * float(s["covariates"])
            eta = R.log_rates(f, rest.home.map(ids).to_numpy(), rest.away.map(ids).to_numpy(), z)
            hi, ai = np.searchsorted(names, rest.home), np.searchsorted(names, rest.away)
            H, A = np.eye(nt)[hi], np.eye(nt)[ai]
            won = lambda a, b: np.where(a > b, 3, np.where(a == b, 1, 0))  # noqa: E731
            now = np.zeros(nt)
            np.add.at(now, np.searchsorted(names, past.home), won(past.hg, past.ag))
            np.add.at(now, np.searchsorted(names, past.away), won(past.ag, past.hg))
            final = now + won(rest.hg, rest.ag) @ H + won(rest.ag, rest.hg) @ A
            for sd in sds:
                gh, ga = R.simulate(eta, hi, ai, nt, sd, s["rho"], n, rng)
                pts = now + won(gh, ga) @ H + won(ga, gh) @ A
                for t in range(nt):
                    lo, up = np.quantile(pts[:, t], [0.1, 0.9], method="inverted_cdf")
                    rows.append(
                        {
                            "league": sea.league.iloc[0],
                            "sy": sy,
                            "round": c,
                            "sd": sd,
                            "crps": crps(pts[:, t], final[t]),
                            "fair80": fair_cover(pts[:, t], final[t], 0.8),
                            "ends80": float(lo <= final[t] <= up),
                        }
                    )
    return pd.DataFrame(rows)


# ---------- one league per process ----------
def settings_grid(g: dict[str, list]) -> list[dict[str, Any]]:
    keys = ("half_life_days", "ridge", "rho", "covariates")
    return [dict(zip(keys, v, strict=True)) for v in product(*(g[k] for k in keys))]


def scores(d: pd.DataFrame, lh: str = "lh", la: str = "la", rho: float = 0.0) -> np.ndarray:
    y = np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))
    p = R.chances(d[lh].to_numpy(float), d[la].to_numpy(float), rho)[:, :3]
    return np.stack([f(p, y) for f in SC.FUNCS.values()], 1)


def closing_scores(d: pd.DataFrame) -> np.ndarray:
    y = np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))
    p = d[["p0", "p1", "p2"]].to_numpy(float)
    return np.stack([f(p, y) for f in SC.FUNCS.values()], 1)


def tune_league(args: tuple[str, list[dict[str, Any]]]) -> np.ndarray:
    """Summed log score and matches per setting, for one league and one share of the grid."""
    lg, grid = args
    cfg = load_config()
    wf = cfg["live"]["walkforward"]
    out = forecast_grid(load_league(lg, cfg), grid, wf["tuning"])
    ok = (out[0].lh.notna() & out[0].p0.notna()).to_numpy()
    return np.array(
        [[scores(d[ok], rho=s["rho"])[:, 1].sum(), ok.sum()] for d, s in zip(out, grid, strict=True)]
    )


def season_league(args: tuple[str, dict[str, Any], list[float], str]) -> pd.DataFrame:
    lg, s, sds, part = args
    cfg = load_config()
    wf = cfg["live"]["walkforward"]
    return season_points(load_league(lg, cfg), s, sds, wf[part], wf, [wf["seed"], LEAGUES.index(lg)])


def compare_league(args: tuple[str, dict[str, Any]]) -> pd.DataFrame:
    """Per-match scores of each method on tuning and test seasons (kept in memory, never written)."""
    lg, s = args
    cfg = load_config()
    wf = cfg["live"]["walkforward"]
    m, seasons = load_league(lg, cfg), wf["tuning"] + wf["test"]
    old = s | {"half_life_days": cfg["market"]["half_life_days"]}
    a, b = forecast_grid(m, [s, old], seasons)
    d = a.assign(oh=b.lh, oa=b.la).join(npxg_forecast(m, seasons, cfg["forecast"]["half_life_days"]))
    d = d[d.p0.notna() & d.lh.notna()]
    res = d[["league", "sy", "block", "seen"]].reset_index(drop=True)
    res["both"] = (d.seen >= MIN_MATCHES).to_numpy() & d.xh.notna().to_numpy()
    x = d.assign(xh=d.xh.fillna(1.0), xa=d.xa.fillna(1.0))  # only scored where "both" holds
    parts = {
        "closing": closing_scores(d),
        "ratings": scores(d, rho=s["rho"]),
        "ratings_180": scores(d, "oh", "oa", s["rho"]),
        "npxg": scores(x, "xh", "xa"),
    }
    for k, v in parts.items():
        for j, n in enumerate(SC.FUNCS):
            res[f"{k}_{n}"] = v[:, j]
    return res


# ---------- summaries ----------
def gap(d: pd.DataFrame, who: str, wf: dict[str, Any]) -> dict[str, Any]:
    """Mean score minus closing odds, with an interval from resampling calendar blocks across leagues."""
    out: dict[str, Any] = {"matches": len(d)}
    for n in SC.FUNCS:
        x = (d[f"{who}_{n}"] - d[f"closing_{n}"]).groupby(d.block).agg(["sum", "size"]).to_numpy(float)
        idx = np.random.default_rng(wf["seed"]).integers(0, len(x), (wf["draws"], len(x)))
        boots = x[idx, 0].sum(1) / x[idx, 1].sum(1)
        q = np.quantile(boots, [(1 - wf["level"]) / 2, (1 + wf["level"]) / 2])
        out[n] = {"score": float(d[f"{who}_{n}"].mean()), "gap": x[:, 0].sum() / x[:, 1].sum(), "interval": q}
        out[n]["interval"] = q.tolist()
    return out


def summarise(d: pd.DataFrame, wf: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for part in ("tuning", "test"):
        p = d[d.sy.isin(wf[part])]
        out[part] = {}
        for scope, q in (("all_leagues", p), ("premier_league", p[p.league == "ENG"])):
            e, early = q[q.both], q[q.seen < MIN_MATCHES]
            out[part][scope] = {
                "closing_log_loss": float(e.closing_log_loss.mean()),
                "established_teams": {w: gap(e, w, wf) for w in ("npxg", "ratings_180", "ratings")},
                "every_match": {"ratings": gap(q, "ratings", wf)},
                "few_matches": {"ratings": gap(early, "ratings", wf)},
            }
    return out


def coverage(t: pd.DataFrame) -> dict[str, Any]:
    def one(x: pd.DataFrame) -> dict[str, float]:
        return {
            "team_seasons": len(x),
            "fair80": float(x.fair80.mean()),
            "counting_ends80": float(x.ends80.mean()),
            "crps": float(x.crps.mean()),
        }

    return {
        "all_leagues": one(t),
        "premier_league": one(t[t.league == "ENG"]),
        "by_matches_played": {str(c): one(x) for c, x in t.groupby("round")},
    }


def run(cfg: dict[str, Any], workers: int = 12) -> dict[str, Any]:
    wf = cfg["live"]["walkforward"]
    grid = settings_grid(wf["grid"])
    with ProcessPoolExecutor(workers) as ex:
        shares = [[s for s in grid if s["rho"] == rho] for rho in wf["grid"]["rho"]]
        jobs = [(lg, sh) for sh in shares for lg in LEAGUES]
        got = np.array(list(ex.map(tune_league, jobs))).reshape(len(shares), len(LEAGUES), -1, 2)
        tune = np.concatenate(got.sum(axis=1))
        grid = [s for sh in shares for s in sh]
        mean = tune[:, 0] / tune[:, 1]
        sds, hls = wf["grid"]["strength_sd"], wf["grid"]["half_life_days"]
        top = {
            h: min(
                (v, i) for i, (v, s) in enumerate(zip(mean, grid, strict=True)) if s["half_life_days"] == h
            )
            for h in hls
        }
        jobs = [(lg, grid[top[h][1]], sds, "tuning") for h in hls for lg in LEAGUES]
        sims = list(ex.map(season_league, jobs))
        by_hl = {h: pd.concat(sims[i * len(LEAGUES) : (i + 1) * len(LEAGUES)]) for i, h in enumerate(hls)}
        crps_by = {h: p.groupby("sd").crps.mean() for h, p in by_hl.items()}
        hl = min(hls, key=lambda h: crps_by[h].min())
        best, pts, by_sd = grid[top[hl][1]], by_hl[hl], crps_by[hl]
        sd = float(by_sd.idxmin())
        cmp_ = ex.map(compare_league, [(lg, best) for lg in LEAGUES])
        test = ex.map(season_league, [(lg, best, [sd], "test") for lg in LEAGUES])
        d, t = pd.concat(cmp_, ignore_index=True), pd.concat(test)
    by = {
        k: {
            str(v): float(min(x for x, s in zip(mean, grid, strict=True) if s[k] == v)) for v in wf["grid"][k]
        }
        for k in ("half_life_days", "ridge", "rho", "covariates")
    }
    return {
        "what": "Ratings from past closing odds, tested block by block on past seasons. Gaps are mean scores "
        "minus the closing odds' own (lower is better); positive means behind the market.",
        "rule": "tuning seasons only: for each half-life, the other settings with the lowest mean log score "
        "for the next block; then the half-life and strength sd with the lowest CRPS of final points",
        "tuning_seasons": wf["tuning"],
        "test_seasons": wf["test"],
        "chosen": best | {"strength_sd": sd},
        "tuning_log_score_best_by": by,
        "tuning_points_crps_by_half_life": {str(h): float(c.min()) for h, c in crps_by.items()},
        "tuning_points_crps_by_sd": {str(k): float(v) for k, v in by_sd.items()},
        "interval": f"{wf['level']:.0%}, resampling calendar blocks",
        "scores": summarise(d, wf),
        "final_points": {
            "note": "80% ranges simulated from 0, 6, 12, 19 and 28 matches played. 'fair80' splits whole "
            "points that sit on a range's ends; 'counting_ends80' counts them as inside.",
            "tuning": coverage(pts[pts.sd == sd]),
            "test": coverage(t),
        },
        "note": "Average scores only; no odds or per-match chances are published. Closing odds: Pinnacle "
        "where priced, else the market average (football-data.co.uk).",
    }


def main() -> None:
    from pochettino_fit.export import refresh_manifest
    from pochettino_fit.market import rounded

    cfg = load_config()
    out = rounded(run(cfg), 5)
    path = ROOT / cfg["paths"]["docs_data"] / "live_backtest.json"
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("chosen:", out["chosen"])
    for scope, v in out["scores"]["test"].items():
        for w, g in v["established_teams"].items():
            print(f"{scope:>15} {w:>12}: log gap {g['log_loss']['gap']:+.4f} {g['log_loss']['interval']}")
    print("test coverage of 80% ranges:", out["final_points"]["test"])
    refresh_manifest(cfg)


if __name__ == "__main__":
    main()
