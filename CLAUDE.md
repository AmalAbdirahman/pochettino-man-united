# CLAUDE.md: Pochettino at United (fit, frozen forecast, tracker)

## What this is
A statistical model of Manchester United's underlying performance under Mauricio Pochettino (appointed 13 November 2026, first league match 22 November 2026). Three parts:
1. **Fit:** the predicted change in United's style (his estimated effect minus Carrick's) and a weakness check.
2. **Frozen forecast:** `docs/forecasts/2026-11-20.json`, committed before his first league match. It is the project's proof of honesty.
3. **Tracker:** after every league match, reality against the frozen forecast and against the betting market, whatever it shows.

The project is in its **maintenance phase**: the model is built; the work now is keeping the tracker current, fixing documented weaknesses, and recording every change honestly.

## The two rules that override everything
1. **Never modify `docs/forecasts/2026-11-20.json`** or anything needed to reproduce it. `tests/test_frozen_forecast.py` checks its SHA-256. A new forecast gets a new dated file; the original stays.
2. **Never publish FotMob values.** FotMob data (United 2026-27 xG, shots, chance quality) stays in `data/raw/` (git-ignored). Only our own model outputs derived from it may be published, with attribution. The same rule applies to raw odds, raw FPL files and any other third-party raw data.

## Honesty rules
1. Every number on the page and in the README comes from a real run and a JSON file. No hand-typed figures; static README copies must name the file and date they were copied from.
2. Intervals on every estimate.
3. Misses are reported as prominently as hits.
4. Every change after the freeze gets a dated entry in `docs/deviations.md`, saying what changed, why, and whether it affects the frozen numbers.
5. Call it a statistical model, not AI. The code was written with an AI coding assistant; say so in the README.
6. Label every period honestly: never call 2025-26 data "now".
7. No crests, logos, photos or broadcaster branding.

## What the code actually does (keep this section true)
- **Data:** league matches from Transfermarkt datasets (to 2025-26) and football-data.co.uk (2026-27); npxG from the Understat archive (to 18 April 2026); United 2026-27 npxG from local FotMob notes; other teams' 2026-27 xG from football-data minus a flat penalty rate. ClubElo is **not used**.
- **Manager model:** one row per match (home view), npxG difference per 90 at 11 v 11 (cut at the first red card); club effect, lagged log squad value, manager effect = long-run level + Ornstein-Uhlenbeck deviation per half-season block, tenure-year effect, recent-luck term; international spells as a noisier observation. Non-centred PyMC. The league offset cancels within leagues and is **not estimated**; cross-league comparison rests on managers who moved leagues.
- **Forecast:** recency-weighted log-link attack/defence GLM on npxG (window from 2025-07-01, half-life 180 days); United's outgoing manager and tenure effects stripped, then an average new coach (baseline) or Pochettino added; Poisson goals. Deviations from the plan are listed inside the frozen file.
- **Known weaknesses (documented, being fixed):** three xG sources with no calibration; missing xG for late 2025-26; flat penalty xG for other teams in 2026-27; club effect constant over time; long-run manager effects slightly overconfident in the recovery test; "no detectable effect" partly reflects the model forgetting old spells.

## Stack
- Python 3.12; pandas, numpy, scipy, statsmodels, PyMC, arviz, matplotlib. `pyproject.toml` with pinned versions (lock file), `ruff` (check and format), `pytest`.
- Front end: static `docs/index.html`, inline CSS and JS, reading `docs/data/*.json`. No CDN. Served by GitHub Pages from `docs/`.
- GitHub Actions: CI (ruff, pytest) and a scheduled tracker update that never touches FotMob data or the frozen forecast.

## Layout
```
data/raw/            third-party raw data (git-ignored, never published)
data/                hand files with a source per row, INPUTS.json (input fingerprints), processed/
src/pochettino_fit/  pipeline modules
docs/                index.html, methods.md, deviations.md, data_sources.md, tracker_plan.md, data/*.json, forecasts/
tests/
config.yaml
```

## Commands
```
pip install -e ".[dev]"
python -m pochettino_fit.tracker        # after each new match
python -m pochettino_fit.export         # rebuild page data and manifest
pytest -q                               # fast tests (includes the frozen-forecast SHA test)
pytest -q -m slow                       # recovery tests
ruff check . && ruff format --check .
python -m http.server 8000 --directory docs
```

## Working rules
1. One task per session. Plan first, wait for "go".
2. Tests first for any behaviour change; pytest must pass with no network.
3. Thresholds and constants live in `config.yaml` with a comment saying where the value came from (fitted, literature, or chosen by hand). No hand-set constant may be described as "calibrated".
4. Check a data source's terms before downloading it, and tell me.
5. Small commits with clear messages. Never rewrite published history (the frozen forecast names a commit).

## Definition of done (every task)
Tests and ruff pass; you gave me the command to see the change; README, page and methods.md match what runs; deviations.md updated if needed; anything skipped is listed; work committed.
