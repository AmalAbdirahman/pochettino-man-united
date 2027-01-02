# Pochettino at United: fit, forecast, tracker

[![ci](https://github.com/AmalAbdirahman/pochettino-man-united/actions/workflows/ci.yml/badge.svg)](https://github.com/AmalAbdirahman/pochettino-man-united/actions/workflows/ci.yml)

**Live page: <https://amalabdirahman.github.io/pochettino-man-united/>**

Mauricio Pochettino became Manchester United head coach in November 2026. This project asks three questions,
in this order, using public data and a statistical model (not AI):

1. **The fit.** How well do his teams' habits match what this United squad does, and does his record address
   United's weak points (chance quality conceded, set pieces)?
2. **The forecast.** United's underlying performance and points for the rest of the 2026-27 Premier League
   season, frozen **before his first league match**. The commit timestamp is the proof.
3. **The tracker.** After every league match, reality against the frozen forecast, whatever it shows.

The page reads every number from the JSON files in `docs/`. Nothing on it is typed by hand.

**How this was built:** a statistical model (Bayesian regression and Poisson simulation), not AI. The code was
written with an AI coding assistant (Claude Code); every number comes from running that code on public data.

## In short

Static copy of the page's generated summary, copied on 2026-12-04 (style line's chance count corrected 2027-01-02) from the frozen forecast
`docs/forecasts/2026-11-20.json` (points, position, detectability; frozen 2026-11-20) and the style fit
`docs/data/fit.json` (style change; first committed 2026-11-20). The page builds these sentences from those files; if
they ever disagree, the files win. `tests/test_readme_summary.py` checks every figure here against them.

<!-- tracker-line: rewritten by python -m pochettino_fit.tracker -->
- Since the freeze: 9 points from 8 league matches, against a frozen 80% band of 7 to 17: inside the band.
  (Tracker `docs/data/tracker.json`, copied 2026-12-31, after Sunderland AFC home.)
<!-- /tracker-line -->
- Compared with an average new coach, Pochettino adds an estimated +0.6 points over the rest of the season
  (80% range −5 to +6), which cannot be told apart from zero.
- The model treats a manager it has little recent club data on as close to average, so ‘no detectable effect’
  means ‘not enough evidence’, not ‘average’.
- The frozen forecast has United finishing on 50 points (80% range 39 to 61), with a median position of 11th.
- The clearest style change the model predicts is PPDA (lower = more pressing): from 11.6 under Carrick
  (model estimate, Understat data to 13 April 2026) to 9.0 under him, the largest of 2 changes whose 80%
  interval excludes zero (about 0.5 of 12 would by chance alone). United's 2026-27 FotMob figures are withheld: they are not ours to publish.
- Telling an effect of 0.10 npxG per 90 apart from zero would take about 760 matches; the rest of this season
  is 28.

Inspired by the way Liverpool's research team judged managers on underlying performance relative to
resources, not results or reputation (Ian Graham, *How to Win the Premier League*).

## What is on the page

0. **The league now** (since 2027-01-02): title, top-four, top-five and relegation chances for all 20 teams from
   10,000 simulated seasons, updated after new results. Mostly a market-based model (ratings from past closing odds),
   separate from the frozen forecast, and still less accurate than closing odds (`docs/data/live_backtest.json`).
1. **The fit:** the predicted change in United's style (his estimated effect minus Carrick's) for twelve
   metrics, with intervals; a weakness check; his estimated effect in every half-season he has managed.
2. **The forecast:** final points with an average new coach and with Pochettino, his contribution (the
   difference), what the betting market implies for final points, final-position probabilities and every
   remaining fixture. The forecast file in
   `docs/forecasts/` is never edited. A later version would get a new date, and the original stays visible.
3. **The tracker:** cumulative points against the frozen 50% and 80% bands, each match against its frozen
   expectation (misses are labelled as misses), an updated estimate of his effect, and the frozen forecast
   scored against the betting market's closing odds with Brier, log and ranked probability scores (added after
  the freeze, and labelled "frozen model vs market with later information": not a fair contest).
4. **How much the data can tell us:** how many matches it would take to tell his effect from zero.
   This season will mostly show noise, and the page says so.
5. **Method, limits and data:** a summary, the back-test, the limits and attribution.

## The central statistical point

United had under-performed their xG this season, so some improvement is expected under any coach
(regression to the mean, plus the usual new-coach effect). The forecast separates a **baseline** (an average
replacement coach) from **Pochettino's estimated effect** on top, and never credits him with improvement the
baseline already predicts. Full maths: [docs/methods.md](docs/methods.md).

## Reproduce

Python 3.13. Install the pinned versions with `pip install -r requirements.lock` then
`pip install --no-deps -e .` (or `pip install -e ".[dev]"` for unpinned versions). On Windows use the project
virtual environment's Python (`.venv/Scripts/python.exe`).

```
python -m pochettino_fit.fetch            # downloads public sources into data/raw/ (git-ignored)
python -m pochettino_fit.dataset          # match tables in data/processed/
python -m pochettino_fit.fd_stats         # football-data shots and corners
python -m pochettino_fit.fit              # manager model (PyMC); --summarise writes docs/data/model_summary.json
python -m pochettino_fit.profile          # United profile and finishing skill
python -m pochettino_fit.style --fit      # style fit -> docs/data/fit.json
python -m pochettino_fit.backtest         # back-test -> docs/data/backtest.json
python -m pochettino_fit.forecast         # preview only; --freeze refuses to overwrite or to run after the first match
python -m pochettino_fit.spread           # re-runs the frozen forecast in memory -> docs/data/forecast_spread.json
python -m pochettino_fit.tracker          # after each new match -> docs/data/tracker.json (see docs/tracker_plan.md)
python -m pochettino_fit.market --fetch   # closing-odds benchmark -> docs/data/market.json (odds stay local)
python -m pochettino_fit.scoring          # Brier, log and RPS scores -> docs/data/scoring.json
python -m pochettino_fit.live             # live season simulation -> docs/data/live/ (dated files, never overwritten)
python -m pochettino_fit.walkforward      # chooses and tests the live settings on past seasons (about 2 minutes)
python -m pochettino_fit.baseline_error   # uncertainty of the frozen baseline, for the tracker's effect update
python -m pochettino_fit.odds_backtest    # model against closing odds at past appointments (about 5 minutes)
python -m pochettino_fit.export           # manifest only; every step above that writes docs/data refreshes it
python -m pochettino_fit.inputs           # data/INPUTS.json: fingerprints of every input the frozen forecast used
pytest -q                                 # fast tests, no network (slow ones are skipped by default)
pytest -q -m slow                         # slow recovery tests: small PyMC fits that must recover known effects
python -m http.server 8000 --directory docs   # then open http://localhost:8000
```

Since 2026-12-16 the tracker takes United's npxG from football-data.co.uk xG minus 0.79 per penalty attempt,
with penalty attempts from a hand file (`data/united_penalties_2026_27.csv`, a row only for checked matches;
others are marked "estimated"). A scheduled GitHub Action (`update`, daily and on demand) runs the full tracker:
score, points against the frozen bands, the npxG check, his updated effect (red-card matches left out, with a
sensitivity line) and the market scores. It needs no FotMob notes and commits nothing outside `docs/data/` and
this README's tracker line (details in [docs/tracker_plan.md](docs/tracker_plan.md)).

The slow tests take about 15 seconds on the machine that built this (2 tests, run 2026-12-04). CI runs them
only on a manual run (Actions, "ci", "Run workflow"). The full synthetic recovery study in
[docs/recovery.md](docs/recovery.md) is a separate, much longer run (`python -m pochettino_fit.recovery`), not a
test.

`data/INPUTS.json` records the path, SHA-256, size, row count, source and date of every file the frozen
forecast read (90 files; no data values). `pytest tests/test_inputs.py` checks the files on your machine against
it and skips those you do not have, so you can confirm a local rebuild starts from the same inputs.

**Versions.** `requirements.lock` pins every package (universal: Windows and Linux) to the versions in the
environment that produced the frozen forecast; CI installs from it. That environment, as recorded in
`data/INPUTS.json` (copied 2026-12-04): Python 3.13.5 on Windows, numpy 2.4.3, pandas 2.2.3, scipy 1.18.1,
statsmodels 0.15.0, pymc 6.4.0, pytensor 3.3.8, arviz 1.3.0, xarray 2025.4.0, numba 0.64.0, pyarrow 21.0.0,
h5netcdf 1.8.3.
No package on the forecast's code path changed after the freeze; the packages that did are listed there.
To install: `pip install -r requirements.lock` then `pip install --no-deps -e .`

## Data and terms

See [docs/data_sources.md](docs/data_sources.md). In short: Understat (via an archive to April 2026),
FPL expected goals via [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League)
(post-freeze calibration only; data the Premier League's),
transfermarkt-datasets (CC0), football-data.co.uk (results, and closing odds for the market benchmark: no
odds are published), Wikipedia (CC BY-SA 4.0) and FotMob. Raw
data stays in `data/raw/` and is never committed. ClubElo is listed in the sources table but **not used**:
no league rating enters the model. FotMob data is never republished. The page shows only
results and our own model outputs derived from it. All club and player names refer to real public match
data, and there are no photos, crests, logos or broadcaster branding.

## Limits

- Public data only, league matches only.
- The frozen forecast mixes xG providers without calibration: Understat to 18 April 2026, Opta-based xG
  (FotMob, football-data) for 2026-27. A post-freeze calibration against FPL's Opta xG and three sensitivity
  re-runs (`docs/data/sensitivity_xg.json`, run 2026-12-04) move United's median by 2 points with calibrated
  inputs and by 5 with 2026-27 data only (see [docs/deviations.md](docs/deviations.md)).
- Comparing managers across leagues assumes an effect in xG difference means the same in every league.
- The model cannot see staff, injuries, the dressing room or January transfers.
- The club effect is fixed over twelve years in the main model. A post-freeze variant with club-season effects
  ([docs/manager_persistence.md](docs/manager_persistence.md), run 2026-12-04) finds them (sd 0.17); they take
  part of what the main model calls a manager's short-term effect, but the long-run spread between managers stays
  small and Pochettino's estimate barely moves. Because the variant lets a club change freely from season to
  season, it also covers a club that drifts; a stricter drift-only version was not fitted.
- The style metrics have no possession, field tilt or big chances.
- Whether style fit predicts results has not been back-tested, so the fit section is descriptive only.
- Closing odds forecast match results better than the model: in a back-test at 482 past appointments the
  market's log score was 0.026 lower (`docs/data/odds_backtest.json`, rerun 2026-12-16 with the margin
  removed by Shin's method, chosen on pre-2026-27 seasons). The model forecasts
  from the appointment date; the odds close just before each kick-off.

## Roadmap (not done yet)

- Full refits of the manager model during the season. The tracker currently uses a normal update between
  refits.
- A back-test of the manager terms at past appointments. The back-test covers the xG simulation only.
- A back-test of whether style fit predicts results.

## Licence

See [LICENSE](LICENSE).
