# Tracker plan: what is public after each match

The tracker compares every United league match after 20 November 2026 with the frozen forecast
(`docs/forecasts/2026-11-20.json`), which is never edited. This file says exactly what is published and what
stays on my machine. The rule behind it: third-party xG figures are not ours to republish, so **no per-match
xG value is ever published**, in any mode.

## Source (since 2026-12-16)

United's npxG per match is football-data.co.uk xG (`HxG`/`AxG`, penalties included) minus 0.79 per penalty
attempt. Penalty attempts come from the hand file `data/united_penalties_2026_27.csv` (committed, one source
per row). Add a row only for a match you have checked, zeros included; a match with no row uses the flat
penalty rate and is shown as "estimated". Matches with a red card keep their npxG check but are left out of
the headline effect update (the model compares 11 v 11 and football-data has no red-card minute). Until
2026-12-15 the source was the local FotMob notes; see `docs/deviations.md`.

## After each match (optional local run)

1. If the match had a penalty, add a row to `data/united_penalties_2026_27.csv` with a source.
2. Optionally run `python -m pochettino_fit.tracker`. It writes `data/processed/tracker_local.json`
   (everything, local only) and `docs/data/tracker.json` (the public file, filtered by `tracker.publication`).
   If the FotMob notes exist in `data/raw/`, it also logs the per-match gap between the two sources, in the
   local file only.
3. Commit and push. The frozen forecast is checked by a SHA-256 test.

## The daily job

A scheduled GitHub Action (`.github/workflows/update.yml`, daily and on demand):

1. Downloads this season's and last season's Premier League files from football-data.co.uk into
   `data/raw/football_data_live/` on the runner (never committed; the frozen forecast's inputs are untouched).
2. `python -m pochettino_fit.tracker --results-only` runs the full tracker from football-data and the
   committed penalty file, never reading FotMob: results, points bands, npxG checks and his updated effect.
   It also rewrites the README's tracker line (between its markers). It never calls the FPL API.
3. `python -m pochettino_fit.market` updates `docs/data/market.json`, then the manifest; then the tests run.
4. A guard fails the job if anything outside `docs/data/` and `README.md` changed, and it commits only if a
   result or score changed.

If the football-data file has fewer matches than the published tracker, nothing is written. A score that
differs between the published tracker and football-data stops the job instead of overwriting.

## What is public

| Item | Source | `derived_only` (default) | `results_only` |
|---|---|---|---|
| Result: opponent, venue, score, points | public result | yes | yes |
| Points since the freeze against the frozen 50% and 80% bands, inside or outside | result + frozen file | yes | yes |
| Frozen expectations per match: expected points, win/draw/loss chances, npxG difference expectation and interval | frozen file | yes | yes |
| Whether the match's npxG difference fell inside its frozen interval (yes or no), "estimated" and red-card flags | our model, computed from football-data xG | yes | no |
| Share of matches inside their interval | our model, computed from football-data xG | yes | no |
| His updated effect: mean, 80% interval, chance it is positive; the same with red-card matches included | our model, computed from football-data xG | yes | no |
| Market benchmark (`market.json`): which forecast scored better per match, market-implied final points. Average scores (`scoring.json`): whole blocks of matches only (United blocks of 5 after 8; live league blocks of 10) | our scores, computed from football-data closing odds | yes | yes |
| Live season simulation (`data/live/<date>.json`): title, top-four, top-five and relegation chances, points ranges, plus the model's own pre-match chances for remaining fixtures (from the run after 2027-01-02) | our simulation, from ratings fitted to past closing odds | yes | yes |
| Uncertainty of the frozen baseline by fixture (`baseline_error.json`), used in the effect update | our re-run of the frozen forecast (local run only; fixed) | yes | yes |

## What stays local, always

| Item | Why |
|---|---|
| Actual npxG for and against, and their difference | football-data xG figure (matches FotMob's) |
| Per-match effect observation (actual minus the frozen expectation) | an xG figure shifted by a known constant |
| Chance quality conceded: npxG per shot, big chances, npxG against (only if the FotMob notes are present) | FotMob figures |
| FotMob cross-check gaps | FotMob figures |

The page never shows these. A test (`tests/test_tracker.py`) fails if any of them reaches the public file
in either mode.

## Choosing a mode

- **`derived_only`** (default) publishes our own model outputs. They are computed from xG but are
  not xG figures: a yes or no per match, a share, and a posterior for his effect. One caveat: the
  updated effect mean is a weighted average of the prior and the per-match observations, so with the prior
  and noise level (both in the frozen file) a reader could work back to the **average** npxG difference
  over the matches so far, though not to any single match's figure.
- **`results_only`** publishes results and the frozen bands only. Use it if that aggregate is judged too
  close to republishing xG data. The page then shows points against the frozen bands and expected
  points, and marks the npxG check as "not published".

Switch by setting `tracker.publication` in `config.yaml` and rerunning the tracker. There is no setting that
publishes FotMob values; the earlier `publish_fotmob_values` switch was removed on 2026-11-20.
