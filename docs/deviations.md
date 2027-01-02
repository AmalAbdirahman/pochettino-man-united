# Deviations and post-freeze notes

The frozen forecast (docs/forecasts/2026-11-20.json) is never edited. Pre-freeze deviations from the method
are listed inside that file. Notes added after the freeze go here, dated. None of them changes the frozen
numbers.

## 2026-11-20: xG providers are mixed without calibration

The strength window combines Understat xG (all league matches to 18 April 2026) with FotMob-based xG (2026-27). The two providers never cover the same season here, so no calibration between them was possible. A shared shift between providers (one rating every chance a little higher) largely cancels in an xG difference and in attack against defence; a difference in spread (one provider separating good and poor chances more sharply) does not cancel, and would make 2026-27 strengths look more or less extreme than earlier ones.

Why it matters for the forecast: United's 2026-27 attack and defence, and every opponent's, are estimated
partly from FotMob-based xG while the earlier part of the window is Understat. If the providers differ in
spread, the 2026-27 part of each team's strength is scaled differently from the rest. The recency weighting
(half-life 180 days) gives 2026-27 more weight, so the forecast leans towards FotMob's scale. The back-test
used Understat only, so it does not measure this.

## 2026-11-20: no league bridge

methods.md (version 2) described a league-season offset anchored by league-average ClubElo. In the
implementation that offset cancels in the within-league outcome and was never estimated, and ClubElo was
never downloaded successfully. Cross-league comparison of managers rests on the assumption that an effect in
xG difference means the same in every league. methods.md sections 1a, 1b, 8 and 9 now say so. This does not
change the frozen forecast, which never used a league rating.

## 2026-11-21: squad list fact-checked against Wikipedia

`data/united_squad_2026_27.csv` (33 players, from the Wikipedia 2026-27 season page, squad statistics table
as of 2026-11-08) was rechecked against the same page on 2026-11-21. Every shirt number, name and position
matches, and no player was added or removed. The page's summer 2026 transfers explain the players with no
United league matches in 2025-26: Andrey Santos (from Chelsea), Karl Darlow (Leeds United), Youri Tielemans
(Aston Villa), Tynan Thompson (Tottenham Hotspur) and Carlos Baleba (Brighton & Hove Albion). Marcus Rashford
is listed in the squad after his 2025-26 loan; the page does not list a further loan. None of the summer
departures or loans out (for example Højlund, Casemiro, Onana, Bayındır) appear in the CSV.

The CSV itself is not edited, including its `verified` column, because the frozen forecast reads it. No
2026-27 player-level match data is available locally (the FotMob notes are team-level), so appearances this
season were not checked.

## 2026-12-04: 90 late-2025-26 matches have no xG in the forecast's strength window

The attack/defence fit behind the frozen forecast uses Premier League matches from 2025-07-01, recency-weighted
(half-life 180 days). In 2025-26, 90 of those 379 matches have no xG, so they are dropped from the fit
(`strength_model.long_rows` drops rows with no npxG). Nine of them are United's.

| Month | Matches | With Understat xG | No xG |
|---|---|---|---|
| February 2026 | 42 | 26 | 16 |
| March 2026 | 32 | 19 | 13 |
| April 2026 | 30 | 10 | 20 |
| May 2026 | 41 | 0 | 41 |

August 2025 to January 2026 have xG for every match. The gaps before 18 April are gaps in the Understat archive
itself (its EPL metadata holds 26, 19 and 10 matches for February, March and April 2026), not failed joins;
after 18 April the archive was frozen. Counts from `coverage.window_xg_by_month` on
`data/processed/matches.parquet`, run on 2026-12-04.

Why it matters: the end of 2025-26 is the most recent stretch before the summer, and the recency weighting
would have given it more weight than the autumn. Without it, 2025-26 strengths lean on August to January, and
the 2026-27 part (from FotMob-based xG) carries more of the weight. Which teams this helps or hurts depends on
how they played in those months, which the model cannot see. This does not change the frozen numbers; it is a
reason to treat the strength estimates as less current than the window suggests. A fix (FPL xG to fill the
gap, calibrated against Understat) is planned in a later session.

## 2026-12-04: flat penalty xG subtracted for other teams in 2026-27

For 2026-27, Understat is gone, and football-data.co.uk gives total xG (including penalties) with no penalty
count. For every 2026-27 Premier League match except United's (90 of the 100 to the data cut-off), the
forecast sets each side's npxG to football-data xG minus 0.109, floored at 0.05
(`season_sim.fill_npxg`). 0.109 is the 2025-26 Premier League penalty goals per team-match, over the 289
matches with known penalty goals, used as a stand-in for penalty xG per team-match. It is recorded in the
frozen file as `penalty_xg_subtracted_where_npxg_missing`. United's 2026-27 npxG comes from the FotMob
notes, which separate penalties.

Why it matters: a team that won a penalty keeps most of its penalty xG (about 0.79 for one penalty, less 0.109),
so its attack looks stronger and its opponent's defence weaker; a team that won none loses 0.109 of open-play
xG it really created. Over a season this averages out for most teams, but in 10 to 12 matches a club with two
or three penalties is noticeably flattered. Penalty goals per match also stand in for penalty xG, which is
roughly right on average (most penalties are scored) but not exact. This does not change the frozen numbers.
A fix (per-match penalty counts) is planned in a later session.

## 2026-12-04: xG calibration and sensitivity runs (post-freeze analysis)

What changed: new, post-freeze analysis only. FPL team xG (Opta, via the vaastav/Fantasy-Premier-League
archive; the data belongs to the Premier League, so only derived figures are published) was added for 2025-26
and 2026-27, together with per-match penalty attempts for 2025-26 (Transfermarkt penalty goals plus FPL missed
penalties). It is used for three things:

1. **Calibration** (`docs/data/xg_calibration.json`, details in methods.md): on 289 matches of 2025-26, Opta xG
   is about 7% lower than Understat's on average, with 0.91 times its spread. This measures the difference in
   spread that the 2026-11-20 note above could only warn about.
2. **Gap and penalties**: FPL covers the 90 late-2025-26 matches that have no Understat xG, and gives exact
   penalty attempts for every 2025-26 match (Transfermarkt agrees with Understat's penalty goals on all 289
   matches both cover). No source we have gives penalty goals for 2026-27, so those matches still use a flat
   rate. The fixes the two earlier 2026-12-04 notes call "planned" are therefore done for 2025-26 and only
   partly possible for 2026-27.
3. **Sensitivity** (`docs/data/sensitivity_xg.json`, `python -m pochettino_fit.sensitivity`): the frozen
   forecast's code, seed and squad re-run with different xG inputs. United's final points, median (80% range),
   and his contribution, mean (80% range):

| Inputs | Final points | His contribution |
|---|---|---|
| (a) Current inputs (reproduces the frozen forecast exactly) | 50 (39 to 61) | +0.55 (−5 to +6) |
| (b) Opta values mapped onto Understat's scale, late-2025-26 gap filled, penalties per match where known | 52 (41 to 62) | +0.62 (−5 to +6) |
| (c) 2026-27 matches only | 45 (32 to 58) | +0.55 (−4 to +6) |

What it means: fixing the documented input weaknesses moves United's expected total by about 2 points, inside
the frozen 80% range, and leaves his contribution where it was. Using only this season's matches lowers the
median by 5 points and widens the range: every team's strength then rests on about ten matches of this
season alone, so the run reflects this season's form and carries more uncertainty. His contribution is the same in all three, because it comes from the manager
model, not from these inputs.

Effect on the frozen forecast: none. `docs/forecasts/2026-11-20.json` is unchanged; run (a) reproduces it
exactly or nothing is written. One code change touched the forecast's path: `strength_model.py` now imports the
statsmodels GLM directly instead of `statsmodels.api` (same results; `spread` re-runs the frozen forecast
exactly), because `statsmodels.api` loads a library that Windows Application Control blocks on the build machine.

## 2026-12-04: market benchmark and a daily results job (post-freeze)

What changed: new, post-freeze additions; nothing in the model or the frozen forecast changed.

1. **Market benchmark** (`docs/data/market.json`, `python -m pochettino_fit.market`). Closing 1X2 odds from
   football-data.co.uk, margin removed proportionally (power method as a check). For each United match since
   the freeze the frozen forecast's win/draw/loss chances and the market's are scored (Brier and log score).
   After 3 matches the market scores better (log score 0.884 against
   0.947), which over three matches is mostly noise. Market-implied final points:
   53 (80% 44 to 61) from odds before the freeze, 48
   (40 to 56) from the latest odds (before 2026-12-04); the frozen forecast says 50 (39 to 61).
   Odds and per-match market probabilities are not published (football-data's footer reserves all rights).
2. **Back-test against closing odds** (`docs/data/odds_backtest.json`, methods.md). On 9,742 matches after
   482 past appointments Pinnacle closing odds beat the model: log score 0.965 against
   0.991 (difference +0.026, 90% +0.021 to +0.030). The comparison favours the
   market, which sets its price just before each kick-off, while the model forecasts from the appointment date.
   `backtest.case_samples` now also returns per-match chances from the draws it already makes; no extra random
   numbers are drawn, so the points back-test (`backtest.json`) is unchanged.
3. **Daily results job** (`.github/workflows/update.yml`, docs/tracker_plan.md). New results reach the page
   without the FotMob notes; their npxG check waits for the next local run, and his updated effect says which
   match it runs through. The README's tracker line is rewritten by the tracker between markers. The manifest
   no longer calls changes to `docs/data/` "uncommitted changes": they are the build's output.

Effect on the frozen forecast: none. `docs/forecasts/2026-11-20.json` is only read; the job's guard refuses to
commit anything outside `docs/data/` and `README.md`.

## 2026-12-04: Dixon-Coles correction tested, not kept (post-freeze)

What changed: a test only. The Dixon-Coles low-score correction, with ρ estimated at each past appointment
(median -0.057), made the back-test log score slightly worse (+0.0010, 90% +0.0003 to +0.0018, over 9,743 matches;
`docs/data/dixon_coles.json`). It raised the average draw chance from 23.4% to 24.6% against 24.3%
observed. By the keep-only-if-it-helps rule it is not used. Effect on the frozen forecast: none.

## 2026-12-04: is manager quality persistent? Club-season effects tested (post-freeze)

What changed: a model variant and an analysis only (`docs/manager_persistence.md`,
`docs/data/manager_persistence.json`). The variant adds a club-season effect to club strength. In synthetic
worlds with club-season shocks, the current model inflates tau and speeds up its decay, while sigma_mu is
hardly affected; the variant recovers the truth. On the real data (420 of 1,178 club-seasons had a mid-season
change) the variant finds club-season effects of sd 0.169; tau falls from 0.255 to 0.190, the half-life
rises from 0.83 to 1.24 years, and sigma_mu stays small (0.062 and 0.051). Pochettino's effect at
2026-11-18: +0.03 (90% -0.34 to +0.40) in the current model, +0.02 (-0.27 to +0.29) in the variant. By the rule
stated before the real fit, no second forecast is proposed. R-hat reaches 1.061 in some fits (see the write-up).

Effect on the frozen forecast: none. The default model, `fit_base.nc` and `docs/forecasts/2026-11-20.json` are
unchanged; the simulator draws no extra random numbers unless the new shock size is set.

## 2026-12-05: a drifting club effect is not fitted (wording only)

What changed: wording in the README, `docs/methods.md` and `docs/manager_persistence.md` (and the script that
writes it). They said a drifting club effect was untested, which made it read as an open gap. The club-season
variant of 2026-12-04 lets each club's strength differ freely from season to season, so it already allows a
club that improves or declines steadily; a random-walk club effect is a stricter form of that. Under the freer
variant the long-run manager spread stays small and Pochettino's effect barely moves, so the drift-only version
was judged unlikely to change anything and was not fitted. This is a judgement, not a result: no drift-only
model was run.

Effect on the frozen forecast: none. No model, data or published number changed.

## 2026-12-16: tracker npxG from football-data, red-card matches out of the headline effect (v2 session 1)

What changed: the tracker no longer needs the FotMob notes. United's npxG per match is football-data.co.uk xG
minus 0.79 per penalty attempt, with attempts from a committed hand file (`data/united_penalties_2026_27.csv`);
a match with no row gets the flat penalty rate and is marked "estimated". The daily job now publishes the npxG
check and the effect update instead of leaving them pending. Matches with a red card (football-data has no
minute, so no 11 v 11 cut) are left out of the headline effect update; `effect_with_red_cards` keeps them.

Why: the daily job could not see FotMob, so Coventry (home) and Crystal Palace (away) had no npxG check and the
effect stopped at 3 of 5 matches; and the effect update used the Liverpool match (a United red card) at full
weight although the model's unit is 11 v 11. The live FPL API was the planned penalty source, but it has no
field for penalties scored, so a hand file replaced it. Before the change, the cost of a flat penalty rate was
measured on 2025-26 only (`docs/data/penalty_check.json`): it flips 39 of 758 inside/outside calls (5.1%) and
moves the effect by at most 0.13 over five matches.

Numbers before and after (`docs/data/tracker.json`): npxG checks 3 of 5 before, 5 of 5 after (2 estimated:
Coventry, Crystal Palace); inside the 80% interval 2 of 3 before, 4 of 5 after; his effect -0.16 (80% -0.43 to
+0.11, 3 matches, Liverpool included) before, +0.01 (80% -0.26 to +0.27, 4 matches, Liverpool left out) after;
with the red-card match included, -0.12 over 5. Where FotMob and football-data both exist after the freeze
(Liverpool, Brentford, Newcastle), the npxG difference agrees to 0.00.

Effect on the frozen forecast: none. `docs/forecasts/2026-11-20.json`, its inputs and the code that produced it
are unchanged; only the tracker's source and its effect update changed.

## 2026-12-16: margin removed by Shin's method, chosen on pre-2026-27 seasons; RPS added (v2 session 2)

What changed: the bookmaker margin is now removed by Shin's method instead of proportionally. The method was
chosen by the lowest mean log score of de-margined market-average closing odds over the big five leagues, 2019-20
to 2025-26 (12,458 matches, none from 2026-27). The choice and scores are in `config.yaml` and
`docs/data/margin_choice.json`. The proportional method is now the check beside it (it used to be power). New
`scoring.py` adds the ranked probability score and publishes `docs/data/scoring.json`. The tracker comparison is
labelled "frozen model vs market with later information", and the fair contest (live model vs closing odds) is
marked pending. `fit.json` gains a chance baseline (2.4 of 12 style metrics would clear an 80% interval by
chance; 2 did). The page shows the back-test's PIT histogram and coverage gap.

Why: proportional was a choice made by hand, and the plan requires a choice made by data on seasons before the
live one. The result is close: Shin and power tie (gap 0.0000005, 90% interval −0.00014 to +0.00015).
Proportional is worse by 0.00033 (0.00003 to 0.00061), and it was best in the Premier League alone.

Numbers before and after: market log score over the 5 tracked matches 0.870 to 0.862 (Brier 0.507 to 0.502). The
frozen forecast is unchanged (0.890) and behind the market on all three scores. Market-implied final points:
median unchanged (53 at the freeze, 47 latest); the 80% range at the freeze moves from 44-61 to 44-62.
Back-test on Pinnacle closing odds (`odds_backtest.json`): market log score 0.9650 to 0.9649, model minus market
+0.0258 to +0.0259 (90% +0.021 to +0.030 in both).

Effect on the frozen forecast: none. `docs/forecasts/2026-11-20.json`, its inputs and the code that produced it
are unchanged. Only the market benchmark and the page text changed; the style fit was not refitted.

## 2026-12-16: manifest's "uncommitted changes" flag fixed (v2 session 2)

What changed: `export.py` read `git status --porcelain` with the leading space of the first line stripped, so a
change to `docs/data/manifest.json` alone was read as a change outside `docs/data/`, and the page footer said
"plus uncommitted changes" when the code matched the commit (for example the published manifest at 0eb8177).
The flag now counts only changes outside `docs/data/`.

Effect on the frozen forecast: none. Only the page footer's flag changes.

## 2027-01-02: market averages published in blocks of matches

What changed: `market.json` no longer lists running average scores by match, and the market averages in
`scoring.json` move only when a whole block of matches is complete: after 8, then 13, 18, 23 and 28. They are
rounded to three decimals. The daily job no longer prints running averages to its public log. The frozen
forecast's own scores are still published for every match.

Why: this was a mistake in what was published. The change in an average from one match to the next gives that
match's score, and the log and Brier scores together give the market's three chances. Recovered from the public
file, the chances for 5 matches were within 0.0033 of the true ones. That broke the rule that per-match market
probabilities are not published. The averages for the first 8 matches remain in the repository's history, which
is not rewritten; that is why the first block is 8 matches.

Effect on the frozen forecast: none. No score changed: the averages over the 8 matches are the same numbers.

## 2027-01-02: live season simulation built on ratings from past odds (v2 sessions 3 and 4)

What changed: a new, separate simulation of the whole league (`ratings.py`, `live.py`, `walkforward.py`,
`docs/data/live/`, run by the daily job when there is a new result). It departs from the v2 plan in three ways:

1. **Market ratings instead of npxG.** The plan refitted the npxG model weekly and blended it with odds. Tested on
   2020-21 to 2025-26, npxG refitted before each round is 0.020 behind closing odds in log score; ratings
   from past odds are 0.009 behind. A blend with same-match odds gained nothing. The page calls the
   simulation mostly market-based.
2. **The half-life is chosen on final points (CRPS), not on the ranked probability score of the next match.** The
   first two runs chose by next-match log score (30 days, then 15 once the grid was widened). The season table is
   what the simulation is for, so the rule was changed to final points, which chose 60 days. The rule uses the
   tuning seasons only, but the test-season scores of the earlier choices had been seen by then (0.008 and 0.007
   behind closing odds for the next match, against 0.009 now), so the change did not favour the
   published test score.
3. **Ridge and rho grids were widened** because the first choices sat on their edges. Ridge still sits at the lowest
   value tried; the scores are nearly flat there.

No 2026-27 match was used to choose anything.

Effect on the frozen forecast: none. It uses none of this code and keeps its 180-day half-life.

## 2027-01-02: four uncertainty figures corrected

What changed, and the numbers before and after:

1. **His updated effect** now allows for the frozen baseline's own uncertainty: +0.11 (80% -0.13 to +0.36) becomes
   +0.10 (-0.16 to +0.36); chance it is positive 72% to 69%. With the red-card match, 0.00 to +0.01.
2. **Frozen model against the market** uses a paired t interval instead of a bootstrap, which is too narrow for 8
   matches: log score gap +0.062, 90% interval 0.021 to 0.106 becomes 0.011 to 0.112. The market is still ahead.
3. **Back-test coverage** is quoted with whole points shared out at the interval ends: the 80% bands
   held 73% of outcomes (76% when ends count as inside) and the 50% bands 44% (49%), so
   both are too narrow. The forecasts themselves did not change.
4. **Style metrics clearing by chance:** 2.4 of 12 was wrong, because it ignored the model's shrinkage. The right
   figure is about 0.5, checked two ways. Two cleared; two or more would happen about 8% of the time if the metrics
   were independent, and more often because they are correlated.

Effect on the frozen forecast: none. Its own statements (76% coverage, detectability) stay as published.

## 2027-01-02: weekly live scoring panel (v2 session 5)

What changed: each new dated live file (`docs/data/live/YYYY-MM-DD.json`) now also stores the live model's
analytic win, draw and away chances for every remaining Premier League fixture (`fixtures`, computed from the
fitted goal rates and pooled Dixon-Coles rho without the season-long strength noise). `2027-01-02.json` is left
untouched, so live match scoring starts with the next dated file. `scoring.py` scores every completed Premier
League match that has a forecast file dated strictly before match day (and with `data_through` strictly before
match day) against closing odds on Brier, log and ranked probability scores, and publishes the running contest
under `fair_contest` in `docs/data/scoring.json` and on the page.

Three departures from the v2 session 5 plan:

1. **Paired t interval instead of a match-cluster bootstrap.** Early blocks hold only 10 to 30 matches (1 to 3
   rounds), where a bootstrap over matches or rounds is too narrow. A paired t interval over matches is used
   instead (consistent with `frozen_vs_market`). Caveat: it treats matches as independent, ignoring within-round
   and repeated-team correlation, unlike `walkforward.py`'s block resampling.
2. **No blend column.** Blending with same-match closing odds added nothing in the pre-2026-27 test, so there is
   no blend to score alongside the live model.
3. **Complete blocks of 10 matches.** Market averages, differences and intervals for the live contest appear only
   in complete blocks of 10 matches (`scoring.live_blocks` in `config.yaml`), rounded to three decimals, with no
   per-match market fields, so no single match's market probabilities can be recovered.

Effect on the frozen forecast: none. `docs/forecasts/2026-11-20.json` and `docs/data/live/2027-01-02.json` are
unchanged.
