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
