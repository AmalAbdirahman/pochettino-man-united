# Methods (version 2): Pochettino at United

Every part of the model: the equation, the assumptions, why it is there, and where it can break.
Version 2 replaces the two-stage Elo design of version 1 with a single-stage pairwise model, after review.

---

## 0. Data and notation

| Symbol | Meaning |
|---|---|
| k | one league match, ONE row per match, from the home team's view |
| H(k), A(k) | home and away team |
| l, s | league and season |
| c | club; m | manager; b | half-season block (time unit for manager drift) |
| w_k | minutes played 11 v 11 / 90 (match cut at the first red card) |
| y_k | (home npxG − away npxG) per 90 over the 11 v 11 minutes |

Scope: league matches in the big five leagues, 2014-15 to the data cut-off (13 November 2026; Understat xG ends 18 April 2026). No cups and no European matches, for every team and manager alike.

**Why one row per match.** With one row per team, each match appears twice with mirrored outcomes, so the errors are perfectly negatively correlated. That doubles the apparent sample and makes intervals about 1.4 times too narrow.

**Why npxG difference.** Goals and points carry much more luck. xG difference predicts future results better. Penalties are rare and weakly linked to how a team plays.

**Weak points**
- xG only sees shots.
- Providers' xG models differ. Calibrate one source on another with a season both cover before mixing them.
- Truncating at red cards removes slightly more data from aggressive teams.

---

## 1. The single-stage pairwise model

y_k = h_{l,s} + (S_{H,k} − S_{A,k}) + (θ_{m(H),b} − θ_{m(A),b}) + (δ_{τ(H)} − δ_{τ(A)}) + β (L_{H,k} − L_{A,k}) + ε_k

ε_k ~ N(0, σ² / w_k)

| Term | Meaning |
|---|---|
| h_{l,s} | Home advantage for league l in season s. Hierarchical around a global mean, so 2020-21 (no crowds) can drop toward zero. |
| S_{c,k} | Team strength, section 1a |
| θ_{m,b} | Manager effect in time block b, section 2 |
| δ_τ | Tenure effect, shared by all managers: τ = year 1, 2, 3+ of a spell |
| L_{c,k} | Recent luck: goals minus npxG over the team's previous 10 league matches |
| β | How much recent luck predicts the next match's xG difference. Expected near zero; its job is to stop regression to the mean being credited to a new manager. |

### 1a. Team strength

S_{c,k} = λ_{l,s} + κ_c + b_V · log V_{c,s−1}

- **λ_{l,s}: league-season offset.** Both teams in a league match share it, so it cancels exactly in the outcome y (a within-league xG difference) and **is not estimated**. No league bridge is used: no ClubElo or other league rating enters the model (the ClubElo download failed and the column is empty). What remains league-specific is home advantage h(l, s).
- **κ_c: club effect.** Structure, recruitment, facilities. A slowly drifting κ (the same process as the manager effect, since clubs change) was planned as an optional extension and was not fitted. A club-season effect (independent each season, so it also allows drift) was tested after the freeze as a variant: it moves part of the manager's time-varying effect to the club but leaves the long-run manager spread small, and Pochettino's estimate barely moves; see [manager_persistence.md](manager_persistence.md). The stricter drift-only version was therefore not pursued ([deviations.md](deviations.md), 2026-12-05).
- **log V_{c,s−1}: pre-season squad value** from the previous summer. Lagged, so a manager's own success raising player values does not leak in. The log reflects diminishing returns.

**Why not team-level Elo.** ClubElo is a smoothed record of results.
1. It already contains the club effect, so subtracting it leaves κ_c measuring only the gap between a club's xG and its results.
2. It catches up with a good manager during his spell, so his residuals shrink in years two and three even if performance stays the same. The tenure "fade" would then be fake.
Estimating strength inside one model avoids both.

### 1b. Identification

- Manager vs club: identified because managers move between clubs (the data form connected networks of managers and clubs). A manager who only ever coached one club is identified only through priors.
- Level constraints: κ_c sums to zero within each league.
- League vs league: not needed for y, because y never compares teams from different leagues. Comparing **managers** across leagues rests on one assumption: a manager's effect, measured as xG difference per 90 against the clubs in his league, means the same in every league. Managers who moved between leagues (Pochettino: Premier League to Ligue 1 and back) connect the leagues' manager effects through the shared pooling prior, not through a league rating.

**Weak points**
- The cross-league assumption is the weakest link. An effect of +0.2 xG difference per 90 against Ligue 1 opponents may not be worth +0.2 against Premier League opponents (PSG faced weaker opposition on average, which compresses or stretches the room for a manager to add xG difference). The model cannot test this; the leave-one-spell-out refits (section 8) show how much his estimate depends on each spell, including PSG.
- Squad value is a market estimate, not a wage bill.
- The model is additive and linear in xG difference. Very lopsided matches may not fit.

---

## 2. Manager effect over time

θ_{m,b} = μ_m + η_{m,b}

η_{m,b} = e^{−γ Δ_b} η_{m,b−1} + ν_{m,b},  ν_{m,b} ~ N(0, τ² (1 − e^{−2γ Δ_b}))

- μ_m: long-run level. η: current deviation, which decays toward zero.
- Δ_b: years between the manager's consecutive blocks with data. A long gap lets η fade and widens uncertainty.
- γ > 0: decay rate, estimated across all managers. Half-life of a deviation = ln 2 / γ years.
- This is the exact discretisation of an Ornstein-Uhlenbeck process, so it stays stationary (variance τ²) whatever the gaps.
- **Blocks, not matches.** One latent state per half-season. A state per match (hundreds per manager, each almost identical to the last) makes the sampler grind.

### 2a. Partial pooling, non-centred

μ_m = σ_μ z_m, z_m ~ N(0, 1);  κ_c = σ_κ z_c;  η built from standard-normal innovations.
Without this, the sampler struggles when σ_μ is small (the "funnel").

For intuition, with no time drift a manager's estimate is pulled toward zero by:
μ̂_m ≈ B · r̄_m,  B = σ_μ² / (σ_μ² + σ² / n_eff)

### 2b. International spells

For each national-team match q under manager m:

r_q = λ_int · θ_{m,b(q)} + ε_q,  ε_q ~ N(0, σ_int² / w_q)

- r_q = result minus World Football Elo expected result (as in the USA script); w_q = 1 competitive, about 0.5 friendly.
- λ_int ~ N(0.5, 0.5²): wide, because international management is a different job.
- These matches inform the effect only, never the style signature.

**Weak points**
- Selection: managers are sacked after bad runs, which cuts their worst data short. Hiring after bad luck is handled by β, not removed entirely.
- The manager is credited with everything around him: signings made for him, assistants, injuries.
- "Average" (zero) means the average manager in the big five leagues, already a high bar.
- With few managers having both club and international data, λ_int is weakly identified. Report Pochettino's estimate with and without the USA spell.

---

## 3. Finishing skill

For player p, career non-penalty goals G_p and npxG X_p:

G_p − X_p = φ_p X_p + e_p,  Var(e_p) ≈ 0.85 X_p

- The variance comes from shot outcomes being roughly independent Bernoulli trials: Σ p_s(1 − p_s) ≈ (1 − average shot xG) × X_p.
- So the estimate φ̂_p = (G_p − X_p) / X_p has variance ≈ 0.85 / X_p: precision grows in proportion to xG.
- Prior φ_p ~ N(0, σ_φ²), σ_φ ≈ 0.05. Tight, because skill is small and career totals overstate it (players who finish badly early leave big clubs and take fewer shots).
- Team multiplier: f_U = 1 + Σ_p π_p φ_p, with π_p each player's expected share of United's npxG.

**Weak points:** career data cross teams and xG providers; opposition goalkeeping is ignored.

---

## 4. Style and fit

### 4a. Style model

For each style metric d (possession, field tilt, shots per 90, xG per shot for and against, set-piece share of xG, pressing proxy), the same structure as section 1, applied to team-match values x_{k,d}:

x_{c,k,d} = λ_{l,s,d} + κ_{c,d} + θ_{m,d} + ε

(one row per team per match is fine here, because each team's own style metric is not the mirror of the opponent's. Possession is the exception: use the home team only.)
Shot-based metrics are computed in level or one-goal game states where shot timings allow.

### 4b. The quantity that matters: predicted change

- United's style under Carrick ≈ κ_U + θ_Carrick (estimated from data to the cut-off; Understat metrics end 18 April 2026)
- United's predicted style under Pochettino ≈ κ_U + θ_P
- **Predicted change** Δ = θ_P − θ_Carrick (one value per style dimension)

Distance: D² = Δᵀ R⁻¹ Δ, with R the correlation matrix of style metrics, so correlated metrics (possession and field tilt) are not counted twice. Compute D² for every posterior draw and report its distribution, and its percentile among all real managerial changes in the data.

**Why not compare his effect with United's profile directly.** His effect is a shift relative to a club; United's profile is a level. They are different quantities. Rescaling his shrunk effects to match would also undo the shrinkage and inflate noise.

**Imposition strength:** share of a manager's teams' style variation explained by θ_m rather than κ_c. High means he imposes his system wherever he goes.

**Weakness check:** his effect on xG per shot against, big chances against and set-piece xG against (the dimensions where United are weak).

**Weak points**
- Style fit predicting results is a hypothesis. Test it in the back-test; if it does not predict, report it as description only.
- Carrick's effect is estimated from a short spell, so Δ is uncertain.
- Possession and field tilt cannot be filtered by game state with match-level data.

### 4c. Implementation notes (version 2.4, prompt 5)

- Data: one row per team per match. Shots and corners for and against come from football-data.co.uk (big five, 2014-15 to the data cut-off, 2026-27 included; `fd_stats.py`), so Carrick's 2026-27 matches count; the other metrics come from the Understat archive (to 2026-04-18). Each metric is standardised over all rows, so effects are in team-match sd units; they are never rescaled by their own spread.
- One partially pooled PyMC fit per metric: league-season offset (N(0, 1)), club κ and manager θ non-centred with half-normal(0.5) scales, residual sd σ/√w. Ratio metrics (npxG per shot in level or one-goal states, set-piece share) are per-match ratios weighted by their denominator; PPDA is logged.
- Metrics: shots and corners for and against (football-data), npxG per shot for and against, set-piece share of npxG for, set-piece npxG against, npxG against, PPDA, deep completions for and against. Possession, field tilt and big chances are not in Understat, so they are not in the style model.
- Δ draws pair the k-th draw of each metric's fit (the fits are independent). R is the pairwise correlation of the raw metrics over team-matches.
- Percentile: D² of the posterior-mean Δ, compared with D² of the posterior-mean Δ for every change of manager at a club in the data. D² over draws is reported too, but it includes posterior noise and is larger.
- Imposition strength: σ_θ² / (σ_θ² + σ_κ²) per metric (how much of style variation managers explain in general), and the percentile of |θ_P| among managers with at least 76 matches.
- Natural-unit levels for United are λ(ENG 2025-26) + κ_U + θ, transformed back. "Now" uses the outgoing manager's θ and "under Pochettino" uses his.
- Carrick has 29 football-data matches but only 10 Understat matches (none in 2026-27), so on the Understat metrics his θ is shrunk towards zero and Δ is mostly Pochettino's own effect. Real managerial changes for the percentile are taken from the football-data table.

---

## 5. Forecast

### 5a. Attack and defence model for the forecast

From the same data, a log-link model for npxG for each side:

log E[npxG_{i vs j}] = μ + h·home + a_i − d_j + θ^a_{m(i)} − θ^d_{m(j)} + δ^a_{τ(i)} − δ^d_{τ(j)}

The log link keeps rates positive (an additive model can predict negative xG for a weak attack against a strong defence).

**xG providers in the strength window.** The strength window combines Understat xG (all league matches to 18 April 2026) with FotMob-based xG (2026-27). The two providers never cover the same season here, so no calibration between them was possible. A shared shift between providers (one rating every chance a little higher) largely cancels in an xG difference and in attack against defence; a difference in spread (one provider separating good and poor chances more sharply) does not cancel, and would make 2026-27 strengths look more or less extreme than earlier ones. Recorded after the freeze in docs/deviations.md; the frozen forecast is unchanged.

### 5b. Replacing the outgoing manager

United's current attack and defence estimates were formed under Carrick, so they contain his effect and his tenure stage. Strip them out first:

a_U⁰ = a_U − θ^a_Carrick − δ^a_{τ(Carrick)}  (same for defence)

Then two runs:
- **Baseline:** a_U⁰ + an average manager (θ = 0) + δ^a_1
- **Pochettino:** a_U⁰ + θ^a_P + δ^a_1

His contribution = Pochettino run − baseline run. The uncertainty in Carrick's effect carries through.

### 5c. Simulating a match

For each posterior draw and each remaining fixture:
1. Expected npxG for each side from 5a.
2. **Match-level xG shock:** actual npxG = expected × e^{ζ}, ζ ~ N(−s²/2, s²) (mean-preserving), with s fitted from the spread of match xG around its expectation. Without this step, simulated scorelines have too little variance (too few thrashings and shock results).
3. Goals ~ Poisson(f_i × actual npxG + penalty rate). Add the Dixon–Coles low-score correction if the back-test shows draws are under-predicted.
4. Points, then the league table (simulate every remaining fixture in the league, other teams from their current estimates).

Outputs: points for the rest of the season with an interval; final-position distribution; P(top half); P(bottom three). The squad is frozen at the freeze date.

**Weak points:** other teams' strengths are fixed; January transfers and injuries are not modelled; points intervals will be wide (say so).

### 5d. Implementation notes (version 2.2, prompt 6)

What the code does where it differs from 5a to 5c. The same list is stored in every frozen forecast file.

- **Manager terms are not fitted inside the log-link model.** The attack/defence model (`strength_model.py`) is a recency-weighted quasi-Poisson GLM without manager terms. United's manager terms come from the section 1 posterior (npxG difference per 90) and are split half to attack and half to defence on the log scale.
- **What is stripped.** United's fitted strength spans Amorim, an interim coach and Carrick, so the stripped term is the recency-weighted average of (manager effect + tenure effect) over the same matches, draw by draw.
- **No match-level shock.** The back-test on 482 past mid-season appointments (`docs/data/backtest.json`) scored the simulation without the shock better on mean log score and CRPS, so the shock is off (section 8.3). Goal calibration (non-penalty goals per npxG) also did not help and is off.
- **2026-27 npxG for other clubs** is football-data xG minus the 2025-26 penalty goal rate per team-match.
- **The luck term (beta) is not used** in the forecast; its posterior mean is about 0.016.
- **The back-test covers the strength and simulation machinery only**, not the manager terms; that needs a manager-model refit at each appointment.

---

## 6. Detectability

Rough frequentist version, with match noise σ and effect Δ:
n ≈ (1.96 + 0.84)² σ² / Δ². With σ ≈ 1.2 and Δ ≈ 0.2, n ≈ 280 matches.

Bayesian version: posterior sd after n matches ≈ (1/σ_post,0² + n·w̄/σ²)^(−1/2).

Use the fitted σ and Pochettino's posterior sd, and state the answer on the page. The tracker will mostly show noise this season, and that is expected.

---

## 7. Tracker

After each United league match: add it, refit (or approximate with a normal update between refits: precision adds w_k/σ², mean is the precision-weighted average), and append:
- forecast npxG difference and interval vs actual;
- cumulative points vs the frozen forecast band;
- chance quality conceded (xG per shot against, big chances against) vs United's level before the appointment;
- updated posterior for his effect at United.

The frozen forecast is never edited.

### 7a. Implementation notes (version 2.3, prompt 7)

- The tracker reads the earliest file in `docs/forecasts/` (the original) and refuses to write anywhere in that folder.
- New matches come from the local FotMob notes; each gameweek after the freeze is matched to its frozen fixture by opponent and venue.
- The frozen per-fixture npxG interval covers the expected value only. Actual matches are checked against a predictive interval at the same level: sd = √(sd_expected² + σ²), normal approximation.
- Cumulative points are compared with the sum of the frozen per-fixture points draws (1,000 draws stored per fixture, shared across fixtures so their correlation is kept); PIT is reported with the mid-point rule for ties.
- His effect: normal update between refits. Each match gives one observation, actual npxG difference minus the frozen baseline-run expectation, with variance σ² at full weight. The FotMob notes have no red-card minutes, so there is no 11 v 11 truncation here (a full refit uses the match table and does truncate).
- Chance quality conceded (npxG per shot against, big chances against, npxG against per match) is compared with United's 2026-27 matches before the appointment.
- FotMob-derived values (actual npxG, the per-match effect observation, chance quality) stay in `data/processed/tracker_local.json`; `docs/data/tracker.json` holds results and our own model outputs only, in every mode. `tracker.publication: results_only` also drops our outputs computed from FotMob xG (see docs/tracker_plan.md).

### 7b. Source change (v2, 2026-12-16, after the freeze)

- United's npxG per match now comes from football-data.co.uk xG (`HxG`/`AxG`, penalties included) minus 0.79 per penalty attempt (`sources.united_npxg_from_fd`). On United's 13 matches in both sources, football-data xG matches FotMob's to within 0.02 on average, and the penalty step is FotMob's own 0.79, so the scale is unchanged; on the three tracked matches in both, the npxG difference agrees exactly.
- Penalty attempts come from a hand file, `data/united_penalties_2026_27.csv`, with a source per row. A row is needed only for a checked match (zeros allowed). A match with no row gets the flat rate (0.121 attempts per team-match, 2025-26) on both sides, which cancels in the difference, and is marked "estimated". Never an assumed zero.
- Why a flat default is acceptable, measured before the change on 2025-26 (`python -m pochettino_fit.penalty_check`, `docs/data/penalty_check.json`, 379 matches, Opta xG, exact penalty counts): 18.5% of team-matches have a penalty imbalance; the flat rate flips the 80% inside/outside call in 39 of 758 team-matches (5.1%); it moves the effect update by a median 0.03 and at most 0.13 over five matches (0.66 posterior sd), 0.06 over 19. So single checks can flip, which is why checked penalty counts are worth adding.
- Red cards: football-data gives red cards (`HR`/`AR`) but no minute, so the 11 v 11 cut is impossible. Matches with a red card for either side keep their npxG check but are left out of the headline effect update; `effect_with_red_cards` includes them as a sensitivity line.
- The FotMob notes are now optional: a local run logs the per-match gap in the npxG difference between the two sources (`fotmob_check`, local file only). The daily job runs the same tracker without them.

---

## 8. Validation

1. **Synthetic recovery:** simulate leagues with known κ, μ, γ, δ, β and home advantage (including managers whose quality drifts, and managers who change club). The model must recover them within its intervals about as often as the intervals claim.
2. **Back-test** on past mid-season appointments: cut all data at the appointment date, forecast, compare.
   - Coverage of 50% and 80% intervals.
   - PIT histogram (flat = calibrated).
   - Log score and CRPS against simpler models: no manager effect; no time drift; no luck term.
3. **Ablation:** keep a component only if it improves the back-test.
4. **Against the market (post-freeze):** per-match chances at the same appointments scored against closing odds; see "Post-freeze: the betting market as a benchmark" below.
5. **Sensitivity (as run):** refits without the USA spell and without each club spell in turn (Spurs, PSG, Chelsea), reported in docs/data/model_summary.json and on the page. There is no league-bridge sensitivity because no league bridge is estimated (section 1a). Half-season against season blocks: **not run**.

---

## 9. Biggest remaining risks

1. Cross-league comparisons of managers rest on the assumption that an effect in xG difference means the same in every league (section 1b); no league rating anchors it.
2. Little information: three club spells plus the USA; most of his forecast effect comes from the prior and older spells.
3. Constant club effect in the main model. The club-season variant relaxes it (any season-to-season change, drift included) and leaves Pochettino's estimate almost unchanged ([manager_persistence.md](manager_persistence.md)); a drift-only version was not fitted.
4. Style fit is untested until the back-test says otherwise.
5. Mixing xG providers without calibration: Understat to 18 April 2026, FotMob-based xG for 2026-27, no overlapping season (section 5a).

---

<!-- RESULTS:START -->
## 10. Results (generated from docs/data/model_summary.json; do not edit by hand)

Data to 2026-11-13; effects evaluated at 2026-11-18. Units: non-penalty xG difference per 90 minutes (11 v 11); positive = better.

### Implementation notes (version 2.1)
- The league offset lambda cancels exactly in a within-league xG difference, so it is not estimated; cross-league comparisons rest on managers who moved between leagues and on the priors.
- Squad value enters as a club mean (b_between) plus the within-club change (b_value), so b_value is not biased by persistent club differences; kappa alone is not identified, only club strength.
- Synthetic recovery (docs/recovery.md): 90% intervals covered about 85-87% of true manager and club values at full size, so treat intervals as slightly too narrow.

### Pochettino

- Long-run level mu: +0.00 (90% -0.10 to +0.10); P(above average) 52%; posterior mean above 61% of the 605 managers in the data.
- Effect theta at 2026-11-18: +0.03 (90% -0.34 to +0.40).

| block | team | theta (mean) | 90% interval |
|---|---|---|---|
| 2014-H1 | Tottenham Hotspur | -0.25 | -0.54 to +0.05 |
| 2014-H2 | Tottenham Hotspur | -0.21 | -0.48 to +0.08 |
| 2015-H1 | Tottenham Hotspur | +0.10 | -0.19 to +0.37 |
| 2015-H2 | Tottenham Hotspur | +0.32 | +0.04 to +0.60 |
| 2016-H1 | Tottenham Hotspur | +0.35 | +0.07 to +0.63 |
| 2016-H2 | Tottenham Hotspur | +0.44 | +0.16 to +0.73 |
| 2017-H1 | Tottenham Hotspur | +0.45 | +0.19 to +0.72 |
| 2017-H2 | Tottenham Hotspur | +0.36 | +0.09 to +0.64 |
| 2018-H1 | Tottenham Hotspur | +0.20 | -0.08 to +0.48 |
| 2018-H2 | Tottenham Hotspur | -0.01 | -0.29 to +0.28 |
| 2019-H1 | Tottenham Hotspur | -0.17 | -0.48 to +0.14 |
| 2020-H2 | Paris Saint-Germain | -0.29 | -0.57 to +0.00 |
| 2021-H1 | Paris Saint-Germain | -0.19 | -0.48 to +0.09 |
| 2021-H2 | Paris Saint-Germain | -0.03 | -0.31 to +0.25 |
| 2023-H1 | Chelsea FC | -0.04 | -0.32 to +0.23 |
| 2023-H2 | Chelsea FC | -0.01 | -0.28 to +0.26 |
| 2024-H1 | United States | +0.01 | -0.32 to +0.33 |
| 2024-H2 | United States | -0.03 | -0.36 to +0.34 |
| 2025-H1 | United States | +0.02 | -0.33 to +0.37 |
| 2025-H2 | United States | +0.02 | -0.35 to +0.37 |
| 2026-H1 | United States | +0.03 | -0.34 to +0.40 |

### Spell contributions and the USA spell

| fit | mu | theta at 2026-11-18 | divergences | max R-hat |
|---|---|---|---|---|
| base | +0.00 (90% -0.10 to +0.10) | +0.03 (90% -0.34 to +0.40) | 78 | 1.037 |
| no_usa | +0.00 (90% -0.10 to +0.10) | -0.01 (90% -0.42 to +0.43) | 84 | 1.015 |
| drop_spurs | -0.01 (90% -0.12 to +0.08) | +0.02 (90% -0.37 to +0.39) | 76 | 1.010 |
| drop_psg | +0.01 (90% -0.07 to +0.11) | +0.03 (90% -0.36 to +0.40) | 100 | 1.040 |
| drop_chelsea | +0.00 (90% -0.08 to +0.11) | +0.03 (90% -0.34 to +0.37) | 29 | 1.023 |

### Carrick and United

- Carrick mu: -0.01 (90% -0.13 to +0.10); theta at 2026-11-18: -0.04 (90% -0.39 to +0.31).
- United club strength relative to league average: 2023-24 +0.32 (90% +0.18 to +0.45); 2024-25 +0.24 (90% +0.11 to +0.37); 2025-26 +0.21 (90% +0.07 to +0.34).

### Shared parameters

- Drift: gamma +0.85 (90% +0.65 to +1.11); half-life +0.8 (90% +0.6 to +1.1) years; tau +0.25 (90% +0.24 to +0.27); sigma_mu +0.06 (90% +0.01 to +0.12).
- Tenure (vs year 3+): year 1 -0.03 (90% -0.07 to +0.01); year 2 -0.01 (90% -0.05 to +0.02).
- Recent luck beta: +0.016 (90% -0.005 to +0.037).
- Squad value: within-club +0.15 (90% +0.11 to +0.19); between clubs +0.48 (90% +0.45 to +0.52) per unit log value.
- Home advantage (global mean) +0.29 (90% +0.27 to +0.31); match noise sigma +0.98 (90% +0.98 to +0.99).
- International scale lambda_int: +0.26 (90% -0.35 to +0.93) (only Pochettino's USA matches; mostly prior).

League offsets: not estimated: they cancel exactly in a within-league xG difference.

<!-- RESULTS:END -->

## Post-freeze: calibrating FPL (Opta) xG against Understat (added 2026-12-04)

Figures from `docs/data/xg_calibration.json` (run 2026-12-04; `python -m pochettino_fit.xg_checks --calibrate`).
On the 289 Premier League matches of 2025-26 that both Understat and FPL cover (578 team-matches, penalties
included), ordinary least squares gives FPL xG = 0.14 + 0.84 × Understat xG (90% interval for the slope 0.81 to
0.86; 0.81 to 0.87 when whole matches are resampled). FPL's xG is Opta's, the same provider as FotMob and
football-data (correlations above 0.99 in 2026-27).

How to read the slope: both sources measure the same chances with noise, so the least-squares slope of one on the
other is pulled towards zero. 0.84 is a lower bound; the reverse regression gives the other bound, 0.99. The
cleaner summary is that FPL's spread is 0.91 times Understat's and its mean is lower (1.40 against 1.52 per
team-match, about 7%). In plain terms, Opta rates the average team-match a little lower than Understat and
separates good and poor attacking performances slightly less. This is the difference in spread the 2026-11-20
deviation note warned about: a strength estimated on Opta xG looks a little less extreme than the same strength on
Understat xG. The calibrated sensitivity run maps FPL values onto Understat's scale by matching mean and spread.
The per-match scatter plot stays local, because it shows third-party values.


## Post-freeze: the betting market as a benchmark (added 2026-12-04)

Code: `market.py` (tracker benchmark and market-implied points) and `odds_backtest.py` (back-test). Odds come from
the football-data.co.uk season files: market-average closing 1X2 odds (AvgC) for 2026-27, since Pinnacle left
those files in July 2025, and Pinnacle closing odds (PSC) for the back-test seasons, the only closing odds in
all of them (market-average closing, from 2019-20, as a check). The bookmaker margin is removed by Shin's
method since 2026-12-16 (proportional, a choice made by hand, before that); the method was chosen by data, see
"Post-freeze: fair scoring" below. Proportional removal (each 1/odds divided by their sum) is reported beside
it as a check. No odds and no per-match market probabilities are published, only average scores and totals.

**Scores.** For each match, with p the forecast's chances of win, draw and loss and y the outcome: Brier score
= sum over the three outcomes of (p − 1[outcome])², from 0 (perfect) to 2; log score = −log p(outcome). Lower is
better for both. Since 2026-12-16 also the ranked probability score (see "Post-freeze: fair scoring"). The
tracker compares the frozen forecast's chances for each United match since the freeze with the market's: which
scored better, match by match, and average scores over whole blocks of matches (after 8, then every 5). Averages
that moved after every match would give away each match's market chances, so since 2027-01-02 they do not.

**Market-implied points.** Each match's margin-free chances are turned into the two Poisson goal rates that
reproduce them; a log-linear attack/defence model (log rate = c + home + attack − opponent's defence) is fitted
to those rates by weighted least squares, with the forecast's recency weights (half-life 180 days, matches from
1 July 2025). United's remaining fixtures are then played out exactly from the fitted rates, plus the points
already won. Two snapshots: odds before the freeze (comparable with the frozen forecast, but not yet pricing
his arrival: United played no league match between his appointment and the freeze) and the latest odds. The
market range covers match outcomes only, so it is narrower than the frozen range, which also carries the
model's parameter uncertainty.

**Back-test** (`docs/data/odds_backtest.json`, rerun 2026-12-16 with Shin's method; `python -m pochettino_fit.odds_backtest`). Same
482 appointments, data cut and random draws as the points back-test (section 8, item 2). For every remaining
league match of the club, the model's chances come from the same simulated goals (the forecast's own choice: no
shock, no goal calibration); the market's from closing odds on the same match. Results, model against market,
with 90% intervals for the difference from resampling whole appointments:

| Odds | Matches | Log score, model | Log score, market | Difference | Brier, model | Brier, market | Difference |
|---|---|---|---|---|---|---|---|
| Pinnacle closing | 9,742 (482 appointments) | 0.991 | 0.965 | +0.026 (+0.021 to +0.030) | 0.590 | 0.573 | +0.017 (+0.015 to +0.020) |
| Market-average closing (2019-20 on) | 5,749 (286 appointments) | 0.996 | 0.969 | +0.027 (+0.021 to +0.033) | 0.594 | 0.576 | +0.018 (+0.014 to +0.022) |

Closing odds are clearly more accurate than the model on these matches. The comparison is not like for like,
and it favours the market: the model forecasts every remaining match from the day of the appointment, weeks or
months ahead, from xG alone; closing odds are set just before each kick-off and know the latest results,
injuries and line-ups. The same holds for the tracker, where the frozen forecast of 20 November meets closing
odds. The back-test says the market is the stronger benchmark; it does not say the model is useless.

**Dixon-Coles correction, tested and not kept** (`docs/data/dixon_coles.json`, run 2026-12-04;
`python -m pochettino_fit.dixon_coles`). Dixon and Coles multiply the 0-0, 1-0, 0-1 and 1-1 cells of the
independent Poisson score grid by 1 − λμρ, 1 + μρ, 1 + λρ and 1 − ρ. At each of the 482 back-test
appointments, ρ was estimated by weighted maximum likelihood on the league's matches before the cut (median
-0.057; 10% to 90% of appointments -0.147 to +0.024), and each remaining match's chances were computed
exactly with and without it. On 9,743 matches the correction made the log score slightly worse:
0.9907 against 0.9897 (difference +0.0010, 90% +0.0003 to +0.0018); Brier
+0.0005 (+0.0001 to +0.0010). Draws happened in 24.3% of these matches; plain Poisson gave
them 23.4% on average and the correction 24.6%, so it overshoots. By the rule in section 8 (keep a
component only if it helps) it is not used.

## Post-freeze: fair scoring (added 2026-12-16)

Code: `scoring.py` (`python -m pochettino_fit.scoring`, and `--choose-margin`). Output: `docs/data/scoring.json`
and `docs/data/margin_choice.json`.

**Three scores.** With p the chances of the three ordered outcomes (home win, draw, away win; or United's win,
draw, loss) and o the outcome as a 0/1 vector: Brier = Σ (p − o)², from 0 to 2; log score = −log p(outcome);
ranked probability score RPS = ½ Σ over the first two outcomes of (cumulative p − cumulative o)², from 0 to 1.
Only RPS sees the order of the outcomes: a home-win forecast loses less to a draw than to an away win. Lower is
better for all three.

**Choice of margin method.** Proportional, power and Shin's method (a share z of insider money, solved per
match; p_i = (√(z² + 4(1 − z) q_i²/S) − z) / (2(1 − z)), with q_i = 1/odds and S = Σ q_i) were scored on
market-average closing odds in the big five leagues, 2019-20 to 2025-26: every season before 2026-27 whose files
carry those odds. No 2026-27 match was used. The rule, set before the run: the lowest mean log score wins. One
match whose average odds summed to less than one (a data error) was left out, so 12,458 matches remain. Mean log
score: Shin 0.97024, power 0.97024, proportional 0.97057. Shin wins the rule, but it ties with power (Shin's
advantage is 0.0000005; 90% paired bootstrap interval for power minus Shin −0.00014 to +0.00015). Proportional
is worse by 0.00033 (0.00003 to 0.00061). By league the ranking is not stable: in the Premier League alone,
proportional was best (0.96388, against 0.96393 for Shin). As a check, on Pinnacle closing odds 2014-15 to
2024-25 (19,835 matches), power and Shin tie again (0.96385) and proportional is worse (0.96397). The gains are
tiny next to the gap between model and market (0.026).

**Two contests, labelled.** "Frozen model vs market with later information": the forecast frozen on 2026-11-20
against closing odds, which know injuries, line-ups and form the model never saw. This is not a fair contest,
and it is kept as published. Model minus market gets a 90% paired t interval over matches (a bootstrap until
2027-01-02; at 8 matches its 90% interval covers only 81 to 82%). "Live model refitted weekly vs closing odds" is the fair contest. The live season
simulation exists since 2027-01-02; scoring it round by round is not built yet.

**Style metrics cleared by chance.** `fit.json` now carries `chance_baseline`: of 12 predicted style changes, 2
have an 80% interval that excludes zero, and about 0.5 would if neither manager had any effect. The first version
(2026-12-16) said 12 × 0.2 = 2.4. That holds for unshrunken estimates; here partial pooling pulls each estimate
towards zero by B = 1 − posterior variance / sigma_theta², so under no effect the posterior mean varies with
variance B × posterior variance and the chance per metric is 2Φ(−1.28 / √B), 1% to 11%. A full Gaussian
re-analysis of the real design gives 0.50 against 0.48 from the formula. Two or more would turn up about 8% of
the time if the metrics were independent; they are correlated, so the true figure is likely higher. Suggestive,
not proof. No refit; the intervals are unchanged.

**Back-test calibration.** `backtest.json` already holds the PIT histogram of final points at the 482
appointments (randomised PIT for a discrete forecast). The page now shows it for the chosen model, with the
coverage gap: the 80% bands held the outcome in 76% of appointments, so they are somewhat too narrow. Both tails
are heavier than they should be.

## Post-freeze: live season simulation (added 2027-01-02)

Code: `ratings.py` (ratings), `live.py` (simulation), `walkforward.py` (test). New code; the frozen forecast does
not use it. **It is mostly a market-based model**: the ratings come from past closing odds, not expected goals.

**Ratings.** Each past match's closing odds (win/draw/loss with the margin removed by Shin's method, and over/under
2.5 goals) are turned into the two goal rates that reproduce them, under Poisson goals with one pooled Dixon-Coles
value rho = -0.09. Then log rate = c + home + attack(team) − defence(opponent) + squad value and promoted-team
terms for both sides, fitted by least squares with recency weights (half-life 60 days) and a light
ridge (0.01 matches' worth of weight) on attack and defence, from 1 July of the previous season.

**Simulation.** 10,000 seasons from the real table. In each, every team's attack and defence get their own normal
error of sd 0.15 on the log goal rate, kept for the rest of that season, so ranges include doubt about strengths.
Ties: goal difference, goals scored, then at random (the league's head-to-head rules are not modelled). Injuries,
transfers, manager changes and fixture dates are not modelled. One dated file per run with new results
(`docs/data/live/`), never overwritten.

**How the settings were chosen** (`docs/data/live_backtest.json`). The big five leagues were replayed block by block
(Friday to Monday, Tuesday to Thursday), every match forecast from earlier data only. On the tuning seasons
(2015-16 to 2019-20), for each half-life the ridge, rho and covariates with the lowest log score for the next block
were kept; then the half-life and the strength sd with the lowest CRPS of final points, because final points are
what the simulation is for. CRPS by half-life: 15 days 3.936, 30 days 3.927, 60 days 3.915, 90 days 3.928, 180 days 3.948. The differences are
small. For the next match alone, 15 or 30 days would be slightly better.

**Results on the test seasons** (2020-21 to 2025-26). Log score minus closing odds, 90% interval, both teams with at
least six matches in the window; lower is better and zero would match the market:

| Forecast, refitted before every block | Big five (10,290 matches) | Premier League (2,188) |
|---|---|---|
| The frozen forecast's method (npxG, 180 days) | +0.0200 (+0.0170 to +0.0229) | +0.0154 (+0.0088 to +0.0222) |
| Ratings from past odds, 180 days | +0.0131 (+0.0106 to +0.0155) | +0.0178 (+0.0125 to +0.0233) |
| **Live simulation's ratings** | +0.0092 (+0.0071 to +0.0113) | +0.0113 (+0.0068 to +0.0159) |

So it is still behind closing odds, which know line-ups and late news. 80% ranges for final points held
81% of outcomes over the five leagues, but only 73% in the Premier League
(600 team-seasons and dates, which overlap): the live ranges are probably somewhat too narrow. A larger sd
for the Premier League alone was not adopted, because only the test seasons suggest it.

**Blending with expected goals.** Checked separately before building: given same-match closing odds, the npxG
model's weight in a logarithmic pool was not credibly above zero, and beside ratings from past odds it was about
0.03 for the next match and 0.2 at 16 weeks, with small gains. It is therefore left out of this version.

## Post-freeze: uncertainty corrections (added 2027-01-02)

- **His effect.** Each tracked match gives effect + error of the frozen baseline + match noise. The baseline error
  is shared between matches (sd 0.27 to 0.39 per fixture, correlation about 0.5), so it does not average out. The
  tracker now uses the joint normal update with that covariance (`docs/data/baseline_error.json`, from an exact
  re-run of the frozen forecast). The frozen file's detectability figures take the baseline as exact and stay as
  published.
- **Coverage.** Points are whole numbers and often land on an interval's end. Counting ends as inside makes an
  "80%" interval hold more than 80% of the forecast's own probability. `fair_coverage80` shares the probability of
  the actual value between inside and outside. Both versions are in `backtest.json`.
- **Known and not fixed in the frozen forecast.** Its strength covariance treats recency weights as precision
  weights; the correct standard errors are about 1.16 times as large, which would widen its 80% range from 39-61 to
  38-61. The frozen numbers stay.

## Post-freeze: weekly scoring of the live model (added 2027-01-02)

Code: `live.py` (pre-match `fixtures` in each new dated file), `scoring.py` (`fair_contest` in
`docs/data/scoring.json`). Each new dated live file stores the live model's analytic home, draw and away chances
for every remaining Premier League fixture from the fitted goal rates and pooled `rho = -0.09` (matching
`walkforward.py`, without the season-long `strength_sd`). `2027-01-02.json` is left untouched, so live scoring
starts with the next dated file.

Each completed Premier League match with valid closing odds is paired with the latest forecast file dated strictly
before match day (and with `data_through` strictly before match day), sorted deterministically by date, home team
and away team, and scored against Shin de-margined closing odds on Brier, log and ranked probability scores.
Published averages, differences (live model minus market) and 90% paired t intervals over matches update only in
complete blocks of 10 matches, rounded to three decimals, with no per-match market figures published. The paired t
interval treats matches as independent (see `docs/deviations.md`).
