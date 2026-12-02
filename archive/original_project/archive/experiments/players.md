# Player and starting-XI features

Code: `panna/exp_players.py`. Best feature table: `~/.cache/pannadata/processed/exp/players_features.parquet`
(indexed by match_id, 7 float columns). Every number below comes from `panna.exp_eval.score_features`: gradient
boosting, trained on 2017-2023, validated on 2024. The reference model with the current 85 features scores
**1.00246** on validation. Gains are Δ log loss (negative is better) with 95% paired-bootstrap CIs.

## Methods and sources
- **Player ratings plus team ratings.** Arntzen & Hvattum (2021) combined Elo with plus-minus player ratings and got
  significantly better forecasts than either one alone
  ([Statistical Modelling 21(5)](https://statmod.org/smij/Vol21/Iss5/Arntzen/Abstract.html)).
- **Offensive/defensive plus-minus.** Hvattum (2020) splits each player's rating into an attacking and a defending
  part, with two observations per match
  ([Offensive and defensive plus-minus player ratings for soccer](https://himolde.brage.unit.no/himolde-xmlui/bitstream/11250/3031900/1/Hvattum.%2b2020.%2bOffensive%2band%2bdefensive%2bplus-minus%2bplayer%2bratings%2bfor%2bsoccer%2b%2528AS%2529.pdf)).
  Kharrat, McHale & Peña add an xG-based plus-minus with ridge regularisation, time-decay weights and league
  effects. They feed the mean XI rating into an ordered probit and get a Brier score comparable to the bookmakers'
  ([arXiv 1706.04943](https://arxiv.org/abs/1706.04943)).
- **Informative priors instead of shrinking to zero.** Matano et al. centre the RAPM prior on FIFA-game ratings
  ([arXiv 1810.08032](https://arxiv.org/pdf/1810.08032.pdf)). Sæbø & Hvattum's plus-minus ratings explain a large
  share of transfer fees. Both suggest that market value is a sensible prior.
- **Action values (VAEP).** VAEP values on-ball actions ([Decroos et al., KDD 2019](https://arxiv.org/abs/1802.07127)),
  but I found no published test of VAEP or xT player values as match-outcome predictors.
- **Missing key players.** I found no peer-reviewed estimate of how much a missing key player changes win
  probability. Betting-site figures are unsourced, so I tested this myself (the `absent` group below).

### What was built (all inputs strictly before the match date; only the XI comes from the match itself)
1. **rapm: monthly offensive/defensive RAPM with a market-value prior.**
   - **Data.** Refitted on the 1st of every month on the previous 4 years of matches. Weights decay with a half-life
     of 1 year.
   - **Model.** Two rows per match: the xG a side creates = its players' offence + the opponents' players' defence.
     Each player enters with minutes/90. The model also has a home column and competition effects.
   - **Prior.** Each player's rating is γ·(log market value − 14) plus a ridge-shrunk personal deviation (alpha 30).
     Players with no known value get a separate "unknown value" coefficient. γ and these coefficients are fitted
     almost unpenalised in the same ridge model (their columns are scaled ×30). As a result, new players and
     promoted squads get a value-based rating instead of 0, and the ratings move within the season.
   - **Drift fix.** Target xG is multiplied by the league's goals/xG ratio over the previous 365 days. This removes
     the upward xG drift.
   - **Fitted values.** γ_off ≈ 0.027 and γ_def ≈ −0.019 xG per 90 per log-unit of value. Home advantage is about
     0.28 xG.
   - **Features.** XI offence and defence sums per side, and the implied expected xG of each side: their difference
     and their total.
2. **prod: player production and goalkeeping.**
   - Per-player non-penalty xG per 90 (drift-normalised, decay half-life 1 year), shrunk towards a positional mean
     with a prior weight of 5 matches, then summed over the XI.
   - Goalkeeper shot-stopping: goals conceded minus expected goals on target faced. "Expected goals on target" is
     the on-target conversion probability from xG, fitted on shots up to 2023. Decay half-life is 2 years, with
     shrinkage.
3. **absent: missing regulars.**
   - "Usual starters" are a team's top 11 by decayed minutes over its last 10 matches.
   - For the usual starters missing from today's XI: how many, their share of usual minutes, their summed RAPM
     ratings and log values, and whether the usual goalkeeper is missing.
   - Today's XI rating minus the usual XI's rating, both scored with today's ratings.
4. **exp: age and experience.** XI mean age, log career league appearances, log appearances for the current club,
   and recent minutes load.

## Validation (2024), reference 1.00246

| feature set | n | val log loss | Δ [95% CI] |
|---|---|---|---|
| rapm (all 15 cols) | 15 | 0.99908 | −0.00338 [−0.00492, −0.00199] |
| **rapm core (chosen)** | 7 | **0.99906** | **−0.00340 [−0.00491, −0.00198]** |
| rapm, only expected xG diff + total | 2 | 0.99996 | −0.00250 [−0.00385, −0.00114] |
| rapm core, old frozen ratings dropped from base | 7 | 0.99911 (ref 1.00279) | −0.00368 [−0.00514, −0.00216] |
| prod (npxG/90, GK) | 10 | 1.00181 | −0.00065 [−0.00172, +0.00047] |
| absent regulars | 17 | 1.00170 | −0.00075 [−0.00182, +0.00031] |
| exp (age, experience, load) | 12 | 1.00257 | +0.00011 [−0.00107, +0.00135] |
| core + GK | 10 | 0.99901 | −0.00345 [−0.00500, −0.00201] |
| core + prod | 11 | 0.99939 | −0.00307 |
| core + absent | 14 | 1.00001 | −0.00245 |
| core + prod + absent | 18 | 0.99923 | −0.00323 |
| everything | 54 | 0.99921 | −0.00324 [−0.00513, −0.00137] |
| ablation: core without value prior | 7 | 1.00799 | +0.00554 (worse) |
| ablation: half-life 2 y, alpha 60 | 7 | 0.99993 | −0.00253 |

## Final test (2025, run once, chosen set = rapm core)
Reference 1.00807 → **1.00653, gain −0.00154 [−0.00305, −0.00005]**. The gain is smaller than on validation, but
the CI still excludes 0. Bookmakers score about 1.0005 on 2025.

## Columns to use
`rapm_xg_diff, rapm_xg_total, rp_net_diff, home_rp_off, home_rp_def, away_rp_off, away_rp_def`
(`*_def` is a defensive rating where higher means the side concedes more xG). These can replace the old frozen
`xi_rating` columns without loss.

## Honest notes
- **Only RAPM was clearly useful.** The improvement comes from the monthly, value-prior offence/defence RAPM.
  - Production (npxG/90), goalkeeper quality, absent regulars and age/experience each gave ≤ 0.0008 with CIs
    covering 0.
  - None of them added anything on top of the RAPM core: core + GK at 0.99901 is within noise of core alone, so I
    kept the simpler set.
  - The base model already has `regulars`, `value_vs_usual` and `rating_vs_usual`, which probably explains why the
    absent-player group added little.
- **No-prior ablation is not trustworthy as a measurement.** Without the value prior, the same monthly RAPM
  *hurt* (+0.0055). Part of this is probably numerical: with every value marked "unknown", the unknown-value
  columns equal minutes played and are collinear with the intercept. I did not investigate further. I still read
  it as "the value prior matters", because otherwise new players default to 0.
- **Not tried, because of a compute cap after the shared machine overloaded:**
  - per-player key passes or xA (no assister id in the shot table)
  - VAEP/xT player values
  - positional balance beyond the existing counts
  - substitute/bench strength
  - a seasonal-refit-only ablation to separate the effect of monthly refitting from the prior
  - tuning alpha or the window more broadly

## Regenerate
```
cd football_scouting
OMP_NUM_THREADS=1 python3 -m panna.exp_players build     # ~4 min; caches shots_xg.parquet and _players_rapm.parquet in EXP
OMP_NUM_THREADS=1 python3 -m panna.exp_players score     # per-group validation scores
OMP_NUM_THREADS=1 python3 -m panna.exp_players ablation  # validation only
OMP_NUM_THREADS=1 python3 -m panna.exp_players final     # writes players_features.parquet + one test run
```
Delete `~/.cache/pannadata/processed/exp/_players_rapm.parquet` to refit the RAPM.
`shots_xg.parquet` holds per-shot xG from `panna.matches.xg_model` (fitted on shots up to 2023), with type_id and
blocked added.
