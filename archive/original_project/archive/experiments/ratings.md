# Experiment track: team-strength rating systems

Code: `panna/exp_ratings.py`. Features: `~/.cache/pannadata/processed/exp/ratings_features.parquet`
(102,020 matches, indexed by match_id, 18 numeric columns, no missing values).
Regenerate: `python -m panna.exp_ratings` (about 10 s). Re-run the tuning grids: `python -m panna.exp_ratings tune`.

## Literature (short list)
- **pi-ratings**: Constantinou & Fenton (2013), JQAS 9(1):37-50, doi:10.1515/jqas-2012-0036. Each team has a home rating and an away rating, updated by the log-damped goal-difference error. Learning rates are λ (same venue) and γ (cross venue). The R package `piratings` defaults to λ=0.035, γ=0.7.
- **Dixon & Coles (1997)**: a Poisson attack/defence model with time-decay weights w=exp(-ξt). Typical ξ is about 0.001-0.003 per day (half-life around one year). See also Ley, Van de Wiele & Van Eetvelde (2019, arXiv:1705.09575): a time-weighted bivariate Poisson works best among the ML ranking methods.
- **GAP ratings**: Wheatcroft (2020, JSA; arXiv:2001.09097). Online attacking and defensive ratings fed by match statistics such as shots instead of goals, which predict better than goals alone. This motivated the xG-fed online Poisson model below.
- **Elo + ordered logit**: Hvattum & Arntzen (2010), IJF 26(3):460-470. A goal-margin-dependent K, with the Elo difference as the covariate. This is already in the base features (`elo_diff`, `elo2_diff`, `xelo_diff`).
- **Elo-Davidson / κ-Elo**: Szczecinski & Djebbi (2020), JQAS 16(3). Standard Elo implicitly assumes 50% draws, and a Davidson draw model fixes this.
- **Glicko / Kalman-style ratings**: Glickman (1999). Each rating carries a variance that grows with inactivity. We implemented a Gaussian state-space version.
- **Berrar ratings / recency features**: Berrar, Lopes & Dubitzky (2019), Machine Learning 108:97-126. Rating features beat recency (form) features in the 2017 Soccer Prediction Challenge.

## Methods implemented
All methods share four rules:
- Processing is one calendar day at a time. Every pre-match value for a day is recorded before any result from that day is used, so same-day matches never leak, including through league-level parameters.
- xG is normalised by the league's goals/xG ratio over the previous 365 days, strictly before the match date. The ratio falls from 1.15 in 2016 to 0.92 in 2025, which removes the Opta drift.
- The "blended" target is w·goals + (1-w)·normalised xG. Where xG is missing (35% of 2016-18 matches), goals are used.
- A team that is new to a league starts at the league's entrant prior: the mean rating of earlier entrants after their 15th match there. Optional regression toward the league mean between seasons.

| name | method | tuned hyper-parameters (grid; fit 2017-21, score 2022-23 with a rating-only logistic model) |
|---|---|---|
| `pi_g_*` | pi-ratings on goals | λ=0.035, γ=0.9, no season regression |
| `pi_x_*` | pi-ratings on blend 0.3·goals + 0.7·xG | λ=0.06, γ=0.7, no season regression |
| `pois_*` | online Poisson attack/defence (GAP / dynamic Maher), with league mean and home advantage learnt online | lr=0.025, league lr=0.002, blend w=0.3, no regression |
| `kal_*` | Kalman/Glicko-style margin rating with per-team SD | σ²=2, q=0.0002/day, +0.03 at season start, blend w=0.3, regression 0.2 |

The rating-only tuning criterion (log loss on 2022-23) shows the ratings themselves are stronger than the existing Elos:
- elo2 + xelo: 1.0014
- pi_g: 1.0021
- pi_x: 0.9970
- pois: 0.9976
- kal: 0.9978

Across all three methods, an xG weight of about 0.7 was clearly best: 0.3 goals beat both 0.0 and 1.0 goals.

## Validation (2024) — reference model 1.00246; gain = with − ref (negative is better), 95% bootstrap CI
| feature set | val log loss | gain [lo, hi] |
|---|---|---|
| pi_x (3 cols) | 1.00100 | -0.00146 [-0.00274, -0.00026] |
| pi_g (3) | 1.00246 | +0.00001 [-0.00103, 0.00104] |
| pois (8) | 1.00207 | -0.00039 [-0.00190, 0.00105] |
| pois 1X2 probs only (3) | 1.00170 | -0.00076 [-0.00207, 0.00056] |
| kal (4) | 1.00175 | -0.00070 [-0.00193, 0.00058] |
| pi_x + kal (7) | 1.00132 | -0.00114 [-0.00245, 0.00018] |
| compact5 (pi_x_exp_gd, pois_sup, pois_pD, kal_exp_margin, kal_sd) | 1.00140 | -0.00105 [-0.00242, 0.00038] |
| all 18 | 1.00192 | -0.00054 [-0.00211, 0.00099] |
| **pi_x + pi_g (6)** | **1.00082** | **-0.00164 [-0.00295, -0.00035]** |

## Final test (2025, run once, on pi_x + pi_g)
Reference 1.00807, with ratings 1.00823: **gain +0.00016 [-0.00101, +0.00133], no improvement.**

## Conclusions
- The validation gain did not hold on 2025. The chosen set was the best of 9 validation comparisons, so some selection optimism was expected, and all the differences are about 0.001, which is the same size as the bootstrap noise.
- The base model already has three Elos plus rolling and EWMA xG form, so a new team-strength summary adds little that the gradient-boosting model cannot already reconstruct.
- **Recommendation**: do not add these columns to the main model as a proven improvement. If one set is used, use `pi_x_home, pi_x_away, pi_x_exp_gd`. It is the only single method whose validation CI excluded zero, and it is a strong standalone rating (better than the existing Elo in the rating-only test). It could also replace `elo2_diff`/`xelo_diff` in a leaner model (not tested).
- Goal-only pi-ratings (`pi_g`) add nothing.

## Not tried (CPU / time budget after the machine overloaded)
- The batch weekly Dixon-Coles refit (`dixon_coles_weekly`, implemented in the module but not run or scored; `build_all(with_dc=True)`).
- Elo-Davidson draw modelling.
- Per-league tuned K.
- Rating features as replacements rather than additions (dropping the base Elos).
- Multiple GB seeds to reduce noise.

## Sources
- https://www.degruyterbrill.com/document/doi/10.1515/jqas-2012-0036/html ; https://cran.r-project.org/web/packages/piratings/vignettes/README.html
- https://link.springer.com/article/10.1007/s10994-018-5747-8
- https://econpapers.repec.org/RePEc:eee:intfor:v:26:y::i:3:p:460-470
- https://arxiv.org/pdf/1705.09575 ; https://rdrr.io/github/opisthokonta/goalmodel/man/weights_dc.html
- https://ar5iv.arxiv.org/html/2001.09097 (Wheatcroft)
- https://econpapers.repec.org/RePEc:bpj:jqsprt:v:16:y:2020:i:3:p:211-220:n:5 (Elo-Davidson)
