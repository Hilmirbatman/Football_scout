# Learning-algorithm experiments for the 1X2 model

Code: `panna/exp_models.py`. Split: train 2017-2023, validate 2024, test 2025. Every choice was made on 2017-2023
or on 2024. 2025 was scored once, for the final pipeline only. Metric: multiclass log loss (lower is better).

## Final result (2025 test, scored once)

| pipeline | 2024 val | 2025 test | test − reference [95% CI] |
|---|---|---|---|
| reference: `gb()` HistGB, 85 features, refit on 2017-2024 | 1.00246 | 1.00807 | – |
| **final stack (below)** | **0.99875** (out-of-fold inside 2024) | **1.00529** | **−0.00278 [−0.00426, −0.00127]** |
| member: LightGBM tuned, drift-normalised xG + league rates | 1.00036 | 1.00615 | −0.00192 [−0.00312, −0.00064] |
| member: multinomial logistic regression, all 85 features | 1.00049 | 1.00609 | −0.00198 [−0.00394, −0.00001] |
| member: Poisson / Dixon-Coles scoreline model (1X2) | 1.00190 | 1.00732 | −0.00075 [−0.00253, +0.00108] |
| (bookmakers, 2025 matches they cover) | | ~1.0005 | |

The CI is a paired bootstrap over 2025 matches (2000 resamples). RPS on 2025 is 0.20579 for the final stack and
0.20647 for the reference. The gap to the bookmakers falls from about 0.0076 to about 0.0048 log loss. This is
a rough comparison, because the bookmaker figure covers only the matches with odds.

**Final pipeline**
1. **Drift-normalised xG features.** Each of the 17 xG-based form features (rolling, EWM, last-30 and home/away
   xG for and against, plus `ew_xg_diff`) is multiplied by the league's goals/xG ratio over the previous 365
   days, strictly before match day (`lg_ratio_365`, from `panna.goals_model.league_rates`). The normalised
   columns replace the raw ones, and `lg_goals_365`, `lg_xg_365` and `lg_ratio_365` are added. After
   normalisation the season mean of `home_ew_xf` is flat at ~1.38 from 2017 to 2025. The raw value climbs from
   1.25 to 1.50.
2. **LightGBM.** Hyper-parameters come from Optuna (TPE, 40 trials) on an inner split: fit on 2017-2022,
   early-stop and score on 2023. Result: num_leaves 12, min_child_samples 115, colsample 0.65, subsample 0.58,
   lambda 6.2, min_split_gain 0.34, max_bin 63, lr 0.03, and 271 trees (the inner best iteration ×1.15).
3. **Multinomial logistic regression** (C=0.05) on all 85 features. Inputs are median-imputed and standardised,
   with missing-value indicators.
4. **Poisson / Dixon-Coles scoreline model** from `panna.goals_model.expected_goals`, with w_goals=0.5 and
   rho=−0.05 as that module chose them on 2024.
5. **Stacker.** A multinomial logistic regression (C=0.1) on the 9 log-probabilities of the three members. This
   is a learned log-linear blend plus Dirichlet-style calibration. It is fitted on the members' 2024
   predictions, where each member was trained on 2017-2023. For 2025 the members are refitted on 2017-2024 and
   the stacker trained on 2024 is applied to them.

## Validation results (2024, models fit on 2017-2023)

Single models:

| model | val LL |
|---|---|
| HistGB reference `gb()` [85 base] | 1.00246 |
| HistGB [base + league rates] | 1.00303 |
| HistGB [drift-normalised xG + league rates] | 1.00221 |
| HistGB [base + normalised + league rates] | 1.00247 |
| LightGBM default params [base] | 1.00338 |
| LightGBM Optuna-tuned [base] | 1.00078 |
| **LightGBM tuned [drift-normalised + league rates]** | **1.00036** |
| LightGBM tuned [base], 3-seed bag | 1.00040 |
| LightGBM tuned [base], time-decay weights, half-life 2 y | 1.00088 |
| LightGBM tuned [base], time-decay weights, half-life 5 y | 1.00087 |
| LightGBM tuned [base], 56 features with permutation importance > 0 (inner 2023) | 1.00110 |
| multinomial LR [all 85] | 1.00049 |
| multinomial LR [14 key features] | 1.00167 |
| ordinal (proportional-odds) logit [14 key features] | 1.00080 |
| Poisson-DC scoreline model 1X2 | 1.00190 |

Calibration and ensembles. Each is fitted inside 2024 and scored with 10-fold cross-validation grouped by
calendar week, so these numbers are out-of-fold. `gbm` = LightGBM tuned [norm+lg].

| method | val LL |
|---|---|
| temperature scaling [gbm] / Dirichlet calibration [gbm] | 1.00038 / 1.00050 |
| temperature [HistGB ref] / Dirichlet [HistGB ref] | 1.00236 / 1.00212 |
| 50/50 blend gbm + Poisson, no fitting (geometric / linear) | 0.99986 / 0.99986 |
| geometric blend / linear blend / LR stack, gbm + Poisson | 0.99982 / 0.99985 / 1.00018 |
| geometric / linear / LR stack, gbm + ordinal | 0.99957 / 0.99956 / 0.99970 |
| geometric / linear / LR stack, gbm + Poisson + ordinal | 0.99943 / 0.99943 / 0.99969 |
| geometric / linear / LR stack, gbm + Poisson + multinomial LR | 0.99905 / 0.99904 / **0.99875** |
| LR stack, gbm + Poisson + multinomial LR + ordinal | 0.99876 |
| LR stack, gbm + multinomial LR | 0.99887 |

**Findings**
- **The tuning is the biggest single-model gain.** Optuna LightGBM beats the reference by about 0.0017 on
  validation. It uses more regularisation than the reference: subsampling, min_split_gain and a high lambda.
- **Drift normalisation helps consistently.** It improves HistGB by 0.0002 and tuned LightGBM by 0.0004.
  Adding the raw league rates alone does not help.
- **Linear models are competitive.** On these rating-type features, logistic and ordinal models are about as
  good as boosting, which matches the Goddard (2005) and Hubáček et al. findings. Their errors differ from the
  trees' errors, so they add the most in a blend.
- **Stacking diverse members gives the largest gain,** about 0.0016 over the best single model on validation.
  The 2025 test result agrees.
- **Several ideas did not help.** Time-decay sample weights (in the spirit of Dixon-Coles 1997) slightly hurt.
  Pruning features by permutation importance hurt. Temperature and Dirichlet calibration of the tuned LightGBM
  change nothing, because it is already calibrated. They help the HistGB reference a little.

## Sources
- Berrar, Lopes & Dubitzky (2019), "Incorporating domain knowledge in machine learning for soccer outcome
  prediction", *Machine Learning* 108, on the 2017 Soccer Prediction Challenge:
  https://link.springer.com/article/10.1007/s10994-018-5747-8
- Hubáček, Šourek & Železný (2019), the challenge winner (gradient-boosted trees on pi-ratings / PageRank
  features): https://ida.fel.cvut.cz/papers/hubacek2019learning.html
- Later reviews in which CatBoost on pi-ratings performs best: https://arxiv.org/abs/2309.14807v1 and
  https://arxiv.org/pdf/2403.07669
- Kull et al. (2019), "Beyond temperature scaling: Dirichlet calibration", NeurIPS:
  https://arxiv.org/abs/1910.12656. Guo et al. (2017) on temperature scaling.
- Goddard (2005), "Regression models for forecasting goals and match results in association football", *IJF*
  21(2), comparing ordered probit with Poisson and the hybrid approach:
  https://econpapers.repec.org/RePEc:eee:intfor:v:21:y:2005:i:2:p:331-340
- Constantinou & Fenton (2012) on RPS: https://econpapers.repec.org/RePEc:bpj:jqsprt:v:8:y:2012:i:1:n:12.
  Wheatcroft (2019), the case against RPS and for log loss: https://arxiv.org/pdf/1908.08980
- Dixon & Coles (1997), time down-weighting and the low-score correction:
  https://eprints.lancs.ac.uk/id/eprint/19492

## Caveats
- **Validation optimism.** The member set and the stacker's C were picked among about 15 combinations on the
  same out-of-fold 2024 score, so the 0.99875 is slightly optimistic. Note also that every season's log loss
  shifts with how hard that season is: 2025 is about 0.006 harder than 2024 for all models.
- **Refit mismatch.** The stacker is trained on members fitted on 7 seasons and applied to members refitted on
  8. This is standard practice, and the test result shows no harm.
- **The Optuna study is small.** It ran one 40-trial study on a shared machine. Planned studies for XGBoost and
  for LightGBM on the normalised features were dropped to reduce load.

## Not tried (budget cut on a shared machine)
- XGBoost and CatBoost tuning
- An RPS / ordinal-aware boosting objective
- Per-league models, or league-specific stack weights
- Partial proportional-odds models
- Out-of-fold (by season) training-set predictions, so the stacker could be fit on more than one season
- Seed-bagging inside the final stack

## Regenerate
```
cd football_scouting
OMP_NUM_THREADS=1 /opt/anaconda3/bin/python3 -m panna.exp_models val     # ~5 min once tuned; caches in PROCESSED/exp/_cache
OMP_NUM_THREADS=1 /opt/anaconda3/bin/python3 -m panna.exp_models final   # refit 2017-2024, score 2025, write parquet files
```
Outputs:
- `~/.cache/pannadata/processed/exp/models_preds.parquet` has match_id, season_start, pH, pD, pA. The 2024 rows
  are the out-of-fold stacked validation predictions and the 2025 rows are the test predictions.
- `~/.cache/pannadata/processed/exp/models_features.parquet` has the 17 `*_n` drift-normalised xG features and
  the 3 league-rate features, indexed by match_id.

The Optuna study takes about 3 minutes single-threaded the first time. Delete `_cache/tuned.pkl` to rerun it.
