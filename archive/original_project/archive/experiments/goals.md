# Goals / scoreline model: improvement experiments

Code: `panna/exp_goals.py` (no existing file modified). Selection uses 2024 only. The 2025 test season was scored once, at
the end, for the chosen setup. Bookmaker odds were read only in that final step, for the comparison.

**Result.** The chosen setup beats the current model on 2025 for exact score (−0.0040, CI −0.0057 to −0.0022) and 1X2
(−0.0015, CI −0.0025 to −0.0004). Over/under 2.5 and BTTS also improve slightly, but their CIs include 0. The
gap to the closing line narrows a little: 1X2 from 0.0107 to 0.0094, over/under 2.5 from 0.0049 to 0.0039. The
market is still clearly better on both.

## Methods and sources

Current model (`panna/goals_model.py`): two HistGradientBoosting Poisson regressors on 88 pre-match features. It is a
50/50 blend of a goals target and an xG target, with xG converted to goals using the league's goals/xG ratio over the
last 365 days. Scorelines use independent Poisson with the Dixon-Coles rho = −0.05.

Literature used:
- Dixon & Coles (1997), *JRSS C* 46:265-280: a low-score dependence correction, and time-decayed team strengths with
  weight exp(−ξ·age). [Lancaster record](https://eprints.lancs.ac.uk/id/eprint/19492)
- Karlis & Ntzoufras (2003), *The Statistician* 52(3):381-393: the bivariate Poisson (a shared component gives
  positive correlation), and the diagonal-inflated version for extra draws. The R implementation is in *JSS* 14(10),
  2005. [JSS](https://www.jstatsoft.org/index.php/jss/article/view/v014i10/v14i10.pdf)
- Karlis & Ntzoufras (2009), *IMA J. Management Math.* 20(2): Skellam / zero-inflated Skellam for the goal difference.
  [footBayes vignette](https://search.r-project.org/CRAN/packages/footBayes/vignettes/footBayes_a_rapid_guide.html)
- Boshnakov, Kharrat & McHale (2017), *IJF* 33(2):458-466: Weibull inter-arrival count model plus a copula, giving
  flexible dispersion. [IDEAS](https://ideas.repec.org/a/eee/intfor/v33y2017i2p458-466.html)
- Conway-Maxwell-Poisson, which handles both under- and over-dispersion (ν > 1 means under-dispersion). Florez et al.,
  *JQAS* 2025 [arXiv 2409.17129](https://arxiv.org/abs/2409.17129v1). Mean-parametrised lookup: Philipson & Huang 2023
  [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10193358/)
- Koopman & Lit (2015), *JRSS A* 178(1):167-186, a dynamic bivariate Poisson with time-varying strengths; and
  Koopman & Lit (2019), *IJF* 35(2), score-driven models.
  [RePEc](https://econpapers.repec.org/RePEc:bla:jorssa:v:178:y:2015:i:1:p:167-186)
- xG versus goals as a training signal: the evidence is mixed. xG adds information but does not dominate goals.
  [PLOS One 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10075453/),
  [The Conversation](https://theconversation.com/a-brief-history-of-statistics-in-football-why-actual-goals-remain-king-in-predicting-who-will-win-194314)

What was implemented:
1. **Dixon-Coles time-decay ratings as features.** For each league and each match day, a multiplicative Poisson model
   (λ_home = H·A_home·D_away, λ_away = A_away·D_home) is fitted on that league's matches *strictly before* the day.
   Weights are 0.5^(age/half-life), the window is 4 half-lives, attack is shrunk to the league mean with 3
   pseudo-matches, and the fit is warm-started iterative proportional fitting. Two versions are fitted: one on goals
   and one on xG (xG converted with the league ratio). The half-life was chosen from {120, 240, 365, 540, 730} days by
   the pure-DC exact-score log loss on the **2017-2023 training matches**: goals 365 days, xG 240 days. Features added:
   the DC λ for each side, attack, defence, the λ difference, and the effective number of matches (15 columns).
2. **LightGBM Poisson**, tuned by optuna (8 TPE trials, cut from 25 under the compute limit) on the 2024 Poisson
   deviance, with early stopping on 2024 giving 576 trees. Parameters: lr 0.033, 11 leaves, min_child 260,
   colsample 0.25, subsample 0.83, L2 2.1.
3. **Team-perspective ("sym") model.** Each match gives two rows (team_* / opp_* features, `_diff` columns negated for
   the away row, `is_home` flag), so one model predicts both sides from twice the data. It reuses the tuned LightGBM
   parameters.
4. **Count distributions on top of fixed λ**, with parameters fitted by maximum likelihood on 2024 exact scores:
   - independent Poisson
   - DC ρ
   - bivariate Poisson with λ3 = c·min(λh, λa), means preserved
   - BP + ρ
   - diagonal inflation: a mixture with a draw distribution on 0-0 to 3-3, combined with ρ or with BP
   - COM-Poisson marginals (ν_home, ν_away) + ρ
   - negative binomial marginals + ρ
   - λ recalibration log λ' = a + b·log λ, + ρ

   Each is also scored with a 2-fold split of 2024 by match week (fit on one half, score the other), so that fitting
   the parameters does not flatter the result.
5. **Blends** of goals- and xG-target λ across model families. The final setup was chosen by 2-fold-CV exact-score
   log loss.

## 2024 validation

Models were fitted on 2017-2023. Log loss on 10,541 matches; lower is better.

Single λ models (DC ρ = −0.05):

| λ model | score | 1X2 | O/U 2.5 | BTTS |
|---|---|---|---|---|
| HGB goals (current component) | 2.8944 | 1.0021 | 0.6784 | 0.6844 |
| HGB xG (current component) | 2.8958 | 1.0037 | 0.6790 | 0.6855 |
| LightGBM tuned, goals | 2.8924 | 1.0008 | 0.6780 | 0.6841 |
| LightGBM tuned, xG | 2.8944 | 1.0034 | 0.6781 | 0.6850 |
| sym (team perspective), goals | 2.8916 | 1.0005 | 0.6779 | 0.6837 |
| sym, xG | 2.8939 | 1.0032 | 0.6779 | 0.6849 |
| sym + DC features, goals | **2.8882** | 1.0005 | **0.6755** | **0.6829** |
| sym + DC features, xG | 2.8928 | 1.0035 | 0.6769 | 0.6844 |
| HGB + DC features, goals | 2.8912 | 1.0017 | 0.6768 | 0.6837 |
| pure DC ratings (no ML) | 2.9082 | 1.0123 | 0.6808 | 0.6866 |

Blends of goals and xG (ρ = −0.05). **Caveat:** the Nelder-Mead weight optimiser started at equal logits with a
near-zero initial simplex and never moved, so every blend below is in effect **equal-weighted**. That is still a
valid, pre-specified choice, but blend weights were not really tuned.

| blend (equal weights) | score | 1X2 | O/U 2.5 | BTTS |
|---|---|---|---|---|
| current: HGB goals + xG | 2.8924 | 1.0019 | 0.6777 | 0.6846 |
| HGB + DC feats | 2.8904 | 1.0019 | 0.6764 | 0.6839 |
| LightGBM | 2.8911 | 1.0012 | 0.6772 | 0.6842 |
| sym | 2.8907 | 1.0011 | 0.6771 | 0.6840 |
| **sym + DC feats** | **2.8885** | 1.0012 | **0.6754** | **0.6834** |
| all 6 without DC | 2.8909 | 1.0012 | 0.6772 | 0.6842 |
| all with DC | 2.8890 | 1.0013 | 0.6758 | 0.6836 |
| all 10 | 2.8895 | 1.0010 | 0.6764 | 0.6838 |

Count distributions. In-sample fit on 2024 and 2-fold CV of the exact score:

| λ | distribution | params | score (in-sample) | score (2-fold CV) | 1X2 |
|---|---|---|---|---|---|
| current | Poisson | – | 2.8928 | 2.8928 | 1.0028 |
| current | DC ρ | ρ = −0.039 | 2.8923 | 2.8925 | 1.0020 |
| current | bivariate Poisson | c = 0.046 | 2.8922 | 2.8923 | 1.0021 |
| current | BP + ρ | 0.041, −0.034 | 2.8918 | 2.8921 | 1.0017 |
| current | diag-inflated + ρ | p = 0.013 | 2.8921 | 2.8926 | 1.0021 |
| current | COM-Poisson + ρ | ν = 1.09, 1.07; ρ = −0.041 | 2.8913 | 2.8917 | 1.0015 |
| current | NegBin + ρ | size → 260 (≈ Poisson) | 2.8926 | 2.8927 | 1.0021 |
| current | λ recalibration + ρ | b ≈ 1.08 | 2.8913 | 2.8920 | 1.0011 |
| sym + DC | Poisson | – | 2.8890 | 2.8890 | 1.0020 |
| sym + DC | DC ρ | −0.040 | 2.8885 | 2.8887 | 1.0013 |
| sym + DC | BP + ρ | 0.038, −0.035 | 2.8881 | 2.8883 | 1.0010 |
| sym + DC | diag-inflated + ρ | p = 0.006 | 2.8883 | 2.8887 | 1.0013 |
| **sym + DC** | **COM-Poisson + ρ** | **ν = 1.094, 1.081; ρ = −0.039** | **2.8872** | **2.8876** | **1.0008** |
| sym + DC | NegBin + ρ | size → 500 (bound) | 2.8886 | 2.8889 | 1.0014 |
| sym + DC | λ recalibration + ρ | b ≈ 1.08 | 2.8878 | 2.8885 | 1.0005 |

What the validation shows:
- Goals are **under-dispersed** given the λ (COM ν ≈ 1.09 > 1). Negative binomial runs to its Poisson limit.
- The bivariate-Poisson shared component is small and positive (c ≈ 0.04), and ρ stays negative. Draw inflation adds
  almost nothing once ρ is in the model.
- The two largest gains come from **λ quality**: the DC time-decay ratings as features, and the doubled
  team-perspective data.
- The goals target beats the xG target alone, but a 50/50 mix is still better than either. The xG target helps
  O/U 2.5 and score less than the goals target does.

**Chosen setup** (2-fold CV, 2024): sym + DC features, equal goals/xG blend, COM-Poisson marginals with ν = (1.094,
1.081) and ρ = −0.039. Its validation score is 2.8876, against 2.8924 for the current model.

## 2025 test (refit on 2017-2024, 11,155 matches)

Paired bootstrap (2,000 resamples, `panna.exp_eval.boot`) of new − current. Negative means the new setup is better.

| market | current | new | new − current [95% CI] |
|---|---|---|---|
| exact score | 2.8991 | 2.8951 | −0.0040 [−0.0057, −0.0022] |
| 1X2 | 1.0073 | 1.0059 | −0.0015 [−0.0025, −0.0004] |
| over/under 2.5 | 0.6789 | 0.6785 | −0.0004 [−0.0013, +0.0006] |
| BTTS | 0.6836 | 0.6832 | −0.0004 [−0.0012, +0.0004] |

The current model was reproduced exactly: 2.8991 matches the stored result.

## Against bookmaker closing odds (2025, margin removed)

| market | n | market | current | new | current − market [CI] | new − market [CI] |
|---|---|---|---|---|---|---|
| 1X2 | 8,937 | 1.0005 | 1.0112 | 1.0099 | +0.0107 [0.0081, 0.0134] | +0.0094 [0.0070, 0.0120] |
| over/under 2.5 | 5,100 | 0.6775 | 0.6824 | 0.6815 | +0.0049 [0.0024, 0.0073] | +0.0039 [0.0018, 0.0061] |

The closing line is still significantly better on both markets. The improvement closes roughly 12% of the 1X2 gap
and 20% of the over/under gap.

## Not tried (compute was cut to one single-threaded job partway through)

- **Proper blend-weight optimisation.** The optimiser bug is described above. Use a grid or a larger initial simplex.
  The 2-model blend could also take an asymmetric weight.
- **Full optuna tuning:** 8 trials instead of 25. Separate tuning of the team-perspective model and of xG targets.
- **LightGBM per-side model with DC features.** It was dropped to save compute. The HGB version is in the table.
- **Weibull count model** (Boshnakov et al.) and copula dependence (e.g. Frank). COM-Poisson was used as the
  flexible-dispersion family instead.
- **Direct goal-difference (Skellam / zero-inflated Skellam) model** for 1X2. Under BP the shared component cancels
  out of the difference, so 1X2 is driven by the marginal λ, ν, ρ and diagonal inflation, which were tried.
- **Dynamic state-space / score-driven ratings** (Koopman & Lit) as features. The DC refit per match day is a static
  approximation of these. Also not done: tuning the DC shrinkage prior, and cross-league carry-over for promoted teams.
- **Mixed target** (a·goals + (1−a)·xG·ratio as a single regression target), and λ-dependent ρ or ν
  (e.g. by league).
- Picking the λ recalibration and COM together, and per-league dispersion.

## Regenerate

```
cd football_scouting
export OMP_NUM_THREADS=1
python -m panna.exp_goals dc        # DC ratings, half-life chosen on 2017-2023      (~2.5 min)
python -m panna.exp_goals lambdas   # tuning + all λ models fitted 2017-2023 -> 2024 (~10 min)
python -m panna.exp_goals val       # distributions, blends, 2024 tables            (~5 min)
python -m panna.exp_goals final     # refit 2017-2024, test 2025, market comparison (~2 min)
```

The steps cache to `~/.cache/pannadata/processed/exp/`:
- `goals_dc.pkl`, `goals_tuned.pkl`, `goals_lambdas_val.pkl`, `goals_lambdas_test.pkl`
- `goals_val.pkl`, `goals_final.pkl`
- `goals_preds.parquet`: per match `match_id`, `split` (val_2024 / test_2025), `lambda_home`, `lambda_away`, `p_home`,
  `p_draw`, `p_away`, `p_over_2.5`, `p_btts`, `hg`, `ag`

Delete a cache file to recompute that step.
