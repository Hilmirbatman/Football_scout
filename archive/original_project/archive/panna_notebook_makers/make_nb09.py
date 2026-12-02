"""Generate 09_leagues_and_matches.ipynb (results from `python3 -m panna.leagues` and `python3 -m panna.matches all`)."""
import os

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# 09 · League coefficients, expected goals, match prediction and player impact

Three questions:
1. **How much harder is one league than another?** If a striker scores 20 goals in Iceland, what is that worth in the Premier League?
2. **Can we predict match outcomes from the starting lineups?** We compare Elo, gradient boosting and a neural network with player embeddings on an untouched season.
3. **How much difference does one player make?**

```bash
python3 -m panna.leagues          # league coefficients (~1 min)
python3 -m panna.matches shots    # every shot with its tags from the raw events (~10 min, once)
python3 -m panna.matches all      # xG model, 102k matches, Elo, form, ratings, outcome models (~5 min)
python3 -m panna.impact           # star absence: points lost without the best player (~1 min)
python3 panna/make_nb09.py        # regenerate this notebook
```"""))
C.append(code("""import pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
from panna.download import PROCESSED as PROC
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
def tidy(ax, grid="x"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)"""))
C.append(md("""## 1 · League coefficients
**Model.** A player who changes league between consecutive seasons is observed in both. For each per-90 metric,

$\\log(m_{\\text{next}}+\\varepsilon) - \\log(m_{\\text{now}}+\\varepsilon) = c_{\\text{new league}} - c_{\\text{old league}} + a_{\\text{age}}$

- $c$ is the league coefficient, with the Premier League fixed at 0.
- $a$ is the normal yearly change at each age. It is identified from players who stay in the same league.
- Fitted by weighted ridge least squares on seasons before 2025.
- **Leagues are nodes and movers are edges.** A league can only be placed on the scale if movers connect it to the Premier League.
- **Strength** = minus the mean coefficient over goals, shots, key passes and progressive passes."""))
C.append(code("""from panna.leagues import fit_coefficients, translate
R = fit_coefficients()
Cf = R["coefficients"]
print(f"{R['n_cross_league_train']:,} cross-league season pairs; {len(R['connected'])} leagues connected to the EPL")
print(f"rank correlation with median Transfermarkt value: {R['comparison']['spearman_vs_tm_value']:.2f}")
LS = R["comparison"].get("pannadata_league_strength")
if LS is not None:
    from scipy.stats import spearmanr
    j = Cf.join(LS.set_index("competition")[["offset_tot"]], how="inner")
    print(f"rank correlation with pannadata's own league_strength ({len(j)} leagues): {spearmanr(j.strength, j.offset_tot).statistic:.2f}")
fig, ax = plt.subplots(figsize=(8, 8))
y = np.arange(len(Cf))[::-1]
few = Cf.movers_in_or_out < 30
ax.barh(y, Cf.factor_goals_vs_EPL, color=np.where(few, GRID, BLUE), height=0.7)
ax.set_yticks(y, Cf.index.str.replace("_", " ")); ax.axvline(1, color=INK, lw=0.8)
ax.set_xlabel("goals per 90 in this league for every 1 in the Premier League (same player)", color=MUTED)
ax.set_title("League goal factors (grey: fewer than 30 movers, very uncertain)", loc="left", fontsize=10.5, color=INK); tidy(ax)
plt.tight_layout(); plt.show()"""))
C.append(code("""V = R["validation"]
t = V[V.method != "league+age minus age only (mean)"].pivot(index="metric", columns="method", values="mean_abs_log_error")
d = V[V.method == "league+age minus age only (mean)"].set_index("metric")[["mean_abs_log_error", "ci_low", "ci_high", "n"]]
d.columns = ["league+age minus age only", "95% CI low", "95% CI high", "movers"]
print("Held-out test: players changing league for 2025 (mean absolute log error, lower is better)")
display(t[["no adjustment", "age only", "league + age"]].round(3).join(d.round(4)))
for lg in ["Icelandic_Premier", "Danish_Superliga", "Eredivisie", "MLS", "Championship", "Bundesliga"]:
    g = translate(0.6, "goals_p90", lg, "EPL", Cf)
    print(f"20 league goals in {lg:18s} -> about {g / 0.6 * 20:4.1f} in the Premier League  (movers: {Cf.loc[lg, 'movers_in_or_out']})")"""))
C.append(md("""**Reading it**
- **The ranking is plausible:** Premier League, then La Liga and the other big leagues, then Brazil, the Championship, Portugal, Saudi Arabia and Turkey. It agrees with median player values (ρ = 0.86) and with pannadata's own strength table (ρ = 0.74), which was built with a different method.
- **It works out of sample for attacking numbers.** On 1,039 players who changed league in 2025, the coefficients reduce prediction error significantly for shots, key passes, progressive passes and pass volume. They don't help for dribbles or defensive actions, so leagues differ in how much a player creates, not in how much he defends.
- **Goals:** the improvement is not significant, because goals per 90 are very noisy from one season to the next.
- **Iceland:** 20 goals translate to about 6 in the Premier League, but only 3 players moved between the two in our data. **Treat leagues with few movers with caution.**"""))
C.append(md("""## 2 · Expected goals (xG)
- **Data:** every shot in 37 leagues, 2016–2025 (2.2 million).
- **Features:** distance and angle to goal, plus Opta's tags: header, penalty, direct free kick, corner, set piece, fast break, big chance, foot, assisted.
- **Models:** logistic regression and gradient boosting, fitted on seasons up to 2023 and tested on 2024–2025.
- **Why our own:** pannadata's xG covers only a third of the matches."""))
C.append(code("""M = pickle.load(open(f"{PROC}/match_results.pkl", "rb"))
X = M["xg"]
display(X["table"].round(4))
cal = X["calibration"]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].plot([0, 0.8], [0, 0.8], color=MUTED, lw=0.8, ls="--")
axes[0].plot(cal.predicted, cal.observed, "o-", color=ORANGE, lw=2)
axes[0].set_xlabel("predicted goal probability (decile mean)", color=MUTED); axes[0].set_ylabel("observed goal rate", color=MUTED)
axes[0].set_title("Calibration on 2024–2025 shots", loc="left", fontsize=10.5, color=INK); tidy(axes[0], "both")
co = X["logit_coefs"].sort_values()
axes[1].barh(range(len(co)), co.values, color=np.where(co.values > 0, BLUE, MUTED))
axes[1].set_yticks(range(len(co)), co.index); axes[1].axvline(0, color=INK, lw=0.8)
axes[1].set_title("Logistic regression coefficients", loc="left", fontsize=10.5, color=INK); tidy(axes[1])
plt.tight_layout(); plt.show()"""))
C.append(md("""**Reading it**
- **Accuracy:** gradient boosting reaches an AUC of 0.82 on new seasons, against 0.81 for logistic regression. Distance, angle, big chances and penalties do most of the work, and headers are much less likely to score.
- **Calibration:** predictions are close to the observed rates but slightly too high (11.8% predicted vs 10.5% scored), because scoring fell a little in recent seasons.
- **Use:** team xG per match = the sum of its shots' xG. It is used as the rolling-form feature and as the target for player ratings."""))
C.append(md("""## 3 · Predicting match outcomes from lineups
- **Data:** 102,020 league matches.
- **Target:** home win, draw or away win.
- **Features (all known before kick-off):**
  - Elo ratings;
  - rolling xG and goals for and against over the last 10 matches;
  - the starting XI's mean and maximum Transfermarkt value (latest valuation before the match);
  - the sum of the starters' plus-minus ratings, **fitted only on earlier seasons**;
  - lineup continuity.
- **Time split:** train 2017–2023, validation 2024 (choose settings), **untouched test 2025** (11,155 matches). Final models are refitted on train + validation.
- **Neural network:** every player has a learned 8-dimensional embedding. A team is the average embedding of its starting XI, and a small MLP takes both teams plus Elo and form. Settings were chosen on validation among 4 tried."""))
C.append(code("""O = M["outcome"]
tab = pd.DataFrame({k: v["test"] for k, v in O["table"].items()}).T
val = pd.DataFrame({k: v["validation"] for k, v in O["table"].items()}).T
print("Validation (2024):"); display(val.round(4))
print("FINAL TEST (2025):"); display(tab.round(4))
P, y = O["test_preds"], O["y_test"]
ll = {k: -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)) for k, p in P.items()}
rng = np.random.default_rng(0); rows = []
for a, b in [("gradient boosting: Elo + form", "Elo (logistic)"), ("gradient boosting: + lineup (ratings, values)", "Elo (logistic)"),
             ("gradient boosting: + lineup (ratings, values)", "gradient boosting: Elo + form"), ("neural lineup model (player embeddings)", "Elo (logistic)"),
             ("neural lineup model (player embeddings)", "gradient boosting: Elo + form")]:
    d = ll[a] - ll[b]; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    rows.append({"model": a, "compared with": b, "log-loss difference": round(d.mean(), 4), "95% CI": f"[{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]"})
pd.DataFrame(rows)"""))
C.append(code("""fig, ax = plt.subplots(figsize=(8, 3))
order = list(tab.index)[::-1]
cols = [MUTED, BLUE, BLUE, ORANGE, AQUA][::-1]
ax.barh(range(len(order)), tab.loc[order, "log_loss"], color=cols, height=0.6)
for i, m in enumerate(order): ax.text(tab.loc[m, "log_loss"] + 0.001, i, f"{tab.loc[m, 'log_loss']:.4f}   acc {tab.loc[m, 'accuracy']:.1%}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(order)), order); ax.set_xlim(1.0, 1.09)
ax.set_xlabel("log loss on the 2025 test season (lower is better)", color=MUTED)
ax.set_title("Predicting home win / draw / away win (11,155 matches)", loc="left", fontsize=10.5, color=INK); tidy(ax)
plt.tight_layout(); plt.show()"""))
C.append(md("""**Reading it**
- **Every model beats the class frequencies by a lot.** Football is still hard to predict: the best model is right about half the time, which is typical for published models that don't use betting odds.
- **Form helps:** gradient boosting with Elo and rolling xG beats Elo alone (significant).
- **Lineups add little:** the lineup model is the best overall (log loss 1.0099, 50.4% correct), but its gain over Elo + form is small and not significant (−0.0017, CI −0.0038 to +0.0005). Team strength is already in Elo and form, and the starting XI mostly confirms it.
- **Deep learning did not win.** The player-embedding network beats Elo but is worse than gradient boosting on the same information. With about 75,000 training matches and 40,000 players, most embeddings are learned from too few matches. Tree models on well-built features are hard to beat here, as is common for tabular sports data.
- **A lesson from building it:** the first version used player ratings fitted on the same matches it was trained on. It looked strong in training and was *worse than Elo* on the test season. All ratings are now fitted on earlier seasons only."""))
C.append(md("""## 4 · How much difference does one player make?
**Adjusted plus-minus (RAPM).** For every match, the home-minus-away xG difference is regressed on which players were on the pitch (+ minutes/90 for home players, − for away players), with a home-advantage intercept. Ridge regularisation pulls players with little data towards average. The result is each player's xG difference per 90 relative to an average player, fitted on seasons up to 2024."""))
C.append(code("""Rr = M["rapm"]; q = Rr[Rr.minutes >= 9000]
print(f"home advantage: {M['home_adv_xg']:+.2f} xG per match; players with >= 9,000 minutes: {len(q):,}; rating SD {q.rating.std():.3f} xG/90")
q.sort_values("rating", ascending=False).head(15)[["player", "rating", "minutes"]].round(3)"""))
C.append(md("""**Star absence, measured from the matches** (`python3 -m panna.impact`). For every team-season 2017–2025, the *star* is the team's most valuable player (Transfermarkt value, or the notebook-11 estimate) with at least 1,500 league minutes. In each league match between his first and last start for the club that season, `star_out` = 1 if he is not in the starting XI. Then, within each team-season (team-season fixed effects, so the team's level cancels):

$\\text{outcome} = \\beta\\,\\text{star\\_out} + \\gamma\\,\\text{Elo difference} + \\delta\\,\\text{home} + \\alpha_{\\text{team-season}}$

Outcomes are points, goal difference and xG difference; standard errors are clustered by team-season.

**Why not the model-based swap test?** An earlier version removed the best-rated starter from the lineup *model's* input and read off the change in predicted points: 0.03 points per match. That number measures how much the prediction model reacts, not the player. The gradient-boosting model changes in steps (in a quarter of matches the change was exactly 0), the replacement was an *average* player rather than the real backup, and ridge ratings are shrunk towards 0. All three push the effect down."""))
C.append(code("""from panna.impact import star_matches, star_absence, fe_ols
SD = star_matches()
SA = star_absence(SD)
display(SA)
# robustness: drop each team's last 6 league matches (dead rubbers, rotation), and only matches the star missed
# between two of his starts (a short absence, not a long injury or a late arrival)
SD = SD.sort_values("date"); SD["rnd"] = SD.groupby("ts").cumcount(ascending=False)
rob = {"all": SD, "without last 6 rounds": SD[SD.rnd >= 6]}
for name, sub in rob.items():
    b, se = fe_ols(sub, "pts")
    print(f"{name:24s} points effect {b:+.3f} [{b - 1.96 * se:+.3f}, {b + 1.96 * se:+.3f}]  n = {len(sub):,}")
fig, ax = plt.subplots(figsize=(7.5, 2.8))
SA2 = SA.iloc[::-1]
lo = SA2["pts 95% CI"].str.strip("[]").str.split(", ").apply(lambda v: [float(x) for x in v])
ax.errorbar(SA2["pts effect"], range(len(SA2)), xerr=[SA2["pts effect"] - lo.str[0], lo.str[1] - SA2["pts effect"]],
            fmt="o", color=BLUE, ms=7, capsize=0, lw=2)
ax.axvline(0, color=MUTED, lw=0.8); ax.axvline(-0.03, color=ORANGE, lw=1.2, ls="--")
ax.text(-0.03, 0.5, " old swap test\\n (0.03)", color=ORANGE, fontsize=8, va="center")
ax.set_yticks(range(len(SA2)), SA2.group); ax.set_xlim(-0.22, 0.02)
ax.set_xlabel("points per match when the team's most valuable player does not start (95% CI)", color=MUTED)
ax.set_title("A missing star costs about 0.13 points a match, 5 a season", loc="left", fontsize=10.5, color=INK); tidy(ax)
plt.tight_layout(); plt.show()"""))
C.append(md("""**Reading it**
- **A missing star costs about 0.13 points per match** (95% CI 0.11–0.14), with goal difference −0.18 and xG difference −0.09. Over a season that is **about 5 points**, often the margin between staying up and going down, and four times what the model-based swap test suggested.
- **The richest clubs lose the least:** with a star worth €60m or more, the loss is 0.09 points per match (CI wide), because their backups are expensive too. Squad depth is something money buys; a small club's best player is harder to replace.
- **The rating list makes sense at the top** (Ederson, Salah, Rúben Dias, Bruno Guimarães, Thiago Silva) **but is biased towards dominant teams.** Celtic and Rangers players are over-represented because a player who always plays in a winning team cannot be separated from that team.
- **Caveat:** absences are not random (injury, suspension, rest in easy or dead games). The fixed effects remove the team's level and the Elo control the opponent, and dropping the final six rounds changes little, but the reason for the absence is not controlled. Read it as an association, not a clean causal effect."""))
C.append(md("""## 5 · Against the betting market
**Benchmark.** Closing odds from football-data.co.uk (Pinnacle where available, otherwise the market average), for the 27 test leagues it covers. The bookmaker margin (about 5.5% on average) is removed by normalising 1/odds. Each odds row is matched to our match by league, date (±1 day) and final score. Team names are matched by similarity, then by aliases learned from those matches (e.g. "Wolves", "HJK", "FCSB"). 8,937 of the 11,155 test matches are matched, with at most 5 missing per covered league.

**Beyond the odds.** A multinomial logistic model on the log market probabilities is compared with one that also gets our model's log probabilities. Both are scored by 10-fold cross-validation over the test season, with folds split by week. If our model knows something the closing line doesn't, the second should be better.

**Disagreement rating.** For every match, the Jensen–Shannon divergence between our probabilities and the market's. Matches are split into ten equal bins from "agree" to "disagree most". For each bin we ask who was closer, and on the outcome our model favours more than the market, how often it actually happened."""))
C.append(code("""K = pickle.load(open(f"{PROC}/odds_results.pkl", "rb"))
print(f"matched {K['n_matched']:,} of {K['n_test']:,} test matches; mean overround {K['mean_overround']-1:.1%}")
display(K["table"].round(4))
display(pd.DataFrame({m: {"log-loss vs market": round(v[0], 4), "95% CI": f"[{v[1]:+.4f}, {v[2]:+.4f}]"} for m, v in K["vs_market"].items()}).T)
s = K["stack"]; g = s["gain (market+model − market)"]
print(f"beyond the odds (10-fold CV): market recalibrated {s['market (recalibrated)']['log_loss']:.4f}, market + our model {s['market + model']['log_loss']:.4f}, "
      f"difference {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]")"""))
C.append(code("""B = K["disagreement_bins"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.3))
ax = axs[0]
ax.bar(B.index, B["model − market"], color=[ORANGE if v > 0 else BLUE for v in B["model − market"]], width=0.7)
ax.axhline(0, color=MUTED, lw=0.8)
ax.set_xlabel("disagreement bin (1 = agree, 10 = disagree most)", color=MUTED); ax.set_xticks(B.index)
ax.set_title("Log loss, our model − market (above 0 = market better)", loc="left", fontsize=10.5, color=INK); tidy(ax, "y")
ax = axs[1]
ax.plot(B.index, B.model_says, "-o", color=ORANGE, lw=2, ms=6, label="our model's probability")
ax.plot(B.index, B.market_says, "-o", color=BLUE, lw=2, ms=6, label="market's probability")
ax.plot(B.index, B.happened, "-o", color=INK, lw=2, ms=6, label="how often it happened")
ax.set_ylim(0.3, 0.5); ax.set_xticks(B.index)
ax.set_xlabel("disagreement bin", color=MUTED)
ax.set_title("On the outcome our model likes more than the market", loc="left", fontsize=10.5, color=INK); tidy(ax, "y")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
plt.tight_layout(); plt.show()
display(B.round(3))"""))
C.append(code("""print("largest disagreements (m = our model, p = market):")
display(K["top_disagreements"].head(12).round(2))
print("flat 1-unit bets on our model's best expected-value outcome, real closing odds incl. margin (thresholds fixed in advance):")
display(K["betting"].round(3))
display(K["per_league"].sort_values("model − market").round(4))"""))
C.append(md("""**Reading it**
- **The market is better than every model** (1.0005 vs 1.0142 for our best, CI excludes 0). This is expected: closing odds include team news, rotation, injuries and money from people with better models.
- **Our model adds nothing beyond the odds.** Adding its probabilities to the market's makes cross-validated log loss slightly *worse* (+0.0006). Everything it knows is already in the price.
- **The disagreement rating mostly measures our model's mistakes.** When the two agree, the model is as good as the market. As disagreement grows, the model's outcome gets more confident (35% → 48%), but it keeps happening about 35% of the time, which is what the market said. In the top bin the model is worse by 0.055.
- **The biggest disagreements have clear explanations the model can't see:** rotated squads before cup games (Palmeiras at 5.28 at home before a Libertadores semi-final), end-of-season matches with nothing at stake, and newly promoted or relegated teams whose Elo was carried across divisions (Southampton v Wrexham).
- **Betting on the model loses** about 8–9% at every threshold, close to the bookmaker margin.
- **By league,** the model is only close to the market in a few smaller leagues (Finland, Portugal, Romania; small samples), and furthest behind in Norway, Belgium and Switzerland.
- **What would make it useful:** confirmed team news (rotation relative to the usual XI), fixture congestion, and match stakes. These are exactly the things the market prices and our features miss."""))
C.append(md("""## 6 · Adding what the market knows: congestion, rotation, stakes, better ratings
Section 5 showed that the market's edge comes from things our features didn't contain. `panna/match_features.py` adds six groups, all known before kick-off:
- **schedule:** rest days, days to the next match, whether the next or previous match is continental or a cup, and matches in the last 14 and 30 days. Built from every club fixture in pannadata (cups and continental games included).
- **rotation:** how many of the usual XI start, XI value and rating against the team's last-10 average, starters who played 60+ minutes within 4 days, and formation counts.
- **stakes:** league position, season progress, and the points gaps to 1st, to the European places and to relegation, divided by the points still available. Includes a "nothing to play for" flag.
- **ratings:** an Elo that regresses between seasons and starts promoted or relegated teams at the level of earlier newcomers to that league; an xG-based Elo; newcomer flags.
- **form+:** exponentially weighted xG, 30-match xG, home-only and away-only form, and each team's draw rate.
- **league:** the league's home-win and draw rates in earlier seasons.

Each group is added to the base model on its own (ablation), then all together, with hyper-parameters chosen on 2024."""))
C.append(code("""P = pickle.load(open(f"{PROC}/match_results_plus.pkl", "rb"))["outcome"]
y = P["y_test"]; ll = lambda k: -np.log(np.clip(np.asarray(P["test_preds"][k])[np.arange(len(y)), y], 1e-12, 1))
rng = np.random.default_rng(0); rows = []
for k in [k for k in P["table"]]:
    d = ll(k) - ll("base (Elo + form + lineup)"); bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    rows.append({"model": k, "features": P["table"][k]["n_features"], "validation 2024": P["table"][k]["validation"]["log_loss"],
                 "test 2025": P["table"][k]["test"]["log_loss"], "vs base": d.mean(), "95% CI": f"[{np.quantile(bs, .025):+.4f}, {np.quantile(bs, .975):+.4f}]"})
display(pd.DataFrame(rows).set_index("model").round(4))
print("rise in test log loss when a feature group is shuffled (permutation importance):"); display(P["group_importance"].round(4).to_frame("Δ log loss"))"""))
C.append(code("""K2 = pickle.load(open(f"{PROC}/odds_results_plus.pkl", "rb"))
t = K2["table"]["log_loss"]
order = ["bookmaker closing odds (margin removed)", "all features", "base (Elo + form + lineup)", "neural lineup model (player embeddings)", "Elo (logistic)"]
fig, ax = plt.subplots(figsize=(8, 2.8))
vals = [t[k] for k in order][::-1]; labs = ["betting market", "all features (new)", "base model (before)", "neural network", "Elo"][::-1]
ax.barh(range(len(vals)), vals, color=[MUTED, BLUE, BLUE, AQUA, ORANGE][::-1], height=0.6)
for i, v in enumerate(vals): ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(vals)), labs); ax.set_xlim(0.995, 1.025)
ax.set_xlabel("log loss on the 8,937 test matches with odds (lower is better)", color=MUTED)
ax.set_title("Closing the gap to the market", loc="left", fontsize=10.5, color=INK); tidy(ax)
plt.tight_layout(); plt.show()
g = K2["vs_market"]["all features"]; s = K2["stack"]["gain (market+model − market)"]
print(f"all features vs market: {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]  (before: {K['vs_market']['gradient boosting: + lineup (ratings, values)'][0]:+.4f})")
print(f"beyond the odds: market + model vs market {s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}]")
display(K2["betting"].round(3))"""))
C.append(md("""**Reading it**
- **Every group helps a little, and all together is the best model** (2025 log loss 1.0081 vs 1.0099). The gain over the base model is −0.0018, just short of significance (CI −0.0037 to +0.0001).
- **Fixture congestion is the clearest single gain** (−0.0013, CI excludes 0). Rest days and an upcoming continental or cup match matter.
- **Better ratings matter most inside the model.** Shuffling the new Elo variants costs more than shuffling all the base features. Resetting promoted and relegated teams fixes the Southampton v Wrexham kind of error.
- **Rotation and stakes add little on top.** Rotation is already partly in the XI value, and truly "dead" matches are rare.
- **Against the market, the gap shrinks by about a fifth** (from +0.0137 to +0.0112) but stays clearly significant. The model still adds nothing beyond the odds, and betting on it still loses about 7%.
- **What's left** is information we don't have: injury news before the XI is announced, motivation and derbies, weather, managers, and the market's own information. Free event data gets a forecaster close to the market, but not past it."""))
C.append(md("""## 7 · Final model: five parallel improvement experiments
Five experiments were run in parallel with the same rules: shared harness `panna/exp_eval.py`, choose on 2024 only, look at 2025 once. Write-ups are in `experiments/`.

| Track | Idea | 2025 test vs reference | Kept |
|---|---|---|---|
| models | correct the xG drift in all 17 xG features, tuned LightGBM, logistic regression, stacked ensemble | −0.0028 [−0.0043, −0.0013] | yes |
| players | player attack/defence ratings refitted every month, with market value as the starting estimate | −0.0015 [−0.0031, −0.0001] | yes |
| goals | scoreline model with Dixon–Coles ratings, both teams in one model, COM-Poisson | −0.0015 [−0.0025, −0.0004] (1X2) | yes, as a member |
| ratings | pi-ratings, online Poisson, Kalman ratings | +0.0002 [−0.0010, +0.0013] | `pi_x` only (helps on 2024) |
| external | managers, referees, crowds, derbies (open Transfermarkt dataset) | −0.0001 [−0.0009, +0.0006] | no |

`panna/final_model.py` combines them. Four candidates are compared on 2024, with the stacker scored out-of-fold by week. The best one is refitted on 2017–2024 and tested once."""))
C.append(code("""FR = pickle.load(open(f"{PROC}/final_results.pkl", "rb"))
display(FR["validation"].round(5))
t = FR["test"]
print(f"chosen on 2024: {t['chosen']};  2025 test log loss {t['test log loss']:.4f} vs reference {t['reference (gb, 85 features)']:.4f}")
print("  difference [mean, 95% CI]:", t["chosen − reference"], "  vs the models-track ensemble:", t["chosen − V0 ensemble (models agent)"])
print("  members on 2025:", {k: round(v, 4) for k, v in t["members test"].items()})
K3 = pickle.load(open(f"{PROC}/odds_results_final.pkl", "rb"))
display(K3["table"].round(4))
print({m: tuple(round(float(x), 4) for x in v) for m, v in K3["vs_market"].items()})
g = K3["stack"]["gain (market+model − market)"]; print(f"market + final model vs market: {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]")
display(K3["betting"].round(3)); display(K3["per_league"].sort_values("model − market").round(4))"""))
C.append(code("""labels = ["betting market", "final ensemble", "previous best", "Elo"]
keys = ["bookmaker closing odds (margin removed)", "final ensemble", "previous best (all features)", "Elo (logistic)"]
vals = [K3["table"].loc[k, "log_loss"] for k in keys][::-1]
fig, ax = plt.subplots(figsize=(8, 2.5))
ax.barh(range(4), vals, color=[ORANGE, BLUE, BLUE, MUTED], height=0.6)
for i, v in enumerate(vals): ax.text(v + 0.0005, i, f"{v:.4f}", va="center", fontsize=9, color=INK)
ax.set_yticks(range(4), labels[::-1]); ax.set_xlim(0.995, 1.025)
ax.set_xlabel("log loss, 8,937 test matches with odds (lower is better)", color=MUTED)
ax.set_title("Final model vs the market", loc="left", fontsize=10.5, color=INK); tidy(ax)
plt.tight_layout(); plt.show()"""))
C.append(md("""**Reading it**
- **The final ensemble is the best model we have:** 2025 log loss 1.0042 vs 1.0081 for the previous best (−0.0038, CI −0.0057 to −0.0020).
- **The gains came from:**
  - correcting the xG drift;
  - player ratings that update during the season, starting from market value;
  - combining different model types, whose errors differ.
- **New data (managers, referees, crowds) and extra team ratings did not help.** The model already knows team strength well.
- **Against the market, the gap is down from 0.0112 to 0.0077**, about a third of the way. Results:
  - The market is still better overall.
  - Adding our model to the market's probabilities is now borderline: +0.0005, CI just touching 0.
  - In a few smaller leagues we are level with the closing line: Finland, Argentina, Denmark, Portugal, Brazil and the Eredivisie, with point estimates just below the market. No league-level difference is significant: with 177–510 matches per league the 95% CIs are about ±0.015. In the major leagues the market is clearly better.
  - Betting on our edges still loses about 3–5%, less than before but no edge."""))
C.append(md("""## Summary
| | Result |
|---|---|
| League coefficients | 37 leagues on one scale; ρ = 0.86 with player values and 0.74 with pannadata's own table. Significantly better predictions of movers' shots, chance creation and passing in 2025 |
| xG model | AUC 0.82 on 551k new shots, slightly over-predicting |
| Match outcomes (2025, n = 11,155) | Elo 1.0169 → Elo + form 1.0116 → + lineups 1.0099 (best, 50.4% correct). The lineup gain over form is not significant. The neural network (1.0144) beats Elo but not gradient boosting |
| One player | A missing star (the team's most valuable player) costs 0.125 points per match (CI 0.108–0.143), about 5 points a season; less at the richest clubs. The earlier model-based swap test (0.03) understated it |
| Against the market (n = 8,937) | Closing odds 1.0005 vs our best 1.0142. The model adds nothing beyond the odds; its big disagreements are mostly its own errors (rotation, stakes, promoted teams); betting on it loses ~8% |
| Final ensemble (5 experiments combined) | 2025 log loss 1.0042 (from 1.0081). Gap to market 0.0077 (from 0.0112); level with the market in 6 smaller leagues (no league significant); no betting edge |
| + congestion, rotation, stakes, better Elo | Best model 1.0081 (from 1.0099); congestion is the clearest gain. Gap to the market shrinks from 0.0137 to 0.0112 but remains |"""))
nb = nbf.v4.new_notebook()
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "09_leagues_and_matches.ipynb"))
print("written")
