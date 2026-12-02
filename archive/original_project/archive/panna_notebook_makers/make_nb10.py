"""Generate 10_goals_model.ipynb (reads PROCESSED/goals_results.pkl from `python -m panna.goals_model`)."""
import os

import nbformat as nbf

C = []
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C.append(md("""# 10 · From expected goals to every outcome: a scoreline model
Instead of predicting home / draw / away directly, we predict **how many goals each team will score**, turn that into a probability for every scoreline, and read all other outcomes off that grid: win/draw/loss, over/under, both teams to score, clean sheets and the most likely scores.

**Method**
1. **Expected goals per team:** two Poisson gradient-boosting regressions (home goals, away goals) on all pre-match features from notebook 09 (Elo variants, xG form, lineup strength, congestion, rotation, stakes), plus the league's recent scoring level.
2. **Two training targets:**
   - **goals:** actual goals. Noisy, because a 0.4 xG chance ends up as either 0 or 1 goal.
   - **xG:** the match xG. Smoother, converted to goals with the league's recent goals-to-xG ratio.

   A **blend** of the two is weighted on 2024.
3. **Scorelines:** independent Poisson goals with the Dixon–Coles correction for low scores (0-0, 1-0, 0-1, 1-1). Its parameter ρ is fitted on 2024.
4. **Evaluation:** train 2017–2023, choose settings on 2024, refit on 2017–2024, test on 2025 (11,155 matches). We compare against bookmaker closing odds for 1X2 and over/under 2.5 goals.

```
python -m panna.goals_model     # ~3 min -> goals_results.pkl, goals_predictions_2025.csv
```"""))
C.append(code("""import pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
from panna.download import PROCESSED as PROC
from panna.goals_model import score_grid, G
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
def tidy(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)
R = pickle.load(open(f"{PROC}/goals_results.pkl", "rb"))
print(f"blend weight on the goals model: {R['w_goals']}, Dixon-Coles rho: {R['rho']}")"""))
C.append(md("""## 1 · A data problem we had to fix first: our xG drifts
Real goals per match are flat across the seasons, but our xG per match rises steadily. Opta has recorded more shots and more "big chance" tags over time, so a 2025 xG is not worth the same as a 2018 xG. A model that learns one fixed xG-to-goals conversion from 2017–2023 over-predicts goals in 2025. Our first version predicted 2.95 goals per match against 2.75 actual.

**Fix:** a pre-match feature with the league's goals and xG per match over the previous 365 days. xG predictions are converted to goals with that recent ratio instead of a fixed one."""))
C.append(code("""d = R["drift"]
fig, ax = plt.subplots(figsize=(7.5, 3))
ax.plot(d.index, d.goals, "-o", color=INK, lw=2, ms=6, label="goals per match")
ax.plot(d.index, d.xg, "-o", color=ORANGE, lw=2, ms=6, label="our xG per match")
ax.set_ylim(2.2, 3.2); ax.set_xticks(d.index)
ax.set_title("Goals are stable, our xG is not (all 37 leagues)", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, fontsize=9); tidy(ax); plt.tight_layout(); plt.show()"""))
C.append(md("""## 2 · Results on the 2025 test season"""))
C.append(code("""T = R["table"].copy()
cols = ["score log loss", "1X2 log loss", "1X2 accuracy", "over 2.5 log loss", "over 2.5 brier", "btts log loss", "mean goals predicted", "mean goals actual"]
display(T[cols].round(4))
print("paired differences on the test season (mean, 95% CI):")
for k, v in R["paired"].items(): print(f"  {k}: {v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]")
x = R["xg_fit"]; print(f"predicted vs actual match xG: correlation {x['corr home']:.2f} (home), {x['corr away']:.2f} (away), {x['corr xG difference']:.2f} (difference)")"""))
C.append(md("""**Reading it**
- **The scoreline model gives 1X2 probabilities as good as the best direct classifier** from notebook 09 (1.0073 vs 1.0081, difference not significant). In addition it gives every other outcome.
- **Exact scores:** log loss 2.90 vs 2.99 for league averages. The most likely score has about 12% probability (8–18%), so the sport is very random at this level of detail.
- **Training on xG vs goals:** once the drift is fixed, they are about equally good. xG is slightly worse for over/under (+0.0018, significant), and the blend of the two is best on scorelines and over/under. Less noise in the target does not, on its own, buy better forecasts. Goals carry some information xG lacks (finishing, goalkeepers, own goals).
- **Predicted vs actual match xG correlate at about 0.4 per team** (0.49 for the difference). Before a match you can predict roughly a sixth of the variation in how many chances each team will get."""))
C.append(code("""fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
c = R["cal_over"]; ax = axs[0]
ax.plot([0.35, 0.72], [0.35, 0.72], color=MUTED, lw=1, ls="--")
ax.plot(c.predicted, c.observed, "-o", color=BLUE, lw=2, ms=6, label="over 2.5")
b = R["cal_btts"]; ax.plot(b.predicted, b.observed, "-o", color=ORANGE, lw=2, ms=6, label="both teams score")
ax.set_xlabel("predicted probability (deciles)", color=MUTED); ax.set_ylabel("observed share", color=MUTED)
ax.set_title("Calibration on 2025", loc="left", fontsize=10.5, color=INK); ax.legend(frameon=False, fontsize=9); tidy(ax, "both")
s = R["scorelines"].head(12); ax = axs[1]; x = np.arange(len(s))
ax.bar(x - 0.2, s.predicted, 0.4, color=BLUE, label="predicted"); ax.bar(x + 0.2, s.observed, 0.4, color=INK, label="observed")
ax.set_xticks(x, s.score); ax.set_ylabel("share of matches", color=MUTED)
ax.set_title("Most common scorelines, 2025", loc="left", fontsize=10.5, color=INK); ax.legend(frameon=False, fontsize=9); tidy(ax)
plt.tight_layout(); plt.show()"""))
C.append(md("""**Reading it:** both markets are well calibrated, so a predicted 60% happens about 60% of the time. Scoreline frequencies match closely. With the Dixon–Coles correction, 0-0, 0-1 and 1-1 are almost exact. 1-0 and 2-2 are slightly under-predicted and 2-0 slightly over-predicted."""))
C.append(md("""## 3 · Against the betting market"""))
C.append(code("""M = R["market"]
rows = []
for mk, v in M.items():
    g = v["goals model − market"]
    rows.append({"market": mk, "matches": v["n"], "bookmaker": v["market"], "our goals model": v["goals model"],
                 "difference": g[0], "95% CI": f"[{g[1]:+.4f}, {g[2]:+.4f}]"})
display(pd.DataFrame(rows).set_index("market").round(4))
o = M["over/under 2.5"]; s = o["beyond the odds (market+model − market)"]
print(f"over/under 2.5: correlation of our probability with the market's {o['corr(model, market)']:.2f}; adding our model to the market: {s[0]:+.4f} [{s[1]:+.4f}, {s[2]:+.4f}]")
print("flat bets on over/under 2.5 when our expected value exceeds a fixed threshold (real closing odds):")
display(R["ou_betting"].round(3))
display(R["per_league_ou"].sort_values("model − market").round(4))"""))
C.append(md("""**Reading it**
- **Over/under 2.5 is the market where we come closest:**
  - Our probability correlates 0.84 with the bookmakers'.
  - The log-loss gap is 0.005, half the 1X2 gap of 0.011.
  - By league, we are level with the market in Serie A, Scotland, Portugal and League Two, and furthest behind in Ligue 1 and the Süper Lig. With about 230–550 matches per league, none of these differences is significant.
- **The market still wins overall,** and adding our model to it doesn't help. Betting on our edges loses about 5–8%, roughly the bookmaker margin.
- Goal totals depend more on chance quality, which our xG measures, than on team news. That is why the gap is smaller here than for 1X2."""))
C.append(md("""## 4 · A prediction card for any match
Every 2025 match gets a full card: expected goals, win/draw/loss, over/under at several lines, both teams to score, clean sheets and the three most likely scores. It is saved as `goals_predictions_2025.csv`. Below are some Premier League examples and the full scoreline grid for one match."""))
C.append(code("""card = R["card"]
ep = card[card.competition == "EPL"].copy()
ep["result"] = ep.hg.astype(int).astype(str) + "-" + ep.ag.astype(int).astype(str)
show = ["date", "home_team", "away_team", "exp_home_goals", "exp_away_goals", "p_home", "p_draw", "p_away", "p_over_2.5", "p_btts", "top_scores", "result"]
display(ep.sort_values("date").head(10)[show].round(2))"""))
C.append(code("""m = ep.sort_values("date").iloc[0]
lam_h, lam_a = m.exp_home_goals, m.exp_away_goals
Mx = score_grid(np.array([lam_h]), np.array([lam_a]), R["rho"])[0][:6, :6]
fig, ax = plt.subplots(figsize=(4.8, 4.2))
im = ax.imshow(Mx, cmap="Blues")
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{Mx[i, j]:.0%}", ha="center", va="center", fontsize=8.5, color="white" if Mx[i, j] > Mx.max() * 0.6 else INK)
ax.set_xlabel(f"{m.away_team} goals", color=MUTED); ax.set_ylabel(f"{m.home_team} goals", color=MUTED)
ax.set_title(f"{m.home_team} v {m.away_team}: scoreline probabilities\\n(result {m.result})", loc="left", fontsize=10, color=INK)
ax.tick_params(colors=MUTED, length=0); plt.tight_layout(); plt.show()"""))
C.append(md("""## Summary
| | Result |
|---|---|
| Data issue | Our xG per match rose from 2.4 to 3.0 between 2016 and 2025 while goals stayed at about 2.7. Fixed with a pre-match league scoring-rate feature |
| Scoreline model, 1X2 | 1.0073, as good as the best direct classifier (1.0081), and it also gives every other outcome |
| Exact score | Log loss 2.90 vs 2.99 for league averages; well-calibrated scoreline frequencies |
| xG vs goals as target | About equal after the drift fix; the blend is best |
| vs market | Over/under 2.5 gap 0.005 (half the 1X2 gap); level with the market in Serie A, Scotland, Portugal and League Two (none significant); no betting edge |"""))
nb = nbf.v4.new_notebook()
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "10_goals_model.ipynb"))
print("written")
