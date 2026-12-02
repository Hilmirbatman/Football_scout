"""Generate 08_recruitment.ipynb (results are computed by `python3 -m panna.recruit`, this notebook only reads them)."""
import os

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# 08 · Recruitment: who should a club buy, how will they age, and what will they be worth?

**Question.** Can event data tell a club (1) which positions it is weak in, (2) which players elsewhere fill that gap, and (3) whether a candidate is a *quick fix* (good now, likely to decline) or a *future asset* (likely to rise in value)? Along the way we test a scouting belief: **athletic, ball-carrying players decline earlier than technical, passing players.**

**Data.** pannadata profiles for 37 leagues, 2016–2025 (reliable outfield main-club seasons, ≥ 900 event minutes), linked to the public *transfermarkt-datasets* export (market values to June 2026) by birth date and name, or by name plus club and season.

```bash
python3 -m panna.market      # link players to Transfermarkt (~5 s)
python3 -m panna.recruit     # archetypes, age curves, value model, needs, shortlists (results -> recruit_results.pkl)
python3 panna/make_nb08.py   # regenerate this notebook
```"""))
C.append(code("""import pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 48)
from panna.download import PROCESSED as PROC
r = pickle.load(open(f"{PROC}/recruit_results.pkl", "rb"))
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
KIND_COL = {"athletic": ORANGE, "technical": BLUE, "other": MUTED}
def tidy(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)
pd.Series(r["counts"]).to_frame("count")"""))
C.append(md("""## 1 · Linking to Transfermarkt
Transfermarkt is **not scraped**: its robots.txt disallows AI agents. The export we use covers about 50,000 players and is concentrated on about 14 European top divisions. When several Transfermarkt players fit, the one sharing most name words is taken; if that is still a tie, the player stays unlinked (details in the `panna/market.py` docstring)."""))
C.append(code("""from panna.market import coverage
L = pd.read_csv(f"{PROC}/tm_link.csv")
print(L.method.value_counts().to_dict(), "| linked players:", L.player_id.nunique())
coverage(L).sort_values("share_linked", ascending=False).round(2).T"""))
C.append(md("""## 2 · Archetypes: how players play, within each position group
- **Position groups** come from the listed starting position and side: centre-back, full-back, central midfield, wide, attacking midfield, striker.
- **Features:** 24 style features, standardised *within each league-season and group*, so a player is compared with his own league's peers.
- **Clustering:** k-means (the course implementation), with k from 3 to 6 chosen by Davies-Bouldin.
- **No leakage:** fitted on seasons starting 2016–2023 only, then frozen.
- **Names** are the three features each cluster centre is highest on."""))
C.append(code("""A = pd.read_parquet(f"{PROC}/archetypes.parquet")
t = A.groupby(["group", "archetype", "kind"]).agg(player_seasons=("player_id", "size"), players=("player_id", "nunique"),
        examples=("player_name", lambda s: ", ".join(s.value_counts().index[:4]))).reset_index()
t["group"] = pd.Categorical(t.group, ["CB", "FB", "CM", "W", "AM", "ST"]); t.sort_values(["group", "player_seasons"], ascending=[True, False])"""))
C.append(md("""**Athletic vs technical.** Pace is not in event data. In each group, the archetype highest on ball-carrying (dribbles, carries, progressive carries, carry length) is labelled *athletic*, and the one highest on passing (volume, accuracy, progressive and long passes) *technical*. For strikers the same cluster wins both, so strikers have no technical type and are left out of the comparison."""))
C.append(md("## 3 · Age curves (delta method)"))
C.append(code("""K = r["ageing_kind"]
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (m, lab) in zip(axes, [("xt_p90", "threat created (xT per 90)"), ("progressive_carries_p90", "progressive carries per 90"), ("lineup_minutes", "league minutes")]):
    for k in ["athletic", "technical", "other"]:
        c = K["curves"][k][m]["curve"].loc[19:34]
        ax.plot(c.index, c.values, color=KIND_COL[k], lw=2, label=k)
    ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(29, color=GRID, lw=1, ls="--")
    ax.set_title(lab + ", change vs age 24", loc="left", fontsize=10, color=INK); ax.set_xlabel("age", color=MUTED); tidy(ax)
axes[0].legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.show()
pk = pd.DataFrame({k: {m: f"{v[m]['peak']:.0f} [{v[m]['peak_ci'][0]:.0f}–{v[m]['peak_ci'][1]:.0f}]" for m in ["xt_p90", "progressive_carries_p90", "lineup_minutes"]}
                   for k, v in K["curves"].items()}).T
print("Peak age (90% bootstrap interval)"); pk"""))
C.append(code("""T = r["athletic_vs_technical"]
x = T[T.metric == "xt_p90"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
y = np.arange(len(x))[::-1]
sig = (x.ci_high < 0) | (x.ci_low > 0)
ax.errorbar(x.difference * 100, y, xerr=[(x.difference - x.ci_low) * 100, (x.ci_high - x.difference) * 100], fmt="none", ecolor=MUTED, lw=1.5, capsize=3)
ax.scatter(x.difference * 100, y, color=np.where(sig, ORANGE, MUTED), s=60, zorder=3)
ax.axvline(0, color=INK, lw=0.8); ax.set_yticks(y, x.group)
ax.set_xlabel("athletic minus technical: yearly change in xT per 90 from age 29 (percentage points)", color=MUTED)
ax.set_title("Do athletic players decline faster after 29?  (95% bootstrap intervals)", loc="left", fontsize=10.5, color=INK); tidy(ax, "x")
plt.tight_layout(); plt.show()
T.assign(**{c: (T[c] * 100).round(1) for c in ["athletic", "technical", "difference", "ci_low", "ci_high"]})"""))
C.append(code("""E = K["exit"]["mean"].unstack(0).loc[19:34]
fig, ax = plt.subplots(figsize=(7, 3.2))
for k in ["athletic", "technical", "other"]:
    ax.plot(E.index, E[k] * 100, color=KIND_COL[k], lw=2, label=k)
ax.set_ylabel("% with no reliable season next year", color=MUTED); ax.set_xlabel("age", color=MUTED)
ax.set_title("Dropping out of the data (fewer than 900 minutes, or a league without events)", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False); tidy(ax); plt.tight_layout(); plt.show()"""))
C.append(md("""**Reading it**
- **The belief holds for wide players only.** From age 29, athletic wingers lose about **11% of their threat (xT) per year**, technical wingers about 3%; the difference (−8 points) has a 95% interval of −13 to −3.
- **Elsewhere there is no clear difference.** Pooled, threat falls 5.5% a year for athletic and 4.4% for technical players, and progressive carries fall 7.5% for both. In central midfield it is the *technical* players who lose defensive output and minutes faster.
- **Athletic players drop out more often at every age.** The delta method only follows players who keep playing, so it **understates** their decline. The honest summary: athletic players are a riskier long-term bet mainly because they disappear from regular football more often, not because the survivors decline faster.
- **Threat and playing time peak early, around 23–24**, for both types. The "other" archetypes (mostly defensive and aerial players) keep their threat and pass volume into their early thirties, which fits the idea that positional and physical-duel roles age better than roles built on carrying the ball."""))
C.append(md("""## 4 · Market value: who will rise?
- **Target:** the change in Transfermarkt value over two years from each 1 July (log ratio).
- **Features:** age, current value, minutes, per-90 output, position group, archetype and league.
- **Time split:** validation fit on summers 2017–2020 and tested on 2021 (used to choose the model). Final test fit on 2017–2022, where every target value is dated before 1 July 2024, and tested on **summer 2024 → summer 2026**.
- **Baselines:** "no change", and an **age-only** curve (the average change at each age)."""))
C.append(code("""V = r["value"]
print("validation (anchor 2021):"); display(V["validation"].round(3))
print("FINAL TEST (summer 2024 -> summer 2026):"); display(V["test"].round(3))
g, ci = V["spearman_gain_vs_age"]
print(f"rank correlation gain of gradient boosting over age-only: {g:+.3f} (95% CI {ci[0]:+.3f} to {ci[1]:+.3f}); average change {V['mean_change_test']:+.0%}")
Y = r["young_backtest"]; display(Y.round(3))"""))
C.append(code("""fig, ax = plt.subplots(figsize=(7.5, 2.8))
labels = ["model top 10%", "model top 10%\\n(within age year)", "age-only top 10%", "everyone else"]
vals = [Y.loc["gradient boosting", "top 10% realised change"], Y.loc["gradient boosting, within each age year", "top 10% realised change"],
        Y.loc["age only", "top 10% realised change"], Y.loc["gradient boosting", "other 90% realised change"]]
yy = np.arange(4)[::-1]
ax.barh(yy, np.array(vals) * 100, color=[ORANGE, ORANGE, MUTED, GRID], height=0.6)
for a, v in zip(yy, vals): ax.text(v * 100 + 3, a, f"{v:+.0%}", va="center", fontsize=9, color=INK)
ax.set_yticks(yy, labels); ax.set_xlabel("realised market-value change, summer 2024 → summer 2026", color=MUTED)
ax.set_title(f"Future-value picks among players aged ≤ 23 (n = {int(Y.n_players.iloc[0])})", loc="left", fontsize=10.5, color=INK); tidy(ax, "x")
plt.tight_layout(); plt.show()"""))
C.append(md("""**Reading it**
- The model ranks value changes **better than age alone**. The gain is small overall (+0.04 rank correlation) but its interval excludes zero.
- **It matters most for young players.** Among players aged 23 or under, the model's top 10% gained **about 2.65 times their value** in two years, while the rest gained about a third. The age-only top 10% gained about three-quarters, and the model's advantage remains when comparing players of the same age.
- Values fell 20% on average, because most players in the panel are past their peak. The panel only contains players who still have a Transfermarkt value two years later, so complete busts are under-represented."""))
C.append(md("""## 5 · Team needs, and a check against real signings
- **Needs:** for every club, its players in each position group are given a league percentile on four group-specific metrics (minutes-weighted). The club's weakest groups are its needs.
- **Check:** the scraped summer-2025 announcements give real signings by 68 English clubs. If our needs reflected what clubs actually try to fix, signings should fall in a club's two weakest groups more often than chance."""))
C.append(code("""s = r["needs_vs_signings"]
print(f"signings with a known position group: {s['signings']}; in the club's two weakest groups: {s['share_in_top2_needs']:.1%} "
      f"(chance {s['expected_by_chance']:.1%}, one-sided binomial p = {s['p']:.2f})")
R = s["rows"]; R.groupby("competition").apply(lambda d: pd.Series({"signings": len(d), "in top-2 needs": (d.need_rank <= 2).mean()})).round(2)"""))
C.append(md("""**Negative result.** Clubs' signings are **not** concentrated in the positions where our metrics say they are weakest (38% vs 36% by chance). The reasons could lie on either side:
- **The real reasons for signing aren't in the data:** departures, injuries, squad depth, a new manager's system, loans and youth signings.
- **Our measure is a partial view:** four on-ball metrics per position say nothing about pace, leadership or tactical fit.

So the needs analysis is a *description* of statistical weaknesses, not a model of how clubs recruit."""))
C.append(md("""## 6 · Two case studies (as of 1 July 2025, budget €25m)
- **Fit (league-adjusted):** the candidate's per-90 numbers are first translated into the buyer's league with the league coefficients from notebook 09. Then they are ranked against that league's players in the same group, on the club's two weakest metrics. `fit_own_league` is the unadjusted percentile in the candidate's own league, shown for comparison.
- **Leagues:** candidates only come from leagues whose median player value is at least 40% of the buying league's.
- **Quick fix:** age 25–30, ranked by fit.
- **Future value:** age 23 or under with fit ≥ 0.6, ranked by predicted two-year value growth. The model is fitted on data dated before summer 2025."""))
C.append(code("""for club, c in r["cases"].items():
    print(f"===== {club} ({c['needs'].competition.iloc[0]} {c['needs'].season.iloc[0]})")
    display(c["needs"][["group", "group_score", "weakest_metrics"]].rename(columns={"group_score": "club percentile"}).round(2))
    for need, d in c["shortlists"].items():
        for lens in ["quick fix", "future value"]:
            x = d[lens].copy(); x["value €m"] = (x.pop("value") / 1e6).round(1); x["age"] = x.age.round(1)
            x["pred. 2-yr value change"] = x.pop("pred_growth_2y").map(lambda v: f"{v:+.0%}" if pd.notna(v) else "")
            print(f"-- {need}: {lens}"); display(x.round(2))"""))
C.append(md("""## Summary
| | Result |
|---|---|
| Linked to Transfermarkt | 16,472 players (≥ 99% in the big five; 19–66% in smaller and non-European leagues) |
| Archetypes | 3–6 per position group, e.g. ball-playing vs aerial centre-backs, deep playmaker vs box-to-box carrier |
| "Athletic players decline faster" | **Only for wide players** (−8 points a year in threat after 29). Not overall, but athletic players drop out of regular football more often at every age |
| Value model (2024 → 2026) | Beats age-only (rank correlation +0.04, CI excludes 0). Young top-10% picks gained about 2.65× their value vs +35% for the rest |
| Needs vs real signings | No relation (38% vs 36% chance): statistical weaknesses don't explain who clubs sign |

**Limitations**
- No pace, physical or injury data.
- Transfermarkt values are crowd-sourced estimates, not fees.
- Candidate leagues are filtered by median player value. Fit is translated with the league coefficients (notebook 09), which are uncertain for leagues with few movers and validated only for shots and passing metrics, not for goals or defensive actions.
- The needs metrics are a small, hand-picked set per position."""))
nb = nbf.v4.new_notebook()
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "08_recruitment.ipynb"))
print("written")
