"""Generates 11_lsh_values.ipynb (LSH similar-player search + a market value for every player)."""
import os
import nbformat as nbf
md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell
R = {}          # reading texts, filled in after the run
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "nb11_text.py")).read()) if os.path.exists(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "nb11_text.py")) else None
r = lambda k: md(R.get(k, "**Reading it**\n- (to be written)"))
C = []
C.append(md("""# 11 · Similar players with LSH, and a market value for every player

**Question.** Transfermarkt has a market value for only about two thirds of our player-seasons (after linking; section 1), and for few players outside Europe. Can we give *every* player a value by looking at the players who play most like him? With ~70,000 player-seasons and 171 features, comparing every pair is 2.5 billion cosine similarities. We use **locality-sensitive hashing** (course topic: finding similar items) so that each query only looks at a few percent of the data.

**Method** (MMDS 3rd ed., section 3.7: random hyperplanes for cosine distance; our own numpy code in `panna/lsh.py`)
1. Each player-season's standardised profile *z* (summary + style tokens + passing network + xT, standardised within season) gets a **sketch**: one bit per random hyperplane *w*, bit = [w·z ≥ 0]. Two profiles at angle θ agree on a bit with probability p = 1 − θ/π.
2. The b·r bits are cut into **b bands of r rows**. Two profiles are *candidates* if all r bits agree in at least one band. P(candidate) = 1 − (1 − pʳ)ᵇ, the **S-curve**.
3. Candidates are re-ranked by exact cosine. The top k = 10 that have a Transfermarkt value are the neighbours.
4. **Value model:** log value ~ neighbours' mean log value + context (league × role × age-band mean, age, age², log minutes) + team quality (mean log value of the teammates, leaving the player out). It is fitted on spells that have a value, scored by 5-fold CV with folds by player, then applied to all spells. A spell missing an input (no birth date, or too few valued teammates) uses the richest model it has inputs for.

**Commands**
```bash
python3 -m panna.market      # link pannadata players to Transfermarkt (birth date + name, then name + club-season)
python3 -m panna.lsh         # ~5 min: index, benchmark, sweep, value model -> lsh_values.parquet, lsh_benchmark.pkl
```"""))
C.append(code("""import pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
from panna.download import PROCESSED as PROC
from panna import lsh
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
def tidy(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
res = pickle.load(open(f"{PROC}/lsh_benchmark.pkl", "rb"))
V = pd.read_parquet(f"{PROC}/lsh_values.parquet")
print(f"{len(V):,} player-seasons (reliable, main club, outfield, 2016/17-2025/26), {V.player_id.nunique():,} players")"""))

C.append(md("## 1 · Linking players to Transfermarkt"))
C.append(code("""L = pd.read_csv(f"{PROC}/tm_link.csv")
print(L.method.value_counts().to_dict(), "| linked players:", L.player_id.nunique())
cov = (V.assign(has=V.value.notna()).groupby("competition").agg(spells=("has", "size"), with_value=("has", "mean"))
       .sort_values("with_value"))
cov.round(2).T"""))
C.append(r("link"))

C.append(md("## 2 · Does the S-curve hold?"))
C.append(code("""cur = res["s_curve"]; b, r = lsh.B_BANDS, lsh.R_ROWS
x = np.linspace(-0.2, 1, 200)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(x, lsh.candidate_prob(x, b, r), color=MUTED, lw=2, label=f"theory 1-(1-p^{r})^{b}")
ax.scatter(cur.cos, cur.empirical, s=np.clip(cur.pairs / 50, 12, 80), color=BLUE, zorder=3, label="observed share of pairs that are candidates")
ax.set_xlabel("true cosine similarity of the pair"); ax.set_ylabel("P(candidate)"); tidy(ax); ax.legend(frameon=False, loc="upper left")
plt.tight_layout(); plt.show()
cur.round(3)"""))
C.append(r("scurve"))

C.append(md("## 3 · LSH vs exact search"))
C.append(code("""pd.Series(res["benchmark"]).to_frame("value")"""))
C.append(code("""sw = res["sweep"].sort_values("share of spells checked")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(sw["share of spells checked"] * 100, sw["recall@10"], "-o", color=BLUE)
for _, s in sw.iterrows():
    ax.annotate(f'{int(s.bands)}x{int(s.rows)}', (s["share of spells checked"] * 100, s["recall@10"]), textcoords="offset points",
                xytext=(6, -10), fontsize=8, color=MUTED)
ax.set_xlabel("% of all player-seasons checked per query"); ax.set_ylabel("recall@10 vs exact"); tidy(ax)
plt.tight_layout(); plt.show()
sw.round(3)"""))
C.append(r("bench"))

C.append(md("## 4 · Example queries"))
C.append(code("""P, Z = lsh.spells()                       # same rows, same order as V
assert (P.player_id.values == V.player_id.values).all()
idx = lsh.LSHIndex(Z)
def similar(name, team, season, k=8):
    i = P.index[(P.player_name == name) & (P.team_name == team) & (P.season == season)][0]
    nbr, s, nc = idx.query(i, k, exclude=(P.player_id == P.player_id[i]).values)
    print(f"{name} ({team} {season}): {nc:,} candidates checked of {len(P):,} ({nc / len(P):.1%})")
    return V.loc[nbr, ["player_name", "team_name", "competition", "season", "value", "value_est"]].assign(cosine=s.round(3))
similar("V. Gyökeres", "Sporting CP", "2023-2024")"""))
C.append(code("""similar("J. Gvardiol", "Manchester City", "2023-2024")"""))
C.append(r("examples"))

C.append(md("## 5 · A value for every player"))
C.append(code("""pd.Series(res["r2"]).rename("out-of-fold R² (log value)").to_frame().round(3)"""))
C.append(code("""print(res["coverage"]); res["tiers"].round(3)"""))
C.append(code("""has = V[V.value.notna() & V.value_est.notna()]
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(np.log10(has.value), np.log10(has.value_est), s=2, alpha=0.15, color=BLUE)
ax.plot([4.5, 8.5], [4.5, 8.5], color=MUTED, lw=1)
ax.set_xlabel("log10 Transfermarkt value"); ax.set_ylabel("log10 estimated value"); tidy(ax)
plt.tight_layout(); plt.show()"""))
C.append(r("value"))

C.append(md("## 6 · What the estimate adds: leagues without values, and the biggest gaps"))
C.append(code("""latest = V[V.season_start == 2024]
nov = latest[latest.value.isna()].sort_values("value_est", ascending=False)
print("Highest estimated values, 2024/25, players without a Transfermarkt value:")
nov[["player_name", "team_name", "competition", "age", "lineup_minutes", "value_est", "tier"]].head(15).round(1)"""))
C.append(code("""g = latest[latest.value.notna()].assign(ratio=lambda d: d.value_est / d.value)
big = g[g.competition.isin(["EPL", "La_Liga", "Serie_A", "Bundesliga", "Ligue_1"]) & (g.lineup_minutes >= 1500)]
cols = ["player_name", "team_name", "competition", "age", "value", "value_est", "ratio"]
print("Big five 2024/25: estimate far above value (plays like more expensive players)")
display(big.sort_values("ratio", ascending=False)[cols].head(10).round(2))
print("... and far below")
big.sort_values("ratio")[cols].head(10).round(2)"""))
C.append(r("gaps"))
C.append(r("summary"))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "11_lsh_values.ipynb"))
print("written")
