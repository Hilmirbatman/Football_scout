"""Generates 12_pressing.ipynb (StatsBomb pressures, linked to pannadata, predicted for every player)."""
import os
import nbformat as nbf
md = nbf.v4.new_markdown_cell; code = nbf.v4.new_code_cell
HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
if os.path.exists(os.path.join(HERE, "nb12_text.py")):
    exec(open(os.path.join(HERE, "nb12_text.py")).read())
r = lambda k: md(R.get(k, "**Reading it**\n- (to be written)"))
C = []
C.append(md("""# 12 · Pressing: StatsBomb pressures for every player

**Question.** Pressing (closing down the ball carrier) is central to modern recruitment, but Opta's event data in pannadata has no pressure events: a pressure is an off-ball action, and only StatsBomb logs it. StatsBomb's free data covers some competitions only. Can we (1) attach measured pressing to the pannadata players those matches cover, and (2) predict it for all 71,580 player-seasons from the Opta profile?

**Data.** All 2,651 men's matches of StatsBomb open data (github.com/statsbomb/open-data, read 2026-11-24): the full 2015/16 Premier League, La Liga, Serie A, Bundesliga and Ligue 1, Barcelona's La Liga matches 2004–2021, PSG 2021–23, Leverkusen 2023/24, World Cups 2018/22, Euros 2020/24, Copa América 2024, AFCON 2023, MLS 2023 (a few matches) and older single matches. Event files (≈ 9 GB) were streamed and never stored; only per player-match tables are kept (`sb_player_match.parquet`, ≈ 75,000 rows).

**Method**
1. **Measures** per player and match (`panna/statsbomb.py`): minutes, from kick-off, substitution and red-card events (the lineup position spans are unreliable); pressures, by third; counterpresses; *regains* (the team wins the ball within 5 s of the pressure); passes under pressure. **Possession-adjusted** pressures scale each match by 0.5 / (1 − own possession), so players of dominant teams, who have fewer chances to press, are not penalised.
2. **Link** to pannadata through shared matches: same date (±1 day) and team names, then the player sharing most name words (accents, particles like *de*/*van* and very common first names ignored), minutes as tie-break. A StatsBomb player gets the pannadata id he is matched to in ≥ 60% of his linked matches. Each match is attached to the player's club season that covers its date; tournament matches go to the season that just ended, and are kept apart from club matches.
3. **Prediction** of each measure from the 171-feature pannadata profile (the same profile as notebooks 05 and 11), out of fold with folds by player: position mean (baseline), **LSH neighbours** (the 10 most similar measured seasons of *other* players, via notebook 11's index), and **ridge regression**.

**Commands**
```bash
python3 -m panna.statsbomb                                   # ~20 min, streams all matches
python3 -c "from panna.statsbomb import link; link()"       # -> sb_link.csv, sb_match_link.csv
python3 -m panna.pressing                                    # ~1 min -> pressing.parquet, pressing_results.pkl
```"""))
C.append(code("""import pickle, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
from panna.download import PROCESSED as PROC
from panna.pressing import TARGETS, r2
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
def tidy(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
res = pickle.load(open(f"{PROC}/pressing_results.pkl", "rb"))
X = pd.read_parquet(f"{PROC}/pressing.parquet")        # one row per notebook-11 player-season
A = res["measured"]                                      # measured player-seasons (club / international)
print(f"StatsBomb: {res['matches']:,} matches, {res['players_sb']:,} players; linked to pannadata: {res['players_linked']:,} players")
print(f"measured player-seasons (>= 270 StatsBomb minutes): club {(~A.intl).sum():,}, international {A.intl.sum():,}")"""))

C.append(md("## 1 · Which StatsBomb matches reach our player-seasons"))
C.append(code("""bc = res["by_comp"]
bc[bc.matches >= 6].sort_values(["attached", "matches"], ascending=False).round(2)"""))
C.append(r("link"))

C.append(md("## 2 · Are the measures stable?\nSplit-half reliability: each spell's matches are split into odd and even, the measure is computed on both halves, and the halves are correlated (spells with ≥ 540 StatsBomb minutes). This is the ceiling for any prediction."))
C.append(code("""rel = pd.DataFrame(res["reliability"], index=["split-half r", "spells"]).T
cvi = pd.DataFrame(res["club_vs_intl"], index=["club vs international r", "players"]).T
rel.join(cvi).round(3)"""))
C.append(r("reliability"))

C.append(md("## 3 · Who presses most (measured, club matches)"))
C.append(code("""cols = ["p_player_name", "p_team_name", "p_season", "p_listed_position", "minutes", "press90", "padj90", "att_share", "regain_rate"]
M = A[~A.intl & (A.minutes >= 900)]
print(f"{len(M):,} club seasons with >= 900 StatsBomb minutes; top 12 by possession-adjusted pressures per 90")
M.sort_values("padj90", ascending=False)[cols].head(12).round(2)"""))
C.append(code("""fig, ax = plt.subplots(figsize=(7, 3.6))
g = M.assign(pos=M.p_listed_position.fillna("?")).groupby("pos")
order = g.padj90.median().sort_values().index
ax.boxplot([g.get_group(p).padj90 for p in order], vert=False, labels=order, widths=0.5,
           medianprops=dict(color=BLUE, lw=2), flierprops=dict(markersize=2, markeredgecolor=MUTED))
ax.set_xlabel("possession-adjusted pressures per 90 (club, StatsBomb)"); tidy(ax)
plt.tight_layout(); plt.show()"""))
C.append(r("who"))

C.append(md("## 4 · Can the Opta profile predict pressing?"))
C.append(code("""tab = {k: pd.DataFrame(v).T.rename(columns={"base": "position mean", "ridge": "ridge", "lsh": "LSH neighbours"}) for k, v in res["r2"].items()}
pd.concat(tab, axis=1).round(3)"""))
C.append(code("""o = res["oof"][False]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
for ax, m, c in zip(axs, ["ridge", "lsh"], [BLUE, ORANGE]):
    ax.scatter(o[f"padj90_{m}"], o.padj90, s=5, alpha=0.4, color=c)
    ax.plot([0, 45], [0, 45], color=MUTED, lw=1)
    ax.set_title(f"{'ridge' if m == 'ridge' else 'LSH neighbours'}: R² {r2(o.padj90.values, o[f'padj90_{m}'].values):.2f}", fontsize=10)
    ax.set_xlabel("predicted (out of fold)"); tidy(ax)
axs[0].set_ylabel("measured adj. pressures / 90")
plt.tight_layout(); plt.show()
print("blend of ridge and LSH (out of fold R², padj90):",
      {w: round(r2(o.padj90.values, w * o.padj90_ridge.values + (1 - w) * o.padj90_lsh.values), 3) for w in (1, 0.8, 0.5, 0)})"""))
C.append(r("predict"))

C.append(md("## 5 · What in the Opta profile signals pressing"))
C.append(code("""c = res["coefs"]["padj90"]
pd.concat([c.tail(10)[::-1].rename("more pressing").reset_index(), c.head(10).rename("less pressing").reset_index()], axis=1).round(2)"""))
C.append(r("coefs"))

C.append(md("## 6 · Pressing for every player"))
C.append(code("""big5 = ["EPL", "La_Liga", "Serie_A", "Bundesliga", "Ligue_1"]
L = X[(X.season_start == 2024) & X.competition.isin(big5) & (X.lineup_minutes >= 1500)]
show = ["player_name", "team_name", "listed_position", "age", "padj90_est", "att_share_est", "regain_rate_est", "value_best"]
print(f"every player-season has an estimate: {X.padj90_est.notna().sum():,} of {len(X):,}")
print("Big five 2024/25 (>= 1,500 min): highest predicted possession-adjusted pressures per 90")
display(L.sort_values("padj90_est", ascending=False)[show].head(10).round(2))
print("... forwards: most pressing")
F = L[L.listed_position.str.contains("Forward|Striker", na=False)]
F.sort_values("padj90_est", ascending=False)[show].head(10).round(2)"""))
C.append(code("""# out-of-fold predictions for one club: Leverkusen (2015/16 and 2023/24 seasons; each player predicted by models fitted without him)
lev = o[o.p_team_name.str.contains("Leverkusen", na=False) & (o.minutes >= 900)]
lev[["p_player_name", "minutes", "padj90", "padj90_ridge", "padj90_lsh"]].sort_values("padj90", ascending=False).round(1)"""))
C.append(r("everyone"))
C.append(r("summary"))

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(HERE, "..", "12_pressing.ipynb"))
print("written")
