"""Generate notebooks 01-06: the playing-style analyses rebuilt on pannadata (reads the caches of `python -m panna.style`).
The text cells marked READING are written from the executed results; regenerate and re-run after changing the code."""
import os
import sys

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SETUP = """import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 90)
from panna import style as ST
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
def tidy(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)
def title(ax, t): ax.set_title(t, loc="left", fontsize=10.5, color=INK)"""
HALVES = """H, F = ST.half_table()
G = ST.groups(F)
big5 = F.index[F.competition.isin(ST.BIG5)]
print(f"{len(F):,} outfield players with >= {ST.HALF_MIN} event minutes in both halves of their 2023/24 season "
      f"({F.competition.nunique()} leagues); big five: {len(big5):,}")"""


def write(name, cells):
    if len(sys.argv) > 1 and not any(name.startswith(a) for a in sys.argv[1:]):   # e.g. `python make_nb01_06.py 05`
        return
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, os.path.join(ROOT, name))


R = {}   # READING texts, written from the executed results
R.update({
"01_stability": """**Reading it**
- **Big five (1,411 players, about the old Wyscout size):** the summary profile finds the same player first **27.6%** of the time and in the top 5 **50.9%** (Wyscout 2017/18: 29.3% / 52.9%). The method replicates on a different provider, different seasons and different leagues.
- **All 37 leagues (8,268 players):** top-1 drops to 17%, but the median rank is 23 of 8,268: the player's other half is almost always in the closest 0.3%. A six times bigger pool simply holds more look-alikes.
- **Zone tokens alone are weaker (top-1 18%), and adding them to the summary does not help here** (25.8% vs 27.6%). 126 sparse token columns add noise in a half season; the 35 summary features already carry most of the style.""",
"02_k": """**Reading it:** PCA gives the lowest Davies-Bouldin index at every k, as on the Wyscout data. The lowest value is at k = 9, but only because k-means there splits off a **single outlier player** as its own cluster (smallest cluster above), which makes the index look good without describing a real style. Leaving that aside, k = 4 is best (roughly defenders / midfielders / attackers / wide players, too coarse for scouting) and **k = 8** is the next local minimum with no tiny clusters. We use **k = 8 on the PCA representation**, the same choice as on Wyscout.""",
"02_pca": """**Reading it:** PCA again makes clustering cleaner but slightly **hurts** identifying the same player (big five top-1 25.8% → 24.2%; all leagues 15.6% → 13.7%), the same finding as on Wyscout (29.3% → 26.8%). The small components PCA throws away carry individual detail. So: **PCA for clustering, full profiles for similarity search.**""",
"03_q": """**Reading it:** modularity is low (median ≈ 0.10, about 3 communities per team), the same as on Wyscout (≈ 0.09). Teams pass as one connected unit; a passing network is not a social network with clear groups. Our spectral clustering and Louvain find structure of the same strength (mean Q 0.100 vs 0.103).""",
"03_flank": """**Reading it:** the communities are **flank units**. Players in the same community are closer together across the pitch width than random groups of the same size in 87% of teams (average y spread 14.0 vs 16.7, CI of the difference −2.8 to −2.4).""",
"03_success": """**Reading it:** with 621 teams there is a small but significant **negative** relationship (r = −0.13, also within leagues): teams whose passing splits into separate groups collect slightly fewer points. The Wyscout version (98 teams) found r ≈ 0, which was simply too few teams to see an effect this size. It is a correlation, not a cause: weaker teams may also pass less between their units because they have the ball less.""",
"03_players": """**Reading it:** the hubs are deep playmakers and ball-playing centre-backs (Stöger at Bochum, Kirian Rodríguez, Rodri, Kroos, Højbjerg, Todibo), exactly who should connect a team. Bochum's Stöger stands out because Bochum routed almost everything through one player.""",
"03_stability": """**Reading it:** network features alone are weak identifiers (top-1 1%), but **adding them raises top-1 from 25.8% to 28.3%** in the big five (top-5 50.2% → 52.7%) and from 15.6% to 17.3% across all leagues. How a player is connected to team-mates carries information that counting actions does not, the same conclusion as on Wyscout (+3.7 points there).""",
"04_surface": """**Reading it:** values are tiny in a team's own half (≤ 0.007) and rise sharply in front of goal (0.31 in the best cell), as they should.""",
"04_players": """**Reading it**
- **Passing threat:** De Bruyne first, then creative full-backs and wing-backs (Dimarco, Alexander-Arnold, Trippier, Mittelstädt): the players known for progressing the ball into dangerous areas.
- **Carrying threat:** Doku, Vinícius Júnior, Dembélé, Mitoma, Garnacho, Grealish, the dribblers. On Wyscout carries added little because its "acceleration" events were rare; with Opta events carries are **25% of all xT added**, so dribblers are finally valued properly.
- **Receiving threat:** centre-forwards who get the ball in the box (Guirassy, Haaland, Schick, Núñez, Dovbyk).""",
"04_stability": """**Reading it:** the **full profile (summary + tokens + network + xT) is the best: big five top-1 29.3%, top-5 53.1%** (summary + tokens: 25.8% / 50.2%); all leagues 17.8% / 34.0%. xT adds a little on top of the network features, network features add more, and they combine. Remarkably, the big-five full profile lands at almost exactly the old Wyscout full profile (33.9% / 56.7%) minus a few points, on a different provider and season. This full profile is what the transfer tests use.""",
"05_moneyball": """**Reading it:** the lists are plausible, and some are striking in hindsight:
- **Kolo Muani (€95m to PSG) → Viktor Gyökeres** (Coventry, valued at €13m, similarity 0.86). Gyökeres joined Sporting that summer for about €20m, scored 40+ goals a season there and later moved to Arsenal for about €65m.
- **Højlund (€79.8m to Manchester United) → André Silva** (0.83); **Dembélé (€50m) → Václav Černý** (Twente, 0.84); **Van de Ven (€40m) → Nikolaou** (0.86); **Gonçalo Ramos (loan with obligation, valued at €50m) → Brian Brobbey** (Ajax, 0.88).
- Some fees were far above market value (Caicedo €116m vs €75m; Højlund €79.8m vs €45m; Doku €60m vs €28m), which raises the budget for alternatives.
- **Gvardiol (€90m to Manchester City) → Jeppe Felix** (Silkeborg, 0.85) and **Kim Min-Jae (€50m) → the same Felix** (0.88): ball-playing centre-backs look alike in style data even when their level is far apart.
- Some matches are poor (Bellingham's best is 0.65, Milinković-Savić's 0.57): unique profiles are hard to replace, which is itself useful information.

**Limitations:** similar style is not similar level (a Danish league player with the same style is not as good), which is why notebooks 07 and 08 add league strength and ageing.""",

"05_fees": """**Reading it:** **clubs pay for market value.** The Transfermarkt value alone explains 79% of the variance in log fees (81% with age); style adds nothing beyond it (R² +0.000 to +0.003; coefficient +0.04, 95% CI −0.00 to +0.08). Without the market value, context and style explain 47%. Fees sit close to the value (median fee / value 1.00; 0.89–1.15 by year). So the market value already prices in what style tells us, which is why the moneyball lists look for players whose *value* is low for their style.""",
"05_r2": """**Reading it:** **style adds real information about value.** Context alone explains 57% of the variance in log value (out of fold); adding the value of the 10 most similar players raises it to **65%**. Style neighbours alone explain 23%. On Wyscout the same comparison went 0.40 → 0.58 (in-sample, one season).""",
"05_mispricing": """**Reading it:** **yes.** Players the model called cheap kept their value over two years (median ratio 1.00), while the most "expensive" quintile lost 38% (0.62). Values fall on average because most players are past their peak. The effect holds after controlling for age and context, and it is **stronger with style** (slope −0.180 vs −0.154, non-overlapping CIs).

**Caveat:** part of this is regression to the mean (Transfermarkt values are noisy, so unusually low values tend to move up). Both models share that effect, so the extra predictive power of the style model is what counts.""",
"05_replacement": """**Reading it:** **clubs do replace like-for-like more than chance** on this larger sample: the most similar signing sits at the 22.6th percentile on average vs 26.2 for random signings by other clubs of the *same* league (p < 0.005, 6,476 departures), and is in the closest 1% of all players 7.6% of the time vs 5.3% by chance. The effect is modest: most of the time a club's signings are not stylistic copies of who left.

The closest cases are textbook replacements, each in the closest 0.03% of all players: **Lukaku → Dovbyk (Roma 2024), Morata → Sørloth (Atlético 2024), Demiral → Hien (Atalanta 2023), Danilo → Troost-Ekong (Udinese 2018)**.

The old Wyscout version (one window, ~100 departures) found no effect (p = 0.27); with 8 windows and all leagues the effect is clear.""",
})

R.update({
"01_sanity": """**Reading it:** the goal totals match the official 2023/24 numbers: Kane 36 (Bundesliga record season), Haaland 27, Mbappé 27, Lautaro Martínez 24, Bellingham 19, Salah 18. Players listed on the left have an average y of 25 and those on the right 74 (centre 50), which confirms the pitch orientation set in notebook 00. Salah's 75 is the right winger he is.""",
"01_neighbours": """**Reading it:** the neighbours make football sense, and they come from all over the world:
- **Rodri →** Gilmour, Xhaka, Modrić, Gündoğan: deep passing midfielders.
- **Saka →** Lamine Yamal first (0.87), then Bakayoko (PSV), Minteh, Rots: left-footed right wingers who cut inside.
- **Kane →** Lewandowski, Cristiano Ronaldo, Mitrović: penalty-box centre-forwards who also link play.
- **Wirtz →** Barco (River Plate), Gloukh (Salzburg), Almada (Atlanta), Musiala.
- **Saliba →** Koch, Beukema, Harwood-Bellis: ball-playing right-sided centre-backs.

A scout gets cheaper, lesser-known candidates from smaller leagues next to the famous names. Similar style is not similar level, which notebook 07 (league coefficients) addresses.""",
"02_styles": """**Reading it:** eight recognisable roles, found without using any position labels:
- **Central midfielders** (Lobotka, Cristante, Bruno Guimarães): many recoveries and passes into the final third.
- **Left full-backs** (Robertson, Mitchell, Emerson) and **right full-backs** (Di Lorenzo, Dalot, Porro): crosses and tackles, mirrored by side.
- **Strikers** (Solanke, Watkins, Zapata): aerials, shots and goals, few actions.
- **Right-sided** (Saliba, Tarkowski, Zabarnyi) and **left-sided centre-backs** (Van Dijk, Branthwaite, Mármol): clearances, long balls. Centre-backs split by side, as on Wyscout.
- **Left-side creators** (Gibbs-White, Bruno Fernandes, Son) and **right-side creators** (Ødegaard, Saka, Foden, Soulé): carries, dribbles, passes into the box.""",
"02_meaning": """**Reading it**
- Ward hierarchical clustering finds a similar structure (ARI above), so the result is not a k-means artefact.
- The clusters line up with the listed positions and sides from the lineups, which were never used to build them: full-back and centre-back clusters are 70–93% one side.
- **Honest caveat:** the silhouette is low (≈ 0.15), so playing styles are a **continuum** rather than separate groups, as on Wyscout (≈ 0.18). The clusters are a useful summary, but similarity search should work on the full profiles.""",
"06_found": """**Reading it**
- With the full profile, a same-size **club sample** finds the player's own rest-of-season profile in the top 5 for **26.5%** of cases (median rank 35 of 5,000–8,800). His **tournament** profile does so for only **5.9%** (median rank 217).
- So the team matters a lot: about four fifths of the identifiability is lost. But style does not vanish: a median rank of 217 of ~8,000 is still the closest 3% of players.
- The drop is about the same at all four tournaments. The old Wyscout version (World Cup 2018 only) found top-5 47% → 25%. Our pool is five times larger, so all rates are lower, and the relative drop is bigger.""",
"06_test": """**Reading it:** only about **21%** of players are found more easily from their tournament profile than from a same-size club sample (chance would be 50%), and the difference is highly significant for every feature set (Wilcoxon p < 10⁻¹⁰, 857 player-tournaments).""",
"06_retention": """**Reading it**
- **Travels with the player (retention ≥ 0.85):** where he plays up and down the pitch (`avg_x` 0.94), clearances, receiving threat in the box (`xt_received` 0.93), shot distance, dribbling, progressive carries, pass accuracy, shooting volume.
- **Partly team-dependent (0.75–0.85):** crossing, long balls, involvement (passes and actions per 90), and **which flank** he plays on (`avg_y` 0.78): players switch sides for their country.
- **Most team-dependent (< 0.7):** progressive passes, passing threat (`xt_pass`), recoveries, through balls (0.52). Creating chances by passing depends on team-mates' movement and the team's system.

So the **actions a player chooses and where he takes them** are his own; **how much the team plays through him and what his passes lead to** belong partly to the team. The same split as on Wyscout.""",
"06_who": """**Reading it:** the biggest changes are **players used in a different role** by their country. Mazraoui is a right-back at Ajax but played left-back for Morocco at the 2022 World Cup; Trippier played left wing-back for England at Euro 2020; Mæhle and Stryger Larsen are wing-backs for Denmark; Sabaly switched flanks for Senegal (as on Wyscout). The most stable players have the **same role in a similar system**: Laporte, Jordi Alba, Mbappé, Dembélé, Hakimi, Lamine Yamal, Rafael Leão. When a profile changes, it is usually because the role changed, which a scout can anticipate.""",
})


def reading(k):
    return md(R.get(k, "**Reading it:** (to be written from the results)"))


# ------------------------------------------------------------------ 01
write("01_profiles_and_stability.ipynb", [
    md("""# 01 · Player profiles and the stability test
Every outfield player-season becomes a **playing-style profile** (built in `panna/profiles.py`, see notebook 00 for the cleaning):
- **summary:** 25 counts per 90 event minutes (passes, progressive passes, crosses, dribbles, tackles, ...) and 10 ratios (pass accuracy, average pass length, average position x / y, ...)
- **tokens:** `action@zone` counts per 90: 14 action types × 9 pitch zones (third × lane)
- **network** (notebook 03) and **xT** (notebook 04) features

**The yardstick for every method: the stability test.** Each team's usable matches are split alternately into half A (1st, 3rd, 5th, ... match) and half B. From a player's half-A profile, can we pick out *his own* half-B profile among all players? A representation that captures a player's real style ranks him first. It needs no labels, so every later method (PCA, clustering, network and xT features) is scored the same way.

Season 2023/24 (calendar-year leagues: 2023), all 37 leagues with usable events. The **big-five** subset is about the size of the old Wyscout sample (five leagues, one season, 1,424 players), so the numbers can be compared.

```
python -m panna.style      # builds the split-half profiles (~5 min) and the caches for notebooks 03 and 06
```"""),
    code(SETUP),
    md("## 1 · Sanity checks\nMinutes and goals should match reality, and players listed on the left should have a low average y (0 = left touchline)."),
    code("""P = ST.profiles(2023, reliable=False)
P["goals"] = (P.goals_p90 * P.event_minutes / 90).round()
who = [("H. Kane", "Bayern München"), ("E. Haaland", "Manchester City"), ("Mohamed Salah", "Liverpool"), ("K. Mbappé", "Paris Saint-Germain"),
       ("L. Martínez", "Internazionale"), ("J. Bellingham", "Real Madrid")]
check = pd.concat([P[(P.player_name == n) & (P.team_name == t)] for n, t in who])
display(check[["player_name", "team_name", "competition", "lineup_minutes", "event_minutes", "goals", "listed_position", "avg_x", "avg_y"]].sort_values("goals", ascending=False))
R_ = P[P.reliable & (P.listed_side != "")]
display(R_.groupby(["listed_side"]).avg_y.describe()[["count", "mean", "25%", "75%"]].round(1))"""),
    reading("01_sanity"),
    md("## 2 · The baseline: how often is a player found from the other half of his season?"),
    code(HALVES + """
rows = []
for gname in ["summary", "tokens", "summary + tokens"]:
    for pool_name, pool in [("big five", big5), ("all 37 leagues", F.index)]:
        rows.append({"features": gname, "pool": pool_name, **ST.stability(H, G[gname], pool=pool)})
S1 = pd.DataFrame(rows).set_index(["features", "pool"])
display(S1.round(3))"""),
    md("""For comparison, the old Wyscout version (five leagues 2017/18, 1,424 players, summary + tokens): **top-1 29.3%, top-5 52.9%**."""),
    reading("01_stability"),
    md("## 3 · Most similar players (full season, all leagues)\nCosine similarity on the standardised summary + tokens profile; candidates from all 37 leagues."),
    code("""Z = ST.prep(F[G["summary + tokens"]])
for name, team in [("Rodri", "Manchester City"), ("B. Saka", "Arsenal"), ("H. Kane", "Bayern München"), ("F. Wirtz", "Bayer Leverkusen"), ("W. Saliba", "Arsenal")]:
    k = F.index[(F.player_name == name) & (F.team_name == team)]
    if len(k):
        print(f"\\n{name} ({team})"); display(ST.nearest(Z, k[0], F, k=6).reset_index(drop=True))"""),
    reading("01_neighbours"),
])

# ------------------------------------------------------------------ 02
write("02_clustering.ipynb", [
    md("""# 02 · Playing-style clustering (course topic: clustering)
Groups the reliable outfield players of 2023/24 (all 37 leagues, ≥ 900 event minutes) into playing styles with **our own k-means++** and **our own Davies-Bouldin index** (`panna/methods.py`), chooses the number of clusters, and checks whether the clusters mean anything.

Three representations:
- **raw:** per-90 counts and ratios + tokens per 90, standardised (volume and style mixed)
- **shares:** each token as a share of the player's tokens (style, not volume) + the summary, standardised
- **pca:** principal components of *shares* explaining 90% of the variance (from outside the course)"""),
    code(SETUP + """
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score
from panna.methods import kmeans, davies_bouldin
F = ST.profiles(2023)
F = F[~F.is_gk].copy(); F.index = ST.key(F)
Rp = ST.representations(F)
print(f"{len(F):,} players; PCA keeps {Rp['pca'].shape[1]} components of {Rp['shares'].shape[1]} features")"""),
    md("## 1 · Our implementations agree with scikit-learn"),
    code("""X = Rp["pca"].values
lab, C, inertia = kmeans(X, 8, n_init=5, seed=0)
sk = KMeans(8, n_init=5, random_state=0).fit(X)
print(f"k-means inertia: ours {inertia:,.0f}, scikit-learn {sk.inertia_:,.0f}; agreement (ARI) {adjusted_rand_score(lab, sk.labels_):.2f}")
print(f"Davies-Bouldin on the same labels: ours {davies_bouldin(X, lab):.4f}, scikit-learn {davies_bouldin_score(X, lab):.4f}")"""),
    md("## 2 · Representation and number of clusters"),
    code("""scans = {k: ST.scan_k(v, range(3, 13)) for k, v in Rp.items()}
fig, ax = plt.subplots(figsize=(8, 3.2))
for (k, s), c in zip(scans.items(), [MUTED, ORANGE, BLUE]):
    ax.plot(s.index, s.davies_bouldin, "-o", color=c, lw=2, ms=5, label=k)
ax.set_xlabel("number of clusters k", color=MUTED); ax.set_ylabel("Davies-Bouldin (lower = better)", color=MUTED)
title(ax, "Cluster quality by representation"); ax.legend(frameon=False); tidy(ax); plt.tight_layout(); plt.show()
display(pd.concat({k: s.davies_bouldin for k, s in scans.items()}, axis=1).round(3).T)
print("smallest cluster (pca):", scans["pca"].smallest_cluster.to_dict())"""),
    reading("02_k"),
    md("## 3 · The styles"),
    code("""K = 8
lab, C, _ = kmeans(Rp["pca"].values, K, n_init=10, seed=0)
labels = pd.Series(lab, index=F.index)
D = ST.describe(labels, F)
display(D)"""),
    reading("02_styles"),
    md("## 4 · Do the clusters mean anything?\nNone of these checks were used to build the clusters: listed position and side come from the lineups, not the events."),
    code("""from scipy.cluster.hierarchy import fcluster, linkage
rng = np.random.default_rng(0); sub = rng.choice(len(F), min(5000, len(F)), replace=False)
ward = fcluster(linkage(Rp["pca"].values[sub], "ward"), K, "maxclust")
print(f"Ward hierarchical clustering vs k-means (same {len(sub):,} players): ARI {adjusted_rand_score(lab[sub], ward):.2f}")
pos = ST.side_position(F)
ct = pd.crosstab(labels, pos, normalize="index")
ct = ct[ct.sum().sort_values(ascending=False).index[:10]]
display((ct * 100).round(0).astype(int))
from sklearn.metrics import silhouette_score
print(f"silhouette (k = {K}, pca, 5,000 players): {silhouette_score(Rp['pca'].values[sub], lab[sub]):.2f}")"""),
    reading("02_meaning"),
    md("## 5 · Does PCA help similarity search?\nThe stability test from notebook 01 (all leagues and big five), with the PCA fitted on full-season profiles and applied to both halves."),
    code(HALVES + """
cols = G["summary + tokens"]
ref = ST.prep(F[cols])
mu, V, k = ST.pca_fit(ref)
def pca_tf(Z):
    return pd.DataFrame((Z.values - mu.values) @ V.T, index=Z.index)
rows = []
for pool_name, pool in [("big five", big5), ("all 37 leagues", F.index)]:
    rows.append({"pool": pool_name, "representation": "summary + tokens", **ST.stability(H, cols, pool=pool)})
    rows.append({"pool": pool_name, "representation": f"PCA ({k} components)", **ST.stability(H, cols, pool=pool, transform=pca_tf)})
display(pd.DataFrame(rows).set_index(["pool", "representation"]).round(3))"""),
    reading("02_pca"),
])

# ------------------------------------------------------------------ 03
write("03_passing_networks.ipynb", [
    md("""# 03 · Passing networks (course topic: graph clustering)
For every team-season in 2023/24 (37 leagues), players are nodes and completed passes between two players, per 90 minutes they played together, are edge weights (`team_graph` in `panna/methods.py`). Nodes need ≥ 450 minutes for the team, pairs ≥ 180 minutes together.
- **Pass receivers:** Opta does not record them; the next event by a team-mate is the receiver (92–98% of completed passes get one, see notebook 00).
- **Communities:** Louvain (networkx) vs **our own spectral clustering** (normalised Laplacian + our k-means), scored with **our own modularity**.
- **Centrality → player features:** weighted betweenness (distance = 1 / weight), PageRank, strength share, clustering coefficient, give/receive share."""),
    code(SETUP + """
N = ST.team_networks()
print(f"{len(N):,} team networks, median {N.players.median():.0f} players per team")"""),
    md("## 1 · Communities in every team: Louvain vs our spectral clustering"),
    code("""display(N[["louvain_q", "spectral_q", "louvain_k", "spectral_k"]].describe().loc[["mean", "25%", "50%", "75%"]].round(3))
print(f"spectral modularity >= Louvain in {(N.spectral_q >= N.louvain_q).mean():.0%} of teams")
fig, ax = plt.subplots(figsize=(5, 4))
ax.scatter(N.louvain_q, N.spectral_q, s=10, color=BLUE, alpha=0.5); m = N[["louvain_q", "spectral_q"]].max().max()
ax.plot([0, m], [0, m], color=MUTED, ls="--", lw=1)
ax.set_xlabel("Louvain modularity", color=MUTED); ax.set_ylabel("our spectral modularity", color=MUTED)
title(ax, "One dot per team"); tidy(ax, "both"); plt.tight_layout(); plt.show()"""),
    reading("03_q"),
    md("## 2 · What the communities are: flank units?\nIf communities were random, their players would be spread across the pitch width like the whole team. Lower spread of average y inside communities = players on the same side."),
    code("""d = (N.y_spread_communities - N.y_spread_random).dropna()
print(f"average y spread inside Louvain communities {N.y_spread_communities.mean():.1f} vs random groups of the same sizes {N.y_spread_random.mean():.1f}")
print(f"communities tighter than random in {(d < 0).mean():.0%} of {len(d)} teams; mean difference {d.mean():.1f} (95% CI {np.percentile([d.sample(frac=1, replace=True, random_state=i).mean() for i in range(1000)], [2.5, 97.5]).round(1)})")"""),
    reading("03_flank"),
    md("## 3 · Is modularity related to success?"),
    code("""from scipy.stats import pearsonr
x = N.dropna(subset=["points_per_game"])
r, p = pearsonr(x.louvain_q, x.points_per_game)
# within league: demean both
w = x.assign(q=x.louvain_q - x.groupby("competition").louvain_q.transform("mean"), ppg=x.points_per_game - x.groupby("competition").points_per_game.transform("mean"))
r2, p2 = pearsonr(w.q, w.ppg)
print(f"all teams: r = {r:.2f} (p = {p:.3f}); within league: r = {r2:.2f} (p = {p2:.3f}), n = {len(x)}")
fig, ax = plt.subplots(figsize=(6, 3.4)); ax.scatter(w.q, w.ppg, s=10, color=BLUE, alpha=0.5)
ax.set_xlabel("modularity (relative to league mean)", color=MUTED); ax.set_ylabel("points per game (relative)", color=MUTED)
title(ax, "Passing structure vs results"); tidy(ax, "both"); plt.tight_layout(); plt.show()"""),
    reading("03_success"),
    md("## 4 · Player network features\nThe passing hubs (highest betweenness) and most-received players (PageRank), big five 2023/24."),
    code("""F = ST.profiles(2023); F = F[~F.is_gk & F.competition.isin(ST.BIG5)]
show = ["player_name", "team_name", "listed_position", "net_betweenness", "net_pagerank", "net_give_share"]
display(F.nlargest(10, "net_betweenness")[show].round(3))
display(F.nlargest(10, "net_pagerank")[show].round(3))"""),
    reading("03_players"),
    md("## 5 · Do network features improve similarity search?\nStability test (half-season networks use half the thresholds)."),
    code(HALVES + """
rows = []
for pool_name, pool in [("big five", big5), ("all 37 leagues", F.index)]:
    for g in ["network", "summary + tokens", "summary + tokens + network"]:
        rows.append({"pool": pool_name, "features": g, **ST.stability(H, G[g], pool=pool)})
display(pd.DataFrame(rows).set_index(["pool", "features"]).round(3))"""),
    reading("03_stability"),
])

# ------------------------------------------------------------------ 04
write("04_expected_threat.ipynb", [
    md("""# 04 · Expected threat (xT), a method from outside the course
**Idea (Karun Singh, 2018):** split the pitch into a 16 × 12 grid and learn, for every cell, the chance that having the ball there ends in a goal. A successful pass or carry from cell *z* to *z′* is worth **xT(z′) − xT(z)**.

$$xT(z) = s(z)\\,g(z) + m(z) \\sum_{z'} T(z \\to z')\\, xT(z')$$
- $s$, $m$: share of actions in *z* that are shots or moves; $g$: share of shots from *z* that are goals; $T$: share of moves from *z* that succeed and end in *z′*.

Solved by iteration (`fit_grid` in `panna/methods.py`). The grid is fitted **once**, on English seasons 2019/20–2023/24, and frozen for all leagues and seasons (`xt_grid_england_train.npy`). Carries are derived from the event sequence (the ball moves with the same player between two of his events), which Opta event data supports much better than the old Wyscout data."""),
    code(SETUP + """
grid = np.load(ST.GRID_PATH)
fig, ax = plt.subplots(figsize=(8, 4.5))
im = ax.imshow(grid, origin="lower", cmap="Blues", extent=[0, 100, 0, 100], aspect=0.68)
for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        v = grid[i, j]
        if v > 0.03: ax.text((j + .5) * 100 / grid.shape[1], (i + .5) * 100 / grid.shape[0], f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > grid.max() * .6 else INK)
ax.set_xlabel("x (attacking →)", color=MUTED); ax.set_ylabel("y", color=MUTED); title(ax, "xT surface (England-trained grid)")
plt.colorbar(im, ax=ax, shrink=0.8); plt.tight_layout(); plt.show()
print(f"own half max {grid[:, :8].max():.3f}; highest cell {grid.max():.3f}")"""),
    reading("04_surface"),
    md("## 2 · Who adds the most threat? (big five 2023/24, ≥ 900 event minutes)"),
    code("""F = ST.profiles(2023); F = F[~F.is_gk]
B5 = F[F.competition.isin(ST.BIG5)]
show = ["player_name", "team_name", "listed_position", "xt_pass_p90", "xt_carry_p90", "xt_received_p90"]
for c in ["xt_pass_p90", "xt_carry_p90", "xt_received_p90"]:
    print(c); display(B5.nlargest(8, c)[show].round(3))
print(f"carries' share of xT added from moves (all leagues): {F.xt_carry_p90.sum() / (F.xt_carry_p90.sum() + F.xt_pass_p90.sum()):.0%}")"""),
    reading("04_players"),
    md("## 3 · Does xT improve similarity search?"),
    code(HALVES + """
rows = []
for pool_name, pool in [("big five", big5), ("all 37 leagues", F.index)]:
    for g in ["xT", "summary + tokens", "summary + tokens + network", "full (summary + tokens + network + xT)"]:
        rows.append({"pool": pool_name, "features": g, **ST.stability(H, G[g], pool=pool)})
S4 = pd.DataFrame(rows).set_index(["pool", "features"])
display(S4.round(3))"""),
    reading("04_stability"),
])

# ------------------------------------------------------------------ 05
write("05_transfer_tests.ipynb", [
    md("""# 05 · Transfer tests: moneyball, value and replacements
Uses the **full profile** (summary + tokens + network + xT, the best in the stability test), **Transfermarkt market values on 1 July** and **transfer fees**, both from the public transfermarkt-datasets export (dcaribou; `players`, `player_valuations` and `transfers` files), linked to pannadata players in `panna/market.py`. A move gets the Transfermarkt transfer of the same player dated between 1 December before and 31 October of the window (closest to 1 July). 57% of the 8,151 moves 2017–2025 link (coverage is best for European leagues); 1,854 of them have a paid fee, others are free transfers, loans or unknown.

**Moves** are inferred from appearances: a player's main club (most minutes) changes between consecutive seasons, both spells reliable (≥ 900 event minutes). Split-season leagues only, so a "window" is the summer between two seasons. Profiles are always from the season *before* the move.

Questions:
1. **Moneyball:** for the most expensive 2023 moves, which players with a similar style cost a fraction?
2. **Does style explain market value, and does the market correct mispricing?**
3. **What do clubs pay for?** Fees vs market value and style.
4. **Replacement test:** when a club loses a player, does it sign someone similar?"""),
    code(SETUP),
    md("## 1 · Moneyball: cheaper players with the same style (summer 2023)\nFor every move with a price of €40m+ (the fee when one was paid, else the market value), the five most similar players aged 30 or under in the same broad role (CB, FB, CM, W, AM, ST) with a market value of at most **25% of that price**, from any league."),
    code("""MB = ST.moneyball(2023, min_value=40e6)
print(f"{MB.signing.nunique()} moves priced at €40m+ ({MB.drop_duplicates('signing')['fee €m'].notna().sum()} with a paid fee)")
pd.set_option("display.max_rows", 200)
display(MB[MB['rank'] <= 3].set_index(["signing", "from", "to", "fee €m", "value €m", "rank"]).round({"age": 1, "alt value €m": 1, "similarity": 3}))"""),
    reading("05_moneyball"),
    md("""## 2 · Does style explain market value?
Players in seasons 2018/19–2022/23 with a value on the following 1 July (all split-season leagues). Out-of-fold R² (5 folds by player) of log value from:
- **context:** leave-one-out mean log value of players in the same league × role × age band, age, age², log minutes
- **style:** mean log value of the player's 10 most similar players that season (full profile; never himself)
- **context + style**"""),
    code("""D = ST.value_panel(range(2019, 2024))
D["age2"] = D.age ** 2
specs = {"context": ["context", "age", "age2", "log_minutes"], "style neighbours only": ["style_neighbours"],
         "context + style": ["context", "age", "age2", "log_minutes", "style_neighbours"]}
res, preds = {}, {}
for k, cols in specs.items():
    res[k], preds[k] = ST.ols_cv(D, cols)
print(f"{len(D):,} player-seasons, {D.player_id.nunique():,} players")
display(pd.Series(res, name="out-of-fold R²").round(3).to_frame())"""),
    reading("05_r2"),
    md("""### Does the market correct mispricing?
The residual (actual − expected log value) says whether a player was cheap or expensive *for his context and style*. If the model captures something real, players it calls cheap should gain value over the next two years."""),
    code("""F2 = D.dropna(subset=["future"]).copy()
F2["growth"] = np.log(F2.future / F2.value)
rows = []
for k in ["context", "context + style"]:
    F2["resid"] = (F2.log_value - pd.Series(preds[k], index=D.index).loc[F2.index])
    F2["q"] = pd.qcut(F2.resid, 5, labels=["1 cheapest", "2", "3", "4", "5 most expensive"])
    g = F2.groupby("q", observed=True).growth
    rows.append(pd.Series(np.exp(g.median()), name=k))
    import statsmodels.formula.api as smf
    m = smf.ols("growth ~ resid + age + I(age**2) + context", data=F2).fit()
    print(f"{k}: growth on residual, controlling for age and context: slope {m.params['resid']:+.3f} (95% CI {m.conf_int().loc['resid', 0]:+.3f}, {m.conf_int().loc['resid', 1]:+.3f}), n = {len(F2):,}")
display(pd.concat(rows, axis=1).round(2).rename_axis("residual quintile").rename(columns=lambda c: f"median value ratio after 2 years ({c})"))"""),
    reading("05_mispricing"),
    md("""## 3 · What do clubs pay for?
Paid transfers 2018–2024 linked to a profile from the season before. Out-of-fold R² (5 folds by player) of the log fee from the market value, from context and style without the market value, and from both."""),
    code("""D2 = ST.value_panel(range(2018, 2025)); D2["age2"] = D2.age ** 2
P_, _ = ST.style_space(2017, 2024)
Mf = ST.with_fees(ST.moves(P_)); Mf = Mf[Mf.fee > 0]
FE = D2.merge(Mf[["player_id", "window", "fee", "team_name_to"]].rename(columns={"window": "year"}), on=["player_id", "year"])
FE["log_fee"] = np.log(FE.fee)
specs = {"market value": ["log_value"], "market value + age": ["log_value", "age", "age2"],
         "context + style (no market value)": ["context", "age", "age2", "log_minutes", "style_neighbours"],
         "market value + age + style": ["log_value", "age", "age2", "style_neighbours"],
         "market value + age + context + style": ["log_value", "age", "age2", "context", "log_minutes", "style_neighbours"]}
display(pd.Series({k: ST.ols_cv(FE, c, y="log_fee")[0] for k, c in specs.items()}, name="out-of-fold R² (log fee)").round(3).to_frame())
import statsmodels.formula.api as smf
m = smf.ols("log_fee ~ log_value + age + I(age**2) + style_neighbours", data=FE).fit()
print(f"{len(FE):,} paid transfers; log fee on log value: slope {m.params['log_value']:.2f}; style neighbours: {m.params['style_neighbours']:+.3f} "
      f"(95% CI {m.conf_int().loc['style_neighbours', 0]:+.3f}, {m.conf_int().loc['style_neighbours', 1]:+.3f})")
r = FE.fee / FE.value
print(f"median fee / market value: {r.median():.2f}; by year:", (FE.assign(r=r).groupby("year").r.median().round(2)).to_dict())"""),
    reading("05_fees"),
    md("""## 4 · Replacement test
For every player a club lost in a summer window 2017–2024 (where the club also signed at least one player with a profile): how close was the club's **most similar signing**, as a percentile of all players that season (0 = the closest)? Compared with the same number of signings drawn at random from other clubs' signings in the same window (500 draws)."""),
    code("""RT, summ = ST.replacement_test(range(2017, 2025), n_sim=200)
display(pd.Series(summ).to_frame("value").round(4))
display(RT.nsmallest(12, "percentile")[["window", "club", "sold", "to", "closest signing", "percentile", "signings"]].round(4))"""),
    reading("05_replacement"),
])

# ------------------------------------------------------------------ 06
write("06_player_or_team.ipynb", [
    md("""# 06 · Player or team? Club profiles vs World Cups and Euros
**Question:** how much of a player's style is the player himself, and how much comes from his team?

**Test:** at a tournament the same players play for a *different team* (their national side). For each player with ≥ 180 minutes at **World Cup 2018, Euro 2020, World Cup 2022 or Euro 2024** and a reliable club season before it (2017/18, 2020/21, 2021/22, 2023/24):
1. His club matches are split at random into a small sample **S** with the same minutes as his tournament, and the rest **R** (the target, ≥ 450 minutes).
2. Two queries try to find **R** among all reliable club profiles of that season (everyone else's full season + his own R):
   - **club sample S:** same team, same small sample size (the baseline)
   - **tournament T:** different team, same sample size
3. Three random splits per player. Features: summary, summary + tokens, and summary + tokens + xT (network features need a full squad over many matches, so they are left out here).

If style belonged entirely to the player, T would find R as often as S does."""),
    code(SETUP + """
from scipy.stats import wilcoxon
CT = ST.context_test()
Rk = CT["ranks"]
print(f"{Rk.player_id.nunique():,} players, {Rk.groupby(['tournament', 'player_id']).ngroups:,} player-tournaments; pool size {Rk.pool.min():,}–{Rk.pool.max():,}")"""),
    md("## 1 · How often is the player found?"),
    code("""s = Rk.groupby(["features", "query"]).agg(top1=("rank", lambda r: (r == 1).mean()), top5=("rank", lambda r: (r <= 5).mean()),
                                         median_rank=("rank", "median"), cases=("rank", "size"))
display(s.round(3))
t = Rk[Rk.features == "full without network"].groupby(["tournament", "query"]).agg(top5=("rank", lambda r: (r <= 5).mean()), median_rank=("rank", "median"))
display(t.unstack().round(3))"""),
    reading("06_found"),
    md("## 2 · Is the drop significant? (paired, per player)\nAverage log-rank over the three splits for each query; Wilcoxon signed-rank test."),
    code("""rows = []
for f, g in Rk.groupby("features"):
    w = g.assign(lr=np.log(g["rank"])).groupby(["tournament", "player_id", "query"]).lr.mean().unstack()
    st = wilcoxon(w["tournament"], w["club sample"])
    rows.append({"features": f, "players": len(w), "share found more easily at the tournament": (w["tournament"] < w["club sample"]).mean(), "Wilcoxon p": st.pvalue})
display(pd.DataFrame(rows).set_index("features").round(4))"""),
    reading("06_test"),
    md("""## 3 · Which features belong to the player, and which to the team?
For each feature, the correlation across players between R and the club sample S, and between R and the tournament T. **Retention** = corr(R, T) / corr(R, S): about 1 means the feature travels with the player, near 0 means it depends on the team. Only features reliable in a small club sample (corr(R, S) ≥ 0.5) are shown; zone tokens are left out."""),
    code("""Pf = CT["profiles"]; Pf = Pf[Pf.seed == 0]
feats = [c.split("|", 1)[1] for c in Pf.columns if c.startswith("R|") and not c.startswith("R|tok:")]
rows = []
for f in feats:
    r_, s_, t_ = Pf[f"R|{f}"].astype(float), Pf[f"S|{f}"].astype(float), Pf[f"T|{f}"].astype(float)
    ok = r_.notna() & s_.notna() & t_.notna()
    if ok.sum() < 100: continue
    cs, ct = r_[ok].corr(s_[ok]), r_[ok].corr(t_[ok])
    rows.append({"feature": f, "corr(R, club sample)": cs, "corr(R, tournament)": ct, "retention": ct / cs})
RT = pd.DataFrame(rows).set_index("feature")
RT = RT[RT["corr(R, club sample)"] >= 0.5].sort_values("retention", ascending=False)
display(RT.round(2))"""),
    reading("06_retention"),
    md("## 4 · Who changes most, and who stays the same?\nCosine similarity of each player's tournament profile and his same-size club sample to his rest-of-season profile (summary + tokens + xT, first split)."),
    code("""cols = [c.split("|", 1)[1] for c in Pf.columns if c.startswith("R|")]
def M(q): return Pf[[f"{q}|{c}" for c in cols]].astype(float).set_axis(cols, axis=1)
Rm, Sm, Tm = M("R"), M("S"), M("T")
mu, sd = Rm.mean(), Rm.std().replace(0, 1)
z = lambda X: ((X - mu) / sd).fillna(0).values
from panna.methods import _unit
cos = lambda A, B: (_unit(z(A)) * _unit(z(B))).sum(1)
W = Pf[["tournament", "player_name", "club", "listed_position", "t_minutes"]].assign(club_sample=cos(Sm, Rm), tournament=cos(Tm, Rm))
W["change"] = W.club_sample - W.tournament
print("Biggest change (tournament much less like his club self than a same-size club sample):")
display(W.nlargest(10, "change").round(2))
print("Most stable:"); display(W.nlargest(10, "tournament").round(2))"""),
    reading("06_who"),
])
print("written")
