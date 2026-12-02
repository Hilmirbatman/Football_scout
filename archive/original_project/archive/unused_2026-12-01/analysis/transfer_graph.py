"""Where should a small club shop? The transfer market as a graph (course topic: mining social-network graphs).

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/transfer_graph.py   (after transfer_crosscheck.py)
        -> results/transfer_graph.pkl, transfer_markets.csv

1. Graph. Vertices = the 37 leagues. Every main-club change in pannadata 2016-2025 (new club within 270 days, any
   minutes) between two DIFFERENT leagues adds 1 to the weight of the undirected edge {league A, league B}.
   Binary graph for the structural checks: an edge where at least MIN_EDGE moves happened.
2. Locality (lecture week 7): is P(X ~ Z | X ~ Y, Y ~ Z) well above the edge density? If so, the market behaves like
   a social network (it has communities) rather than a random graph.
3. Communities: Girvan-Newman (edge betweenness, divisive; the level with the highest modularity), Louvain, and our own
   spectral clustering (normalised Laplacian + k-means). Modularity Q (our own implementation) for all three.
   Betweenness centrality of each league = how often it sits on the shortest route between two others
   ("stepping-stone" leagues).
4. Markets. For the 11,412 analysed moves (reliable source spell): is a league's export better or cheaper than
   comparable moves? OLS with destination league, position group, age, age^2, previous minutes share and season:
     success  = residual of the player's share of his new club's minutes, averaged by SOURCE league
     quality  = residual of his plus-minus at the new club (xG/90, net)
     price    = residual of log price (Transfermarkt fee where a fee was paid, else his market value at the move)
   attention = share of all moves INTO the league's community peers vs everyone: computed as the number of different
   leagues that bought from it, and the share of its exports bought by clubs from the buyer's (Danish) community.
5. The Danish view: where Superliga clubs actually buy (source-league shares), FCK / Midtjylland / Brondby vs the rest.
"""
import os
import pickle
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from panna.download import PROCESSED
from panna.methods import modularity, spectral_communities, louvain_communities

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
MIN_EDGE = 20
BIG3_DK = ["København", "Midtjylland", "Brøndby"]

# ---------------------------------------------------------------- 1. all moves -> graph
P = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"),
                    columns=["player_id", "team_id", "team_name", "competition", "season_start", "window",
                             "main_club", "first_date", "last_date"])
P = P[(P.window == "main") & P.main_club.astype(bool)].copy()
P["first_date"], P["last_date"] = pd.to_datetime(P.first_date), pd.to_datetime(P.last_date)
P = P.sort_values(["player_id", "first_date"])
n = P.groupby("player_id").shift(-1)
ok = (n.team_id != P.team_id) & n.team_id.notna() & ((n.first_date - P.last_date).dt.days < 270)
A = pd.DataFrame({"src": P.competition[ok].values, "dst": n.competition[ok].values,
                  "src_team": P.team_name[ok].values, "dst_team": n.team_name[ok].values,
                  "season": n.season_start[ok].values})
print(f"moves: {len(A)}, between leagues: {(A.src != A.dst).sum()}")
X = A[A.src != A.dst]
W = X.assign(a=np.minimum(X.src, X.dst), b=np.maximum(X.src, X.dst)).groupby(["a", "b"]).size()
G = nx.Graph()
G.add_nodes_from(sorted(set(A.src) | set(A.dst)))
for (a, b), w in W.items():
    G.add_edge(a, b, weight=float(w))
Gb = nx.Graph()
Gb.add_nodes_from(G.nodes)
Gb.add_edges_from((a, b) for a, b, d in G.edges(data=True) if d["weight"] >= MIN_EDGE)
print(f"graph: {G.number_of_nodes()} leagues, {G.number_of_edges()} weighted edges; binary (>= {MIN_EDGE} moves): "
      f"{Gb.number_of_edges()} edges, density {nx.density(Gb):.3f}")

# ---------------------------------------------------------------- 2. locality (lecture: two-step paths that close)
closed = open_ = 0
for y in Gb.nodes:
    for x, z in combinations(list(Gb.neighbors(y)), 2):
        closed += Gb.has_edge(x, z)
        open_ += not Gb.has_edge(x, z)
m, nn = Gb.number_of_edges(), Gb.number_of_nodes()
p_random = (m - 2) / (nn * (nn - 1) / 2 - 2)
p_obs = closed / (closed + open_)
print(f"locality: P(X~Z | X~Y~Z) = {p_obs:.3f} vs random {p_random:.3f}")

# ---------------------------------------------------------------- 3. communities
res = {}
gn_best = None
for level in nx.community.girvan_newman(Gb):
    coms = [set(c) for c in level]
    q = modularity(G, coms)
    if gn_best is None or q > gn_best[1]:
        gn_best = (coms, q)
    if len(coms) >= 12:
        break
res["Girvan-Newman (binary, best level)"] = gn_best
lv = louvain_communities(G, seed=0)
res["Louvain (weighted)"] = ([set(c) for c in lv], modularity(G, lv))
sp = spectral_communities(G, k_range=range(2, 9))
res["spectral, own (weighted)"] = (sp, modularity(G, sp))
for k, (coms, q) in res.items():
    print(f"\n{k}: {len(coms)} communities, modularity {q:.3f}")
    for c in sorted(coms, key=len, reverse=True):
        print("   ", sorted(c))
bet = pd.Series(nx.betweenness_centrality(Gb)).sort_values(ascending=False)
print("\nbetweenness (stepping-stone leagues):\n", bet.head(10).round(3).to_string())
deg = pd.Series(dict(G.degree(weight="weight")))
COM = {lg: i for i, c in enumerate(sorted(res["Louvain (weighted)"][0], key=len, reverse=True)) for lg in c}

# ---------------------------------------------------------------- 4. markets: success / quality / price by source league
mv = pd.read_csv(os.path.join(HERE, "transfer_crosscheck_moves.csv"), dtype={"player_id": str})
V = pd.read_parquet(os.path.join(PROCESSED, "lsh_values.parquet"), columns=["player_id", "competition", "season_start", "value_best"])
V["player_id"] = V.player_id.astype(str)
V = V.groupby(["player_id", "competition", "season_start"]).value_best.max()
mv["value_at_move"] = V.reindex(list(zip(mv.player_id, mv.competition, mv.season_start))).values
mv["price"] = np.where(mv.tm_type == "paid", mv.fee, mv.value_at_move)
mv["log_price"] = np.log(mv.price.where(mv.price > 0))
base = "C(d_competition) + C(group) + age + I(age**2) + minutes_share + C(d_season_start)"
out = {}
for y, extra in [("d_minutes_share", ""), ("d_net", " + net_src"), ("log_price", "")]:
    D = mv.dropna(subset=[y, "age", "minutes_share"] + (["net_src"] if extra else []))
    fit = smf.ols(f"{y} ~ {base}{extra}", D).fit()
    out[y] = fit.resid.groupby(D.competition).agg(["mean", "sem", "size"])
Mk = pd.DataFrame({"exports": out["d_minutes_share"]["size"],
                   "success_resid": out["d_minutes_share"]["mean"], "success_se": out["d_minutes_share"]["sem"],
                   "quality_resid": out["d_net"]["mean"], "quality_se": out["d_net"]["sem"],
                   "price_resid": out["log_price"]["mean"], "price_se": out["log_price"]["sem"]})
Mk["median_price_m"] = mv.groupby("competition").price.median() / 1e6
Mk["buyer_leagues"] = X.groupby("src").dst.nunique()
Mk["community"] = Mk.index.map(COM)
Mk["betweenness"] = bet
dk_com = COM["Danish_Superliga"]
to_dk_com = X.assign(c=X.dst.map(COM)).groupby("src").c.apply(lambda s: (s == dk_com).mean())
Mk["share_sold_to_DK_bloc"] = to_dk_com
# points: quality residual (xG/90) x calibration 0.4 x 24.75 points per xG/90 per 38 matches (analysis/defence_check.py)
Mk["points_per_38_vs_comparable"] = Mk.quality_resid * 0.4 * 24.75
Mk["price_vs_comparable_pct"] = (np.exp(Mk.price_resid) - 1) * 100
pd.set_option("display.width", 230)
cols = ["exports", "community", "success_resid", "quality_resid", "points_per_38_vs_comparable", "price_vs_comparable_pct",
        "median_price_m", "buyer_leagues", "share_sold_to_DK_bloc", "betweenness"]
print("\nsource-league markets (residuals vs comparable moves into the same league, same position/age/minutes):\n",
      Mk.sort_values("success_resid", ascending=False)[cols].round(3).to_string())

# ---------------------------------------------------------------- 5. where Danish clubs buy
dk = A[(A.dst == "Danish_Superliga") & (A.src != A.dst)].copy()
dk["buyer"] = np.where(dk.dst_team.isin(BIG3_DK), "FCK / Midtjylland / Brøndby", "other Superliga clubs")
DK = dk.groupby("buyer").src.value_counts(normalize=True).unstack(0).fillna(0).round(3)
DK["n_all"] = dk.src.value_counts()
print(f"\nDanish Superliga signings from other leagues: {len(dk)} (domestic moves: "
      f"{((A.dst == 'Danish_Superliga') & (A.src == 'Danish_Superliga')).sum()})\n", DK.sort_values("n_all", ascending=False).head(15).to_string())

Mk.to_csv(os.path.join(HERE, "transfer_markets.csv"))
pickle.dump({"edges": W, "locality": (p_obs, p_random), "communities": res, "betweenness": bet, "markets": Mk,
             "danish_sources": DK, "min_edge": MIN_EDGE}, open(os.path.join(HERE, "transfer_graph.pkl"), "wb"))
