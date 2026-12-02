"""Team passing networks (course topic: graph clustering) and player network features.

    python3 networks.py           # builds data/processed/passes.parquet + network features (~1-2 min)

    from networks import load_passes, team_graph, modularity, spectral_communities, louvain_communities, load_network_features
    E = load_passes()                       # one row per (match, team, passer, receiver): completed passes
    G = team_graph(E, minutes, team_id)     # undirected weighted graph, weight = passes per 90 minutes played together
    spectral_communities(G)                 # our own spectral clustering (normalised Laplacian + our k-means)
    modularity(G, communities)              # our own modularity

Wyscout events have no receiver, so it is inferred: the receiver of an accurate pass is the player of the
team's next event in the same match half (within 10 seconds), if that is a different player of the same team.
"""
from __future__ import annotations

import json
import os

import networkx as nx
import numpy as np
import pandas as pd

from clustering import kmeans
from features import LEAGUES, OUT, RAW, load_features

PASS_EDGES = os.path.join(OUT, "passes.parquet")
NET_FEATURES = os.path.join(OUT, "network_features.parquet")
MIN_COMINUTES = 180          # two full matches together before a pair gets an edge
MIN_TEAM_MINUTES = 450       # players need this many minutes for the team to be a node
MAX_GAP_S = 10.0


# ---------------------------------------------------------------- pass receivers
def with_receivers(df: pd.DataFrame) -> pd.Series:
    """For a frame with match_id, period, t, team_id, player_id (sorted in time), return the receiver of each
    event (the player of the team's next event within MAX_GAP_S if it's a different player), else NaN."""
    g = df.groupby(["match_id", "period", "team_id"])
    nxt_player, nxt_t = g.player_id.shift(-1), g.t.shift(-1)
    ok = nxt_player.notna() & (nxt_player != df.player_id) & ((nxt_t - df.t) <= MAX_GAP_S) \
        & (df.player_id != 0) & (nxt_player != 0)
    return nxt_player.where(ok)


def infer_receivers(events: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame({
        "match_id": [e["matchId"] for e in events],
        "period": [e["matchPeriod"] for e in events],
        "t": [e["eventSec"] for e in events],
        "team_id": [e["teamId"] for e in events],
        "player_id": [e["playerId"] for e in events],
        "is_pass": [e["eventName"] == "Pass" for e in events],
        "accurate": [any(t["id"] == 1801 for t in e["tags"]) for e in events],
    }).sort_values(["match_id", "period", "t"], kind="stable").reset_index(drop=True)
    rec = with_receivers(df)                 # next event of the *same team* in the same match half
    ok = df.is_pass & df.accurate & rec.notna()
    p = df[ok].assign(receiver_id=rec[ok].astype(int))
    return p.groupby(["match_id", "team_id", "player_id", "receiver_id"]).size().rename("passes").reset_index()


def build_passes():
    parts = []
    for lg in LEAGUES:
        events = json.load(open(os.path.join(RAW, "events", f"events_{lg}.json")))
        n_acc = sum(e["eventName"] == "Pass" and any(t["id"] == 1801 for t in e["tags"]) for e in events)
        p = infer_receivers(events)
        print(f"  {lg}: receiver found for {p.passes.sum():,} of {n_acc:,} accurate passes ({p.passes.sum() / n_acc:.0%})")
        parts.append(p)
        del events
    E = pd.concat(parts, ignore_index=True)
    E.to_parquet(PASS_EDGES)
    return E


def load_passes() -> pd.DataFrame:
    if not os.path.exists(PASS_EDGES):
        build_passes()
    return pd.read_parquet(PASS_EDGES)


# ---------------------------------------------------------------- graphs
def co_minutes(minutes: pd.DataFrame, team_id: int) -> pd.Series:
    """Minutes each pair of players was on the pitch together for this team."""
    m = minutes[minutes.team_id == team_id]
    out = {}
    for _, g in m.groupby("match_id"):
        r = g[["player_id", "on", "off"]].to_numpy()
        for i in range(len(r)):
            for j in range(i + 1, len(r)):
                ov = min(r[i, 2], r[j, 2]) - max(r[i, 1], r[j, 1])
                if ov > 0:
                    key = (min(r[i, 0], r[j, 0]), max(r[i, 0], r[j, 0]))
                    out[key] = out.get(key, 0) + ov
    return pd.Series(out, dtype=float)


def team_graph(E: pd.DataFrame, minutes: pd.DataFrame, team_id: int, half: str | None = None,
               directed: bool = False, min_minutes: float | None = None, min_cominutes: float | None = None) -> nx.Graph:
    """Passing network of one team (optionally one half of its season).

    Nodes: players with >= MIN_TEAM_MINUTES (half of that for a half-season) for the team.
    Edge weight: completed passes between the two players per 90 minutes they played together.
    min_minutes / min_cominutes override the thresholds (for short samples such as a World Cup).
    """
    m = minutes[minutes.team_id == team_id]
    e = E[E.team_id == team_id]
    if half is not None:
        m = m[m.half == half]
        e = e[e.match_id.isin(m.match_id.unique())]
    need = min_minutes if min_minutes is not None else (MIN_TEAM_MINUTES if half is None else MIN_TEAM_MINUTES / 2)
    co_need = min_cominutes if min_cominutes is not None else (MIN_COMINUTES if half is None else MIN_COMINUTES / 2)
    tot = m.groupby("player_id").minutes.sum()
    nodes = set(tot.index[tot >= need])
    cm = co_minutes(m, team_id)
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(nodes)
    agg = e[e.player_id.isin(nodes) & e.receiver_id.isin(nodes)].groupby(["player_id", "receiver_id"]).passes.sum()
    for (a, b), n in agg.items():
        together = cm.get((min(a, b), max(a, b)), 0)
        if together < co_need:
            continue
        w = 90 * n / together
        if directed:
            G.add_edge(a, b, weight=w)
        elif G.has_edge(a, b):
            G[a][b]["weight"] += w
        else:
            G.add_edge(a, b, weight=w)
    for u, v, d in G.edges(data=True):
        d["distance"] = 1.0 / d["weight"]       # strong passing link = short distance (for betweenness)
    return G


# ---------------------------------------------------------------- our own modularity and spectral clustering
def modularity(G: nx.Graph, communities) -> float:
    """Newman modularity Q = 1/(2m) * sum_ij [A_ij - k_i k_j / (2m)] * delta(c_i, c_j), weighted."""
    nodes = list(G.nodes)
    idx = {n: i for i, n in enumerate(nodes)}
    A = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    k = A.sum(1)
    two_m = A.sum()
    c = np.empty(len(nodes), dtype=int)
    for ci, com in enumerate(communities):
        for n in com:
            c[idx[n]] = ci
    same = c[:, None] == c[None, :]
    return float(((A - np.outer(k, k) / two_m) * same).sum() / two_m)


def spectral_communities(G: nx.Graph, k: int | None = None, k_range=range(2, 6), seed: int = 0):
    """Spectral clustering on the normalised Laplacian L = I - D^-1/2 W D^-1/2 (Ng-Jordan-Weiss).

    The k smallest eigenvectors give each player a k-dimensional embedding; rows are normalised to unit
    length and clustered with our own k-means. If k is None, the k in k_range with the highest modularity wins.
    """
    nodes = [n for n in G.nodes if G.degree(n, weight="weight") > 0]
    W = nx.to_numpy_array(G.subgraph(nodes), nodelist=nodes, weight="weight")
    d = W.sum(1)
    Dm = np.diag(1 / np.sqrt(d))
    L = np.eye(len(nodes)) - Dm @ W @ Dm
    vals, vecs = np.linalg.eigh(L)
    best = None
    for kk in ([k] if k else k_range):
        U = vecs[:, :kk]
        U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        labels, _, _ = kmeans(U, kk, n_init=10, seed=seed)
        coms = [set(np.array(nodes)[labels == j]) for j in range(kk) if np.any(labels == j)]
        q = modularity(G.subgraph(nodes), coms)
        if best is None or q > best[1]:
            best = (coms, q)
    return best[0]


def louvain_communities(G: nx.Graph, seed: int = 0):
    return nx.community.louvain_communities(G, weight="weight", seed=seed)


# ---------------------------------------------------------------- player network features
def player_network_features(G: nx.Graph, Gd: nx.DiGraph) -> pd.DataFrame:
    strength = dict(G.degree(weight="weight"))
    total = sum(strength.values()) or 1
    btw = nx.betweenness_centrality(G, weight="distance", normalized=True)
    pr = nx.pagerank(Gd, weight="weight") if Gd.number_of_edges() else {n: 0 for n in G}
    clust = nx.clustering(G, weight="weight")
    out_s = dict(Gd.out_degree(weight="weight"))
    in_s = dict(Gd.in_degree(weight="weight"))
    rows = {}
    for n in G.nodes:
        o, i = out_s.get(n, 0), in_s.get(n, 0)
        rows[n] = {"net_strength_share": strength[n] / total, "net_betweenness": btw[n], "net_pagerank": pr.get(n, 0),
                   "net_clustering": clust[n], "net_give_share": o / (o + i) if o + i else 0.5}
    return pd.DataFrame.from_dict(rows, orient="index")


def build_network_features():
    F = load_features()
    E = load_passes()
    M = F.minutes
    teams = sorted(M.team_id.unique())
    full, halves = [], []
    for t in teams:
        df = player_network_features(team_graph(E, M, t), team_graph(E, M, t, directed=True))
        full.append(df.assign(team_id=t))
        for h in ("A", "B"):
            dh = player_network_features(team_graph(E, M, t, h), team_graph(E, M, t, h, directed=True))
            halves.append(dh.assign(team_id=t, half=h))
    full = pd.concat(full)
    halves = pd.concat(halves)
    # a player who changed teams: keep the team where he played most (the one in F.players)
    main_team = F.players.team_id
    full = full[full.index.isin(main_team.index) & (full.team_id == main_team.reindex(full.index).values)]
    halves = halves[halves.index.isin(main_team.index) & (halves.team_id == main_team.reindex(halves.index).values)]
    full.index.name = "player_id"
    halves = halves.rename_axis("player_id").set_index("half", append=True)
    full.drop(columns="team_id").to_parquet(NET_FEATURES)
    halves.drop(columns="team_id").to_parquet(NET_FEATURES.replace(".parquet", "_halves.parquet"))
    print(f"network features for {len(full):,} players ({len(teams)} teams)")


def load_network_features() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not os.path.exists(NET_FEATURES):
        build_network_features()
    return pd.read_parquet(NET_FEATURES), pd.read_parquet(NET_FEATURES.replace(".parquet", "_halves.parquet"))


if __name__ == "__main__":
    build_passes()
    build_network_features()
