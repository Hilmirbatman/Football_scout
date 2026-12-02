"""Method functions shared with the original Wyscout pipeline (now in old/), copied here unchanged so that panna/
does not depend on the old code: pitch distance, our own k-means and Davies-Bouldin, passing networks, and the
expected-threat (xT) grid.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

NX, NY = 16, 12              # xT grid (cells along the pitch, across the pitch)
MIN_COMINUTES = 180          # two full matches together before a pair gets an edge
MIN_TEAM_MINUTES = 450       # players need this many minutes for the team to be a node


# ---------------------------------------------------------------- from features.py (Wyscout pipeline, now in old/)
def dist_to_goal(x, y):
    """Distance in metres to the centre of the opponent goal (pitch ~105 x 68 m)."""
    return np.hypot((100 - x) * 1.05, (50 - y) * 0.68)


# ---------------------------------------------------------------- from clustering.py (Wyscout pipeline, now in old/)
def _kmeanspp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    centres = [X[rng.integers(len(X))]]
    d2 = ((X - centres[0]) ** 2).sum(1)
    for _ in range(1, k):
        c = X[rng.choice(len(X), p=d2 / d2.sum())]      # far-away points are more likely to be picked
        centres.append(c)
        d2 = np.minimum(d2, ((X - c) ** 2).sum(1))
    return np.array(centres)


def _kmeans_once(X, k, rng, max_iter=300, tol=1e-6):
    C = _kmeanspp_init(X, k, rng)
    for _ in range(max_iter):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
        labels = d.argmin(1)
        newC = np.array([X[labels == j].mean(0) if np.any(labels == j) else C[j] for j in range(k)])
        shift = ((newC - C) ** 2).sum()
        C = newC
        if shift < tol:
            break
    d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)
    labels = d.argmin(1)
    return labels, C, float(d[np.arange(len(X)), labels].sum())


def kmeans(X: np.ndarray, k: int, n_init: int = 10, seed: int = 0):
    """k-means with k-means++ initialisation; best of n_init runs by inertia. Returns (labels, centres, inertia)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        res = _kmeans_once(X, k, rng)
        if best is None or res[2] < best[2]:
            best = res
    return best


def assign(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(2).argmin(1)


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean over clusters of the worst (S_i + S_j) / M_ij ratio. Lower is better."""
    ks = np.unique(labels)
    C = np.array([X[labels == j].mean(0) for j in ks])
    S = np.array([np.linalg.norm(X[labels == j] - C[i], axis=1).mean() for i, j in enumerate(ks)])
    M = np.linalg.norm(C[:, None] - C[None], axis=2)
    np.fill_diagonal(M, np.inf)
    return float(np.mean(np.max((S[:, None] + S[None]) / M, axis=1)))


# ---------------------------------------------------------------- from networks.py (Wyscout pipeline, now in old/)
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


# ---------------------------------------------------------------- from xt.py (Wyscout pipeline, now in old/)
def _cell(x, y):
    cx = np.clip((np.asarray(x) / 100 * NX).astype(int), 0, NX - 1)
    cy = np.clip((np.asarray(y) / 100 * NY).astype(int), 0, NY - 1)
    return cy, cx


def fit_grid(A: pd.DataFrame, n_iter: int = 100, tol: float = 1e-8) -> np.ndarray:
    sy, sx = _cell(A.x0, A.y0)
    ey, ex = _cell(A.x1, A.y1)
    start = sy * NX + sx
    end = ey * NX + ex
    n = NX * NY
    is_shot = (A.kind == "shot").to_numpy()
    shots = np.bincount(start[is_shot], minlength=n)
    goals = np.bincount(start[is_shot & A.goal.to_numpy()], minlength=n)
    moves = np.bincount(start[~is_shot], minlength=n)
    total = shots + moves
    s = np.divide(shots, total, out=np.zeros(n), where=total > 0)
    m = np.divide(moves, total, out=np.zeros(n), where=total > 0)
    g = np.divide(goals, shots, out=np.zeros(n), where=shots > 0)
    ok = (~is_shot) & A.success.to_numpy()
    T = np.zeros((n, n))
    np.add.at(T, (start[ok], end[ok]), 1)
    T = np.divide(T, moves[:, None], out=np.zeros_like(T), where=moves[:, None] > 0)
    xt = np.zeros(n)
    for _ in range(n_iter):
        new = s * g + m * (T @ xt)
        if np.abs(new - xt).max() < tol:
            break
        xt = new
    return xt.reshape(NY, NX)


def action_values(A: pd.DataFrame, grid: np.ndarray) -> pd.Series:
    """xT added by each successful move (0 for shots and failed moves)."""
    sy, sx = _cell(A.x0, A.y0)
    ey, ex = _cell(A.x1, A.y1)
    v = grid[ey, ex] - grid[sy, sx]
    return pd.Series(np.where((A.kind != "shot") & A.success, v, 0.0), index=A.index)



# ---------------------------------------------------------------- from networks.py: communities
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


# ---------------------------------------------------------------- from similarity.py
def standardise(X: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """z-score each column (using ref's mean/std if given)."""
    ref = X if ref is None else ref
    return (X - ref.mean()) / ref.std().replace(0, 1)


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
