"""Playing-style clustering: our own k-means++ and Davies-Bouldin index, plus helpers.

    from clustering import representations, kmeans, davies_bouldin, scan_k, describe
    R = representations(F)                    # {"name": DataFrame} feature spaces to compare
    labels, centres, inertia = kmeans(R["pca"].values, k=10)
    davies_bouldin(R["pca"].values, labels)   # lower = better separated clusters
    scan_k(R["pca"], range(4, 21))            # DB index, silhouette and split-half agreement per k

Both kmeans and davies_bouldin are implemented here (and checked against scikit-learn in the notebook),
because implementing course methods ourselves is part of the grade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from similarity import standardise


# ---------------------------------------------------------------- representations
def representations(F, pca_var: float = 0.90) -> dict[str, pd.DataFrame]:
    """Feature spaces to compare. All are standardised; 'pca' keeps components explaining pca_var of the variance.

    raw:    summary stats + zone tokens per 90 (volume matters: a Barcelona player passes more)
    shares: summary stats + each token as a *share* of the player's tokens (style composition, less team-driven)
    pca:    PCA of 'shares' (PCA is a method from outside the course; it removes correlated features)
    """
    raw = standardise(pd.concat([F.summary, F.tokens], axis=1))
    shares_tok = F.tokens.div(F.tokens.sum(axis=1), axis=0).add_prefix("share:")
    shares = standardise(pd.concat([F.summary, shares_tok], axis=1))
    pcs = pca(shares, pca_var)
    return {"raw": raw, "shares": shares, "pca": pcs}


def pca(Z: pd.DataFrame, var: float = 0.90, fit_on: pd.DataFrame | None = None) -> pd.DataFrame:
    """PCA via SVD. If fit_on is given, the components are learned there and applied to Z."""
    ref = Z if fit_on is None else fit_on
    mu = ref.mean().values
    _, s, vt = np.linalg.svd(ref.values - mu, full_matrices=False)
    explained = np.cumsum(s ** 2) / np.sum(s ** 2)
    n = int(np.searchsorted(explained, var) + 1)
    out = (Z.values - mu) @ vt[:n].T
    return pd.DataFrame(out, index=Z.index, columns=[f"PC{i + 1}" for i in range(n)])


# ---------------------------------------------------------------- k-means++ (own implementation)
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


# ---------------------------------------------------------------- Davies-Bouldin (own implementation)
def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean over clusters of the worst (S_i + S_j) / M_ij ratio. Lower is better."""
    ks = np.unique(labels)
    C = np.array([X[labels == j].mean(0) for j in ks])
    S = np.array([np.linalg.norm(X[labels == j] - C[i], axis=1).mean() for i, j in enumerate(ks)])
    M = np.linalg.norm(C[:, None] - C[None], axis=2)
    np.fill_diagonal(M, np.inf)
    return float(np.mean(np.max((S[:, None] + S[None]) / M, axis=1)))


# ---------------------------------------------------------------- choosing k
def half_agreement(F, rep_fn, C: np.ndarray) -> float:
    """Share of players whose half-A and half-B profiles land in the same cluster (cluster stability)."""
    H = rep_fn(F.halves)
    A = H.xs("A", level="half").values
    B = H.xs("B", level="half").loc[H.xs("A", level="half").index].values
    return float(np.mean(assign(A, C) == assign(B, C)))


def scan_k(X: pd.DataFrame, ks, n_init: int = 10, seed: int = 0) -> pd.DataFrame:
    from sklearn.metrics import silhouette_score
    rows = []
    for k in ks:
        labels, C, inertia = kmeans(X.values, k, n_init, seed)
        rows.append({"k": k, "davies_bouldin": davies_bouldin(X.values, labels),
                     "silhouette": silhouette_score(X.values, labels), "inertia": inertia,
                     "smallest_cluster": int(np.bincount(labels).min())})
    return pd.DataFrame(rows).set_index("k")


# ---------------------------------------------------------------- describing clusters
def describe(labels: pd.Series, F, n_features: int = 6, n_players: int = 6) -> pd.DataFrame:
    """For each cluster: size, role mix, the most distinctive summary stats (z-scores vs. everyone) and example players."""
    Zs = standardise(F.summary)
    rows = []
    for c in sorted(labels.unique()):
        ids = labels.index[labels == c]
        z = Zs.loc[ids].mean().sort_values()
        top = [f"{k.replace('_p90', '')} {v:+.1f}" for k, v in z.iloc[::-1][:n_features].items()]
        low = [f"{k.replace('_p90', '')} {v:+.1f}" for k, v in z[:3].items()]
        P = F.players.loc[ids]
        ex = P.sort_values("minutes", ascending=False).short_name.head(n_players).tolist()
        roles = P.role.value_counts(normalize=True).round(2).to_dict()
        rows.append({"cluster": c, "n": len(ids), "roles": roles, "high": ", ".join(top), "low": ", ".join(low),
                     "examples": ", ".join(ex)})
    return pd.DataFrame(rows).set_index("cluster")


# ---------------------------------------------------------------- the chosen model
# k = 8 on the 'pca' representation (see 02_clustering.ipynb for why). Clusters are named through
# anchor players, so the names survive a change of seed or a re-run.
STYLE_ANCHORS = {
    "Harry Kane": "Target forwards",
    "Lionel Andrés Messi": "Right-sided creators",
    "Neymar": "Left-sided creators",
    "N'Golo Kanté": "Central midfielders",
    "César Azpilicueta": "Right full-backs",
    "Andrew Robertson": "Left full-backs",
    "Virgil van Dijk": "Left-sided centre-backs",
    "Milan Škriniar": "Right-sided centre-backs",
}


def fit_style_clusters(F, k: int = 8, seed: int = 0, save: bool = True) -> pd.DataFrame:
    """Fit the final k-means model. Returns a DataFrame (index player_id) with columns cluster, style."""
    import os
    X = representations(F)["pca"]
    labels, _, _ = kmeans(X.values, k, seed=seed)
    out = pd.DataFrame({"cluster": labels}, index=X.index)
    names = {}
    for anchor, style in STYLE_ANCHORS.items():
        hit = F.players.index[F.players.name.str.startswith(anchor)]
        if len(hit):
            names.setdefault(int(out.loc[hit[0], "cluster"]), style)
    out["style"] = out.cluster.map(names).fillna("cluster " + out.cluster.astype(str))
    if save:
        from features import OUT
        out.to_parquet(os.path.join(OUT, "styles.parquet"))
    return out
