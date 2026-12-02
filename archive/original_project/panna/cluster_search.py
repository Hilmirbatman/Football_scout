"""Own k-means++/Lloyd implementation used as a candidate-search index.

Clusters partition unit-normalised continuous style vectors. A query probes the
nearest centroids, then the original hybrid score reranks eligible members. This
is an approximate search rule, not evidence that football has k natural roles.
"""
import numpy as np
from scipy.spatial.distance import cdist
from panna.scouting import similarities, top_indices


def kmeans(X, k=32, n_init=3, max_iter=100, seed=41):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all() or not 1 <= k <= len(X):
        raise ValueError('Require a finite matrix and 1 <= k <= number of rows')
    if n_init < 1 or max_iter < 1:
        raise ValueError('n_init and max_iter must be positive')
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centres = [X[rng.integers(len(X))].copy()]
        distances = cdist(X, np.array(centres), 'sqeuclidean')[:, 0]
        for _ in range(1, k):
            # Identical points need a defined fallback rather than a 0/0 draw.
            j = rng.choice(len(X), p=distances / distances.sum()) if distances.sum() > 0 else rng.integers(len(X))
            centres.append(X[j].copy())
            distances = np.minimum(distances, cdist(X, X[j:j+1], 'sqeuclidean')[:, 0])
        centres = np.array(centres)
        for iteration in range(max_iter):
            labels = cdist(X, centres, 'sqeuclidean').argmin(axis=1)
            updated = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centres[j]
                                for j in range(k)])
            shift = np.sum((updated - centres) ** 2)
            centres = updated
            if shift < 1e-8:
                break
        distances = cdist(X, centres, 'sqeuclidean')
        labels = distances.argmin(axis=1)
        inertia = float(distances[np.arange(len(X)), labels].sum())
        if best is None or inertia < best[2]:
            best = labels, centres, inertia, iteration + 1
    return best


def davies_bouldin(X, labels):
    groups = np.unique(labels)
    if len(groups) < 2 or len(groups) >= len(X):
        return float('nan')
    centres = np.array([X[labels == j].mean(axis=0) for j in groups])
    scatter = np.array([np.linalg.norm(X[labels == j] - centres[i], axis=1).mean()
                        for i, j in enumerate(groups)])
    distances = cdist(centres, centres)
    if np.allclose(scatter, 0) or np.allclose(distances, 0):
        return 0.0
    distances[distances == 0] = np.inf
    return float(((scatter[:, None] + scatter[None, :]) / distances).max(axis=1).mean())


class ClusterSearch:
    def __init__(self, U, C, **settings):
        self.U, self.C = U, C
        self.labels, self.centres, self.inertia, self.iterations = kmeans(U, **settings)

    def query(self, u, c, k=10, allowed=None, probes=8):
        if not 1 <= probes <= len(self.centres):
            raise ValueError('probes must lie between 1 and number of centroids')
        closest = np.argsort(((self.centres - u) ** 2).sum(axis=1), kind='stable')[:probes]
        mask = np.isin(self.labels, closest)
        if allowed is not None:
            mask &= allowed
        ix = np.flatnonzero(mask)
        if not len(ix):
            return ix, np.array([]), 0
        score = similarities(u[None, :], c[None, :], self.U[ix], self.C[ix])[2][0]
        order = top_indices(score, k)
        return ix[order], score[order], len(ix)
