"""Choosing k for k-means with two internal validity indices (course topic: clustering).

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/k_selection.py    -> results/k_selection.csv

Clusterings:
  player archetypes  per position group (CB, FB, CM, W, AM, ST): 24 style features standardised within
                     competition x season x group (panna.recruit), reliable main-club spells 2016-2023 (fit years)
  team styles        16 team style features standardised within competition x season (analysis/style_fit.py)
For k = 2..10: our own k-means++ (panna.methods.kmeans, best of 10 starts), then
  Davies-Bouldin  mean over clusters of max_j (s_i + s_j) / d(c_i, c_j); lower is better (panna.methods)
  silhouette      mean over points of (b - a) / max(a, b), a = mean distance to own cluster, b = to the nearest other
                  cluster; -1..1, higher is better. Our own numpy implementation, exact on a random sample of 4,000
                  points per clustering (pairwise distances are O(n^2)); the sample is fixed across k.
  inertia         within-cluster sum of squares (for the elbow plot)
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

from panna.methods import kmeans, davies_bouldin
from panna.recruit import load, STYLE, GROUPS, FIT_YEARS

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
KS = range(2, 11)
N_SIL = 4000


def silhouette(X: np.ndarray, lab: np.ndarray) -> float:
    D = np.sqrt(np.maximum(((X ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None]) - 2 * X @ X.T, 0))
    ks = np.unique(lab)
    M = np.stack([D[:, lab == k].sum(1) for k in ks], 1)          # summed distance to each cluster
    n = np.array([(lab == k).sum() for k in ks])
    own = np.searchsorted(ks, lab)
    a = M[np.arange(len(X)), own] / np.maximum(n[own] - 1, 1)
    mean_other = M / n[None]
    mean_other[np.arange(len(X)), own] = np.inf
    b = mean_other.min(1)
    s = (b - a) / np.maximum(a, b)
    s[n[own] == 1] = 0.0
    return float(s.mean())


def scan(name, X, rng):
    sub = rng.choice(len(X), min(N_SIL, len(X)), replace=False)
    rows = []
    for k in KS:
        lab, C, inertia = kmeans(X, k, n_init=10, seed=0)
        rows.append({"clustering": name, "k": k, "davies_bouldin": davies_bouldin(X, lab),
                     "silhouette": silhouette(X[sub], lab[sub]), "inertia": inertia, "n": len(X)})
        print(f"  {name} k={k}: DB {rows[-1]['davies_bouldin']:.3f}  silhouette {rows[-1]['silhouette']:.3f}", flush=True)
    return rows


rng = np.random.default_rng(0)
S = load()
g = S.groupby(["competition", "season", "group"])
Z = ((S[STYLE] - g[STYLE].transform("mean")) / g[STYLE].transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4)
rows = []
for grp in GROUPS:
    m = ((S.group == grp) & S.season_start.isin(FIT_YEARS)).values
    rows += scan(f"player {grp}", Z.values[m], rng)
TS = pickle.load(open(os.path.join(HERE, "style_fit.pkl"), "rb"))["team_styles"]
TSTYLE = [c for c in TS.columns if c not in ("team_id", "competition", "season_start", "cluster")]
gt = TS.groupby(["competition", "season_start"])[TSTYLE]
Zt = ((TS[TSTYLE] - gt.transform("mean")) / gt.transform("std")).clip(-4, 4).fillna(0)
rows += scan("team styles", Zt.values[TS.season_start.isin(FIT_YEARS).values], rng)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(HERE, "k_selection.csv"), index=False)
best = R.groupby("clustering").apply(lambda d: pd.Series({
    "k_DB": int(d.loc[d.davies_bouldin.idxmin(), "k"]), "k_silhouette": int(d.loc[d.silhouette.idxmax(), "k"]),
    "best_DB": d.davies_bouldin.min(), "best_silhouette": d.silhouette.max()}), include_groups=False)
print("\n", best.round(3).to_string())
