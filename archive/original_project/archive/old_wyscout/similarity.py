"""Shared similarity search and the split-half stability test.

    from similarity import standardise, nearest, stability_test
    Z = standardise(pd.concat([F.summary, F.tokens], axis=1))
    nearest(Z, player_id, F.players, k=10)           # most similar players (cosine on standardised features)
    stability_test(F.halves, columns)                 # can half A of a player find half B of the same player?

Any new representation (PCA, xT-weighted features, cluster memberships, MinHash signatures, ...)
should be scored with stability_test, so all methods are compared on the same number.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def standardise(X: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """z-score each column (using ref's mean/std if given)."""
    ref = X if ref is None else ref
    return (X - ref.mean()) / ref.std().replace(0, 1)


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def nearest(Z: pd.DataFrame, player_id: int, players: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    sims = pd.Series(_unit(Z.values) @ _unit(Z.loc[[player_id]].values)[0], index=Z.index).drop(player_id)
    top = sims.nlargest(k)
    return players.loc[top.index, ["short_name", "team", "league", "role", "minutes"]].assign(similarity=top.round(3))


def stability_test(halves: pd.DataFrame, columns=None, transform=None) -> dict:
    """Split-half identification test.

    For every player, compare the profile from half A of their matches with the half-B profiles of
    *all* players. A good representation ranks the same player first.
    transform: optional function DataFrame -> DataFrame applied after standardising (e.g. PCA).
    Returns top-1 / top-5 / top-10 rates, the median rank and the number of players.
    """
    X = halves if columns is None else halves[list(columns)]
    Z = standardise(X)
    if transform is not None:
        Z = transform(Z)
    A = Z.xs("A", level="half")
    B = Z.xs("B", level="half").loc[A.index]
    sim = _unit(np.asarray(A, float)) @ _unit(np.asarray(B, float)).T
    rank = (sim > np.diag(sim)[:, None]).sum(1) + 1
    return {"top1": float(np.mean(rank == 1)), "top5": float(np.mean(rank <= 5)),
            "top10": float(np.mean(rank <= 10)), "median_rank": float(np.median(rank)), "n_players": len(A)}
