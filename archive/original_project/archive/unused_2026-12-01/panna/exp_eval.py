"""Shared evaluation harness for model-improvement experiments. Every experiment is scored the same way so results
are comparable and nobody selects on the 2025 test season.

Rules
- Train: seasons 2017-2023. Validation: 2024. Test: 2025 (look at it ONCE, at the end, via final=True).
- Every feature must be computable before kick-off (the starting XI counts as known; nothing from the match itself
  or later; no betting odds as features).
- Extra features are passed as a DataFrame indexed by match_id (one row per match, numeric columns).

Usage
    from panna.exp_eval import load_base, score_features
    F, BASE_FEATS = load_base()                       # match table with all current features, 102k matches
    extra = my_features(F)                            # DataFrame indexed by match_id
    print(score_features(extra))                      # validation (2024) log loss: current features vs + extra
    print(score_features(extra, final=True))          # adds the 2025 test result (only for the final choice)

The reference is the current best 1X2 classifier ("all features" in panna.match_features): 2024 validation log
loss ~1.0025, 2025 test 1.0081. Bookmaker closing odds on the 2025 matches they cover: ~1.0005.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from panna.download import PROCESSED

os.environ.setdefault("OMP_NUM_THREADS", "2")
TRAIN = (2017, 2023)
VAL, TEST = 2024, 2025
_CACHE: dict = {}


def load_base() -> tuple[pd.DataFrame, list[str]]:
    """Match table (one row per league match, 2016-2025) with result, goals, xG and all current features."""
    if "F" not in _CACHE:
        P = pickle.load(open(os.path.join(PROCESSED, "match_results_plus.pkl"), "rb"))
        base = pickle.load(open(os.path.join(PROCESSED, "match_results.pkl"), "rb"))["matches"]
        F = P["matches"].merge(base[["match_id", "home_xg", "away_xg"]], on="match_id", how="left")
        F["y"] = F.result.map({"H": 0, "D": 1, "A": 2})
        _CACHE["F"], _CACHE["feats"] = F, list(P["outcome"]["features"])
    return _CACHE["F"].copy(), list(_CACHE["feats"])


def masks(F: pd.DataFrame):
    tr = F.season_start.between(*TRAIN).values & F.home_r_xf.notna().values
    va = (F.season_start == VAL).values
    te = (F.season_start == TEST).values
    return tr, va, te


def log_loss_vec(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(np.asarray(P)[np.arange(len(y)), y], 1e-12, 1))


def boot(d: np.ndarray, B: int = 2000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return round(float(d.mean()), 5), round(float(np.quantile(bs, .025)), 5), round(float(np.quantile(bs, .975)), 5)


def gb(**kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = dict(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def score_features(extra: pd.DataFrame | None = None, cols: list[str] | None = None, final: bool = False,
                   drop: list[str] | None = None, model_factory=gb) -> dict:
    """Validation (and optionally test) log loss of the reference model with and without the extra features.
    extra: DataFrame indexed by match_id. cols: subset of extra's columns. drop: base features to remove."""
    F, feats = load_base()
    if drop:
        feats = [c for c in feats if c not in drop]
    new = []
    if extra is not None:
        extra = extra[cols] if cols else extra
        extra = extra.loc[~extra.index.duplicated()]
        new = [c for c in extra.columns]
        F = F.join(extra.astype(float), on="match_id", rsuffix="_new")
        new = [c if c in F.columns and c not in feats else f"{c}_new" for c in new]
    tr, va, te = masks(F)
    y = F.y.values
    out = {"n_extra": len(new)}
    sets = {"reference": feats, "with extra": feats + new} if new else {"reference": feats}
    Pv = {}
    for name, cols_ in sets.items():
        m = model_factory().fit(F.loc[tr, cols_].astype(float), y[tr])
        Pv[name] = m.predict_proba(F.loc[va, cols_].astype(float))
        out[f"val {name}"] = round(float(log_loss_vec(Pv[name], y[va]).mean()), 5)
    if new:
        out["val gain (with − ref) [mean, lo, hi]"] = boot(log_loss_vec(Pv["with extra"], y[va]) - log_loss_vec(Pv["reference"], y[va]))
        out["extra coverage on val"] = round(float(F.loc[va, new].notna().any(axis=1).mean()), 3)
    if final:
        trva = tr | va
        Pt = {}
        for name, cols_ in sets.items():
            m = model_factory().fit(F.loc[trva, cols_].astype(float), y[trva])
            Pt[name] = m.predict_proba(F.loc[te, cols_].astype(float))
            out[f"test {name}"] = round(float(log_loss_vec(Pt[name], y[te]).mean()), 5)
        if new:
            out["test gain [mean, lo, hi]"] = boot(log_loss_vec(Pt["with extra"], y[te]) - log_loss_vec(Pt["reference"], y[te]))
    return out


def score_probs(P_val: np.ndarray, P_test: np.ndarray | None = None) -> dict:
    """For experiments that produce their own 1X2 probabilities (new model types, ensembles, calibration):
    P_val rows aligned with F[F.season_start == 2024], P_test with F[F.season_start == 2025] (in F's order)."""
    F, _ = load_base()
    _, va, te = masks(F)
    y = F.y.values
    out = {"val log loss": round(float(log_loss_vec(P_val, y[va]).mean()), 5)}
    if P_test is not None:
        out["test log loss"] = round(float(log_loss_vec(P_test, y[te]).mean()), 5)
    return out


if __name__ == "__main__":
    print(score_features())
