"""Before a player moves up a division, can we predict the role he will play at his new club?

Data: English Premier League, Championship, League One, League Two, 2019/20-2025/26 (profiles_england.parquet).

Candidate moves (inferred from appearances, NOT confirmed transfers; loans count too):
    the player's main club (most lineup minutes in English league football) changes between consecutive seasons
    and the new club plays in a higher division. Going up *with* the same club is excluded automatically.
    Source spell: >= 900 event minutes, outfield, a listed starting position.
Outcomes:
    playing time  = destination lineup / event minutes (every candidate move)
    role          = destination playing-style cluster, scored only if the destination spell has >= 900 event minutes

Time split (everything learned is fitted on FIT_SEASONS only, then frozen):
    FIT_SEASONS 2019/20-2023/24 : imputation medians, scaler, PCA, k-means role clusters (k by Davies-Bouldin),
                                  and the xT grid (fitted in panna.build on the same seasons)
    train moves  destination season <= 2023/24 (neighbour pool and position->role table)
    validation   destination 2024/25 (only used to pick k neighbours; pool = train moves)
    final test   destination 2025/26, untouched until the end (pool = train + validation moves, all known by
                 summer 2025)

Methods (same test players):
    position   the destination role most often seen in the pool for the player's listed position (+ side)
    carry-over the player keeps his source-club role
    movers-kNN the k most similar earlier movers (cosine on the frozen-standardised pre-move profile, never the same
               player) vote with the roles they actually played after moving; two feature sets:
               basic = per-90 summary + zone-token shares; full = basic + passing-network + xT features
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from panna.methods import assign, davies_bouldin, kmeans
from panna.download import PROCESSED
from panna.profiles import SUMMARY_COLS, XT_COLS

TIERS = {"EPL": 1, "Championship": 2, "League_One": 3, "League_Two": 4}
SEASONS = ["2019-2020", "2020-2021", "2021-2022", "2022-2023", "2023-2024", "2024-2025", "2025-2026"]
FIT_SEASONS = SEASONS[:5]
DEST_VALIDATION, DEST_TEST = "2024-2025", "2025-2026"
K_RANGE = range(6, 13)
K_NEIGHBOURS = (5, 10, 20, 40)
MIN_MIN = 900


# ---------------------------------------------------------------- data and representations
def load_profiles() -> pd.DataFrame:
    P = pd.read_parquet(os.path.join(PROCESSED, "profiles_england.parquet"))
    P = P[P.competition.isin(TIERS) & P.season.isin(SEASONS)].copy()
    P["tier"] = P.competition.map(TIERS)
    P["position_key"] = P.listed_position + "|" + P.listed_side
    return P.reset_index(drop=True)


def feature_sets(P: pd.DataFrame) -> dict[str, list[str]]:
    tok = [c for c in P.columns if c.startswith("tok:")]
    shares = P[tok].div(P[tok].sum(axis=1).replace(0, np.nan), axis=0)
    shares.columns = ["share:" + c[4:] for c in tok]
    P[list(shares.columns)] = shares
    basic = SUMMARY_COLS + list(shares.columns)
    net = sorted(c for c in P.columns if c.startswith("net_"))
    return {"basic": basic, "full": basic + net + XT_COLS}


class Frozen:
    """Imputer + scaler + PCA + k-means fitted once on the FIT_SEASONS reliable outfield spells."""

    def __init__(self, P: pd.DataFrame, cols: dict[str, list[str]], k: int | None = None, seed: int = 0):
        fit = P[P.reliable & P.season.isin(FIT_SEASONS)]
        self.cols = cols
        allc = cols["full"]
        self.median = fit[allc].median()
        X = fit[allc].fillna(self.median)
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        Zb = ((X - self.mu) / self.sd)[cols["basic"]].values
        self.pca_mu = Zb.mean(0)
        _, s, vt = np.linalg.svd(Zb - self.pca_mu, full_matrices=False)
        n = int(np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), 0.90) + 1)
        self.vt = vt[:n]
        Y = (Zb - self.pca_mu) @ self.vt.T
        self.scan = []
        for kk in K_RANGE:
            lab, C, inertia = kmeans(Y, kk, n_init=10, seed=seed)
            self.scan.append({"k": kk, "davies_bouldin": davies_bouldin(Y, lab), "inertia": inertia})
        self.scan = pd.DataFrame(self.scan).set_index("k")
        self.k = k or int(self.scan.davies_bouldin.idxmin())
        _, self.C, _ = kmeans(Y, self.k, n_init=20, seed=seed)
        self.n_fit, self.n_pcs = len(fit), n

    def z(self, D: pd.DataFrame, which: str) -> np.ndarray:
        X = D[self.cols["full"]].fillna(self.median)
        return ((X - self.mu) / self.sd)[self.cols[which]].values

    def role(self, D: pd.DataFrame) -> np.ndarray:
        return assign((self.z(D, "basic") - self.pca_mu) @ self.vt.T, self.C)


def name_roles(P: pd.DataFrame, roles: np.ndarray) -> dict[int, str]:
    """Readable names from each cluster's mean pitch position and aerial volume (fit seasons only).
    Rules (fixed before looking at the test): deep (x < 42) = centre-back, left/right by y; wide (y < 30 or > 70) =
    full-back / wide midfielder; other x < 56 = central midfielder; higher = target striker if >= 6 aerials per 90,
    else attacking midfielder / forward."""
    D = P.assign(role=roles)[P.reliable & P.season.isin(FIT_SEASONS)]
    names = {}
    for r, g in D.groupby("role"):
        x, y, air = g.avg_x.mean(), g.avg_y.mean(), g.aerials_p90.mean()
        if x < 42:
            n = "Left centre-back" if y < 50 else "Right centre-back"
        elif y < 30 or y > 70:
            n = ("Left" if y < 50 else "Right") + " full-back / wide midfielder"
        elif x < 56:
            n = "Central midfielder"
        else:
            n = "Target striker" if air >= 6 else "Attacking midfielder / forward"
        names[int(r)] = n
    seen = {}
    for r in sorted(names):
        if list(names.values()).count(names[r]) > 1:
            seen[names[r]] = seen.get(names[r], 0) + 1
            names[r] = f"{names[r]} {seen[names[r]]}"
    return names


# ---------------------------------------------------------------- moves
def candidate_moves(P: pd.DataFrame) -> pd.DataFrame:
    main = P[P.main_club]
    rows = []
    for s0, s1 in zip(SEASONS[:-1], SEASONS[1:]):
        a = main[main.season == s0].set_index("player_id")
        b = main[main.season == s1].set_index("player_id")
        common = a.index.intersection(b.index)
        for pid in common:
            src, dst = a.loc[pid], b.loc[pid]
            if src.team_id == dst.team_id or dst.tier >= src.tier:
                continue
            rows.append({"player_id": pid, "player_name": src.player_name, "season_from": s0, "season_to": s1,
                         "from_team": src.team_name, "from_comp": src.competition, "to_team": dst.team_name,
                         "to_comp": dst.competition, "tiers_up": int(src.tier - dst.tier),
                         "src_ok": bool(src.reliable and src.listed_position != ""),
                         "src_idx": int(P.index[(P.player_id == pid) & (P.season == s0) & (P.team_id == src.team_id)
                                                & (P.competition == src.competition)][0]),
                         "dst_idx": int(P.index[(P.player_id == pid) & (P.season == s1) & (P.team_id == dst.team_id)
                                                & (P.competition == dst.competition)][0]),
                         "dst_lineup_minutes": dst.lineup_minutes, "dst_event_minutes": dst.event_minutes,
                         "dst_reliable": bool(dst.reliable)})
    M = pd.DataFrame(rows)
    M["split"] = np.where(M.season_to == DEST_TEST, "test", np.where(M.season_to == DEST_VALIDATION, "validation", "train"))
    return M


# ---------------------------------------------------------------- methods and metrics
def macro_f1(y: np.ndarray, p: np.ndarray, labels) -> float:
    f = []
    for c in labels:
        tp = np.sum((p == c) & (y == c))
        fp, fn = np.sum((p == c) & (y != c)), np.sum((p != c) & (y == c))
        if tp + fp + fn == 0:
            continue
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def predict_position(pool: pd.DataFrame, ev: pd.DataFrame) -> np.ndarray:
    by_key = pool.groupby("src_position_key").dst_role.agg(lambda s: s.value_counts().index[0])
    by_pos = pool.groupby("src_position").dst_role.agg(lambda s: s.value_counts().index[0])
    glob = pool.dst_role.value_counts().index[0]
    return np.array([by_key.get(k, by_pos.get(p, glob)) for k, p in zip(ev.src_position_key, ev.src_position)])


def predict_knn(Zpool: np.ndarray, pool: pd.DataFrame, Zev: np.ndarray, ev: pd.DataFrame, k: int, n_roles: int,
                return_neighbours: bool = False):
    u = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    S = u(Zev) @ u(Zpool).T
    same = ev.player_id.values[:, None] == pool.player_id.values[None, :]
    S[same] = -np.inf                                     # never the player himself (past or future)
    nn = np.argsort(-S, axis=1)[:, :k]
    roles = pool.dst_role.values[nn]
    w = np.clip(np.take_along_axis(S, nn, 1), 0, None) + 1e-6
    votes = np.zeros((len(ev), n_roles))
    for j in range(k):
        np.add.at(votes, (np.arange(len(ev)), roles[:, j]), w[:, j])
    pred = votes.argmax(1)
    return (pred, nn, S) if return_neighbours else pred


def scores(y, p, labels) -> dict:
    return {"accuracy": float(np.mean(y == p)), "macro_f1": macro_f1(y, p, labels), "n": int(len(y))}


def paired_bootstrap(y, a, b, n=5000, seed=0) -> tuple[float, float, float]:
    """Accuracy(a) - accuracy(b) with a 95% bootstrap interval, and an exact McNemar p-value."""
    from scipy.stats import binomtest
    rng = np.random.default_rng(seed)
    ca, cb = (a == y), (b == y)
    idx = rng.integers(0, len(y), (n, len(y)))
    d = ca[idx].mean(1) - cb[idx].mean(1)
    n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return float(ca.mean() - cb.mean()), (float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))), float(p)


# ---------------------------------------------------------------- the experiment
def run(seed: int = 0) -> dict:
    P = load_profiles()
    cols = feature_sets(P)
    fz = Frozen(P, cols, seed=seed)
    P["role"] = fz.role(P)
    names = name_roles(P, P.role.values)
    M = candidate_moves(P)
    M["src_role"] = P.role.values[M.src_idx]
    M["dst_role"] = P.role.values[M.dst_idx]
    M["src_position"] = P.listed_position.values[M.src_idx]
    M["src_position_key"] = P.position_key.values[M.src_idx]
    E = M[M.src_ok].copy()                                  # eligible candidate moves
    S = E[E.dst_reliable].copy()                            # role can be scored
    labels = list(range(fz.k))
    out = {"frozen": fz, "names": names, "P": P, "moves": M, "eligible": E, "scored": S, "cols": cols}

    # leakage guards
    assert set(P[P.reliable & P.season.isin(FIT_SEASONS)].season) <= set(FIT_SEASONS)
    assert DEST_VALIDATION not in FIT_SEASONS and DEST_TEST not in FIT_SEASONS

    # validation: choose k neighbours per feature set (pool = train moves)
    pool, ev = S[S.split == "train"], S[S.split == "validation"]
    val = []
    for fs in ("basic", "full"):
        Zp, Ze = fz.z(P.loc[pool.src_idx], fs), fz.z(P.loc[ev.src_idx], fs)
        for k in K_NEIGHBOURS:
            p = predict_knn(Zp, pool, Ze, ev, k, fz.k)
            val.append({"features": fs, "k": k, **scores(ev.dst_role.values, p, labels)})
    val = pd.DataFrame(val)
    best_k = {fs: int(g.sort_values(["macro_f1", "accuracy"], ascending=False).k.iloc[0]) for fs, g in val.groupby("features")}
    out["validation_k"], out["best_k"] = val, best_k

    def evaluate(pool, ev):
        y = ev.dst_role.values
        preds = {"position": predict_position(pool, ev), "carry-over": ev.src_role.values}
        for fs in ("basic", "full"):
            Zp, Ze = fz.z(P.loc[pool.src_idx], fs), fz.z(P.loc[ev.src_idx], fs)
            preds[f"movers-kNN ({fs})"] = predict_knn(Zp, pool, Ze, ev, best_k[fs], fz.k)
        table = pd.DataFrame({m: scores(y, p, labels) for m, p in preds.items()}).T
        return table, preds

    out["validation"], out["validation_preds"] = evaluate(pool, ev)
    test_pool, test = S[S.split.isin(["train", "validation"])], S[S.split == "test"]
    assert test_pool.season_to.max() < DEST_TEST
    out["test"], out["test_preds"] = evaluate(test_pool, test)
    out["test_pool"], out["test_set"] = test_pool, test
    # supplementary rolling evaluation: every destination season predicted from moves with an earlier destination
    # (k neighbours as chosen on validation). Caveat: for destinations <= 2023/24 the frozen clusters were fitted
    # on seasons that include those destination profiles (unsupervised), so this is weaker evidence than the test.
    roll = []
    for d in SEASONS[2:]:
        pl, ev_d = S[S.season_to < d], S[S.season_to == d]
        if len(pl) < 40 or not len(ev_d):
            continue
        _, pr = evaluate(pl, ev_d)
        roll.append(pd.DataFrame({"season_to": d, "y": ev_d.dst_role.values, **{m: v for m, v in pr.items()}}))
    R = pd.concat(roll, ignore_index=True)
    out["rolling"] = pd.DataFrame({m: scores(R.y.values, R[m].values, labels) for m in R.columns[2:]}).T
    out["rolling_preds"] = R
    out["rolling_vs_carry"] = {m: paired_bootstrap(R.y.values, R[m].values, R["carry-over"].values)
                               for m in R.columns[2:] if m != "carry-over"}
    # context: how often do players who STAY at the same club keep their role from one season to the next?
    main = P[P.main_club & P.reliable]
    st = []
    for s0, s1 in zip(SEASONS[:-1], SEASONS[1:]):
        j = main[main.season == s0].merge(main[main.season == s1], on=["player_id", "team_id"], suffixes=("_a", "_b"))
        st.append(j[["role_a", "role_b"]])
    st = pd.concat(st)
    out["stayers_role_kept"] = float((st.role_a == st.role_b).mean())
    out["n_stayers"] = len(st)
    y = test.dst_role.values
    out["vs_carry"] = {m: paired_bootstrap(y, p, out["test_preds"]["carry-over"])
                       for m, p in out["test_preds"].items() if m != "carry-over"}
    return out


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 200)
    print("k =", r["frozen"].k, r["names"])
    print(r["moves"].groupby("split").agg(candidates=("player_id", "size"), eligible=("src_ok", "sum"),
                                          reached_900=("dst_reliable", "sum")))
    print("validation\n", r["validation"].round(3))
    print("TEST\n", r["test"].round(3))
    print(r["vs_carry"])
    print("best k", r["best_k"])
    print("ROLLING (supplementary)\n", r["rolling"].round(3)); print(r["rolling_vs_carry"])
    print("stayers keep role:", round(r["stayers_role_kept"], 3), "n", r["n_stayers"])
