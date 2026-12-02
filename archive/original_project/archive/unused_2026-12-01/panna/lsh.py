"""Locality-sensitive hashing for player search (course topic: similar items / LSH), and a market value for every player.

    python -m panna.lsh          # ~5 min -> PROCESSED/lsh_values.parquet, lsh_benchmark.pkl

Why LSH here: every reliable main-club spell 2016/17-2025/26 (~70k player-seasons, 160+ standardised features) is a
candidate neighbour for every other. Exact all-pairs cosine search is ~2.5 billion similarities; LSH finds the
nearest neighbours by looking only at players that share a hash bucket.

Method (random-hyperplane LSH for cosine similarity, MMDS 3rd ed. section 3.7.2):
    1. Each profile z (standardised full profile) gets a sketch: one bit per random hyperplane w, bit = [w . z >= 0].
       Two vectors at angle theta agree on a bit with probability 1 - theta / pi.
    2. The b * r bits are cut into b bands of r rows. Two players are candidates if they agree on every bit of at
       least one band: P(candidate) = 1 - (1 - p^r)^b with p = 1 - theta / pi (the S-curve).
    3. Candidates are re-ranked by exact cosine similarity; the top k are the neighbours.
All of it is our own code (numpy only).

Market value for every player: Transfermarkt values exist for about two thirds of the spells (the export covers mainly
European leagues). For every spell we predict log value from
    - the mean log value of its k = 10 LSH neighbours that have a value (other players only, any season,
      each neighbour's value shifted by its season's mean so seasons are comparable)
    - context: league x role x age band mean, age, age^2, log minutes
    - team: mean log value of the player's teammates that season (leave one out)
fitted on spells with a known value (5-fold by player) and applied to all spells. Spells missing an input (no birth
date -> no age; fewer than 3 valued teammates -> no team) use the richest model whose inputs they have (`tier`).
"""
from __future__ import annotations

import os
import pickle
import time

import numpy as np
import pandas as pd

from panna.download import PROCESSED

B_BANDS, R_ROWS = 64, 12          # 768 hyperplanes; chosen by the sweep in run() (recall@10 ~0.88 at ~5% of spells checked)


def out(name: str) -> str:
    return os.path.join(PROCESSED, name)


def sketches(Z: np.ndarray, n_bits: int, seed: int = 0) -> np.ndarray:
    """Sign bits of Z against n_bits random hyperplanes (Gaussian directions = uniformly random hyperplanes)."""
    W = np.random.default_rng(seed).standard_normal((Z.shape[1], n_bits)).astype(np.float32)
    return (Z.astype(np.float32) @ W) >= 0


def band_keys(bits: np.ndarray, b: int, r: int) -> np.ndarray:
    """One integer hash per (row, band): the band's r bits read as a binary number."""
    pw = (1 << np.arange(r, dtype=np.int64))
    return np.stack([(bits[:, i * r:(i + 1) * r].astype(np.int64) * pw).sum(1) for i in range(b)], axis=1)


def candidate_prob(cos: np.ndarray | float, b: int = B_BANDS, r: int = R_ROWS) -> np.ndarray:
    p = 1 - np.arccos(np.clip(cos, -1, 1)) / np.pi
    return 1 - (1 - p ** r) ** b


class LSHIndex:
    def __init__(self, Z: np.ndarray, b: int = B_BANDS, r: int = R_ROWS, seed: int = 0):
        self.U = (Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)).astype(np.float32)
        self.b, self.r = b, r
        self.keys = band_keys(sketches(self.U, b * r, seed), b, r)
        self.buckets = []
        for i in range(b):
            k = self.keys[:, i]
            order = np.argsort(k, kind="stable")
            ks = k[order]
            starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
            ends = np.r_[starts[1:], len(ks)]
            self.buckets.append({int(ks[s]): order[s:e] for s, e in zip(starts, ends)})

    def candidates(self, i: int) -> np.ndarray:
        c = np.concatenate([self.buckets[j][int(self.keys[i, j])] for j in range(self.b)])
        return np.unique(c)

    def query(self, i: int, k: int = 10, exclude: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, int]:
        """Top-k (indices, cosines) among LSH candidates of row i; exclude: boolean mask of rows not allowed."""
        c = self.candidates(i)
        c = c[c != i]
        if exclude is not None:
            c = c[~exclude[c]]
        s = self.U[c] @ self.U[i]
        top = np.argsort(-s)[:k]
        return c[top], s[top], len(c)


def exact_topk(U: np.ndarray, rows: np.ndarray, k: int = 10, exclude_same: dict | None = None,
               bad_cols: np.ndarray | None = None, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Brute-force top-k cosine neighbours of the given rows (for the benchmark)."""
    idx = np.empty((len(rows), k), int)
    sim = np.empty((len(rows), k), np.float32)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        S = U[r] @ U.T
        S[np.arange(len(r)), r] = -np.inf
        if bad_cols is not None:
            S[:, bad_cols] = -np.inf
        if exclude_same is not None:                       # e.g. the same player's other seasons
            for a, i in enumerate(r):
                S[a, exclude_same[i]] = -np.inf
        top = np.argpartition(-S, k, axis=1)[:, :k]
        ts = np.take_along_axis(S, top, 1)
        o = np.argsort(-ts, axis=1)
        idx[s:s + chunk], sim[s:s + chunk] = np.take_along_axis(top, o, 1), np.take_along_axis(ts, o, 1)
    return idx, sim


# ---------------------------------------------------------------- data
def spells() -> tuple[pd.DataFrame, np.ndarray]:
    """Reliable main-club spells 2016/17-2025/26 (all leagues) and their standardised full profiles
    (standardised within season, so seasons are comparable)."""
    from panna import style as ST
    P = ST.profiles(None)
    P = P[P.season_start.between(2016, 2025) & P.main_club & ~P.is_gk].copy()
    cols = ST.groups(P)["full (summary + tokens + network + xT)"]
    Z = pd.concat([ST.prep(g[cols]) for _, g in P.groupby("season_start")]).loc[P.index]
    P = P.reset_index(drop=True)
    return P, Z.values.astype(np.float32)


def run(k: int = 10, n_bench: int = 2000, seed: int = 0) -> dict:
    from panna import style as ST
    from panna.recruit import group_of
    P, Z = spells()
    pid = P.player_id.values
    # value on 1 July after the season (calendar-year leagues: 1 July of the following year too)
    P["value_year"] = P.season_start + 1
    vals = {y: ST.values_at(y) for y in sorted(P.value_year.unique()) if y <= 2026}
    P["value"] = [vals.get(y, pd.Series(dtype=float)).get(p, np.nan) for p, y in zip(pid, P.value_year)]
    P["log_value"] = np.log(P.value)
    P["lv_dm"] = P.log_value - P.groupby("season_start").log_value.transform("mean")
    has = P.log_value.notna().values

    t0 = time.time()
    idx = LSHIndex(Z, seed=seed)
    t_index = time.time() - t0
    same = {p: np.flatnonzero(pid == p) for p in np.unique(pid)}
    bad = ~has                                              # neighbours must have a value

    # neighbours for every spell (other players only)
    t0 = time.time()
    nb_mean, n_cand, nb_sim = np.full(len(P), np.nan), np.zeros(len(P), int), np.full(len(P), np.nan)
    lv = P.lv_dm.values
    for i in range(len(P)):
        ex = bad.copy()
        ex[same[pid[i]]] = True
        nbr, s, nc = idx.query(i, k, exclude=ex)
        n_cand[i] = nc
        if len(nbr):
            nb_mean[i] = lv[nbr].mean()
            nb_sim[i] = s.mean()
    t_query = time.time() - t0

    # benchmark against brute force on a random sample of spells with a value
    rng = np.random.default_rng(seed)
    rows = rng.choice(np.flatnonzero(has), min(n_bench, has.sum()), replace=False)
    excl = {i: same[pid[i]] for i in rows}
    t0 = time.time()
    ex_idx, ex_sim = exact_topk(idx.U, rows, k, exclude_same=excl, bad_cols=bad)
    t_exact = (time.time() - t0) / len(rows) * len(P)
    recall, lsh_sims = [], []
    for a, i in enumerate(rows):
        ex = bad.copy(); ex[same[pid[i]]] = True
        nbr, s, _ = idx.query(i, k, exclude=ex)
        recall.append(len(set(nbr) & set(ex_idx[a])) / k)
        lsh_sims.append(s.mean() if len(s) else np.nan)
    bench = {"spells": len(P), "features": Z.shape[1], "bands x rows": f"{idx.b} x {idx.r}",
             "index build s": t_index, "LSH query all spells s": t_query, "exact all spells s (extrapolated)": t_exact,
             "mean candidates per query": float(n_cand.mean()), "share of all spells checked": float(n_cand.mean() / len(P)),
             f"recall@{k} vs exact": float(np.mean(recall)), "mean cosine LSH top-k": float(np.nanmean(lsh_sims)),
             "mean cosine exact top-k": float(ex_sim.mean()), "spells with no candidate": int((n_cand == 0).sum())}
    # S-curve check: empirical candidate rate by true cosine (random pairs + exact neighbours)
    a = rng.integers(0, len(P), 200000); b_ = rng.integers(0, len(P), 200000)
    cos = (idx.U[a] * idx.U[b_]).sum(1)
    cand = (idx.keys[a] == idx.keys[b_]).any(1)
    cos = np.r_[cos, ex_sim.ravel()]
    cand = np.r_[cand, np.array([[(idx.keys[i] == idx.keys[j]).any() for j in ex_idx[t]] for t, i in enumerate(rows)]).ravel()]
    bins = np.linspace(-0.2, 1, 25)
    cur = pd.DataFrame({"cos": cos, "cand": cand}).assign(bin=lambda d: pd.cut(d.cos, bins)).groupby("bin", observed=True).agg(
        cos=("cos", "mean"), empirical=("cand", "mean"), pairs=("cand", "size"))
    cur["theory"] = candidate_prob(cur.cos.values, idx.b, idx.r)

    # parameter sweep (bands x rows): candidates checked vs recall, 300 random spells
    sw_rows = rows[:300]
    sw = []
    for b, r in [(20, 16), (24, 12), (32, 14), (64, 14), (48, 12), (64, 12), (40, 10)]:
        I = idx if (b, r) == (idx.b, idx.r) else LSHIndex(Z, b=b, r=r, seed=seed)
        rec, nc = [], []
        for a, i in enumerate(sw_rows):
            ex = bad.copy(); ex[same[pid[i]]] = True
            nbr, _, n = I.query(i, k, exclude=ex)
            rec.append(len(set(nbr) & set(ex_idx[a])) / k); nc.append(n)
        sw.append({"bands": b, "rows": r, "hyperplanes": b * r, "share of spells checked": np.mean(nc) / len(P),
                   f"recall@{k}": np.mean(rec)})

    # value model
    P["nb_value"] = nb_mean + P.groupby("season_start").log_value.transform("mean")
    P["nb_sim"] = nb_sim
    P["age"] = (pd.to_datetime(P.season_start.astype(str) + "-07-01") + pd.DateOffset(years=1)
                - pd.to_datetime(P.dob, errors="coerce")).dt.days / 365.25
    P["group"] = group_of(P.listed_position, P.listed_side)
    P["age_band"] = pd.cut(P.age, [0, 21, 24, 27, 30, 50], labels=False)
    g = P.groupby(["competition", "season_start", "group", "age_band"])
    s_, n_ = g.log_value.transform("sum"), g.log_value.transform("count")
    P["context"] = ((s_ - P.log_value.fillna(0)) / (n_ - P.log_value.notna())).where(n_ - P.log_value.notna() > 0)
    lg = P.groupby(["competition", "season_start"]).log_value.transform("mean")
    P["context"] = P.context.fillna(lg)                          # league-season mean if the cell is empty
    # team quality: mean log value of the player's teammates in that team-season (leave one out)
    t = P.groupby(["team_id", "season_start"])
    ts, tn = t.log_value.transform("sum"), t.log_value.transform("count")
    own = P.log_value.notna()
    P["team"] = ((ts - P.log_value.fillna(0)) / (tn - own)).where((tn - own) >= 3)
    P["log_minutes"] = np.log(P.lineup_minutes)
    P["age2"] = P.age ** 2
    base = ["context", "age", "age2", "log_minutes"]
    feats = {"context": base, "context + team": base + ["team"], "LSH neighbours": ["nb_value"],
             "context + LSH neighbours": base + ["nb_value"], "context + team + LSH neighbours": base + ["team", "nb_value"]}
    D = P[has & P[base + ["team", "nb_value"]].notna().all(1).values].copy()
    r2 = {k_: ST.ols_cv(D, c)[0] for k_, c in feats.items()}
    r2["n spells"] = len(D)
    # every spell gets an estimate: use the richest model whose inputs the spell has (no birth date -> no age;
    # a league without any Transfermarkt values -> no context)
    tiers = [("1 full", base + ["team", "nb_value"]),
             ("2 no age", ["context", "team", "log_minutes", "nb_value"]),
             ("3 no team", base + ["nb_value"]),
             ("4 no team, no age", ["context", "log_minutes", "nb_value"]),
             ("5 neighbours only", ["log_minutes", "nb_value"])]
    P["value_est"], P["tier"] = np.nan, None
    tier_tab = []
    for name, cols in tiers:
        fit = P[has & P[cols].notna().all(1).values]
        Xf = lambda d: np.column_stack([np.ones(len(d))] + [d[c].values for c in cols])
        beta, *_ = np.linalg.lstsq(Xf(fit), fit.log_value.values, rcond=None)
        todo = P.value_est.isna() & P[cols].notna().all(1)
        P.loc[todo, "value_est"] = np.exp(Xf(P[todo]) @ beta)
        P.loc[todo, "tier"] = name
        tier_tab.append({"tier": name, "inputs": ", ".join(cols), "spells estimated": int(todo.sum()),
                         "of which without TM value": int((todo & ~has).sum()), "CV R2": ST.ols_cv(fit, cols)[0]})
        if name == "1 full":
            coef = dict(zip(["const"] + cols, beta))
    P["value_best"] = P.value.fillna(P.value_est)
    res = {"benchmark": bench, "s_curve": cur, "sweep": pd.DataFrame(sw), "r2": r2, "coef": coef, "tiers": pd.DataFrame(tier_tab),
           "coverage": {"spells": len(P), "with Transfermarkt value": int(has.sum()), "with estimated value": int(P.value_est.notna().sum())}}
    keep = ["player_id", "player_name", "team_name", "competition", "season", "season_start", "listed_position", "age",
            "lineup_minutes", "value", "value_est", "value_best", "tier", "team", "nb_value", "nb_sim", "context"]
    P[keep].to_parquet(out("lsh_values.parquet"))
    pickle.dump(res, open(out("lsh_benchmark.pkl"), "wb"))
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    r = run()
    print(r["benchmark"]); print(r["r2"]); print(r["coverage"]); print(r["tiers"].to_string()); print(r["s_curve"].round(3))
