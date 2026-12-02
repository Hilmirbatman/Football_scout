"""The moving-up test on the whole archive: players moving to a stronger league, not only up an English division.

    python3 -m panna.move_test_intl
    from panna.move_test_intl import run; r = run()

Why: pannadata has lower divisions only for England (Championship, League One, League Two), which gives just 57
final-test moves. Moves *between* countries into a stronger league are far more common.

League ladder (fixed before looking at results):
    level 1  big five top divisions (EPL, La Liga, Bundesliga, Serie A, Ligue 1)
    level 2  every other top division in the archive, and the Championship
    level 3  League One;  level 4  League Two
    "moving up" = the destination league has a lower level number. Supplementary definition: a data-driven ladder,
    PageRank on the training-period transfer network (league -> league, weighted by the number of moves; leagues that
    attract players from strong leagues rank high). "Up" = the destination league has a higher PageRank.

Moves (inferred from appearances, NOT confirmed transfers; loans count):
    a player's main-club spells (most lineup minutes per season label) are put in date order; two consecutive spells
    are a move when the club changes, the new spell starts at most 30 days before the old one ends (overlapping
    labels of calendar-year and split-season leagues) and at most 400 days after it. This handles calendar-year
    leagues (MLS, Brazil, Scandinavia...) explicitly: a Brazilian 2024 spell followed by a Ligue 1 2024/25 spell is
    one move, whatever the labels.
    Source spell: reliable (outfield, >= 900 event minutes) with a listed starting position.
    Role is scored when the destination spell is reliable too.

Time split, by the destination spell's season start year (2025 = 2025/26 or calendar 2025, both finished):
    fit         role clusters, scaler, PCA on reliable spells starting 2016-2023 (all leagues); xT grid as in build.py
    train       destination start <= 2023 (neighbour pool, position table, PageRank ladder)
    validation  destination start 2024 (choose k neighbours)
    final test  destination start 2025, untouched until the end
Methods, metrics and leakage rules are those of panna.move_test (same functions).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from panna.download import PROCESSED
from panna.move_test import (K_NEIGHBOURS, Frozen, feature_sets, macro_f1, name_roles, paired_bootstrap,
                             predict_knn, predict_position, scores)

BIG5 = ["EPL", "La_Liga", "Bundesliga", "Serie_A", "Ligue_1"]
LEVEL_ENG = {"Championship": 2, "League_One": 3, "League_Two": 4}
FIT_YEARS = range(2016, 2024)
VAL_YEAR, TEST_YEAR = 2024, 2025
MAX_OVERLAP_DAYS, MAX_GAP_DAYS = 30, 400


def level(comp: str) -> int:
    return 1 if comp in BIG5 else LEVEL_ENG.get(comp, 2)


def load_profiles() -> pd.DataFrame:
    P = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"))
    P = P[P.season_start.between(2016, 2025)].copy()
    P["position_key"] = P.listed_position + "|" + P.listed_side
    P["level"] = P.competition.map(level)
    return P.reset_index(drop=True)


class FrozenIntl(Frozen):
    """Frozen (panna.move_test) fitted on reliable spells starting 2016-2023 in every league."""

    def __init__(self, P, cols, seed=0):
        import panna.move_test as mt
        fit_labels = sorted(P[P.season_start.isin(FIT_YEARS)].season.unique())
        old = mt.FIT_SEASONS
        mt.FIT_SEASONS = fit_labels                     # Frozen reads the module constant
        try:
            super().__init__(P, cols, seed=seed)
        finally:
            mt.FIT_SEASONS = old
        self.fit_labels = fit_labels


def all_moves(P: pd.DataFrame) -> pd.DataFrame:
    """Every main-club change between consecutive main-club spells (any direction), with timing checks."""
    m = P[P.main_club].sort_values(["player_id", "first_date", "last_date"])
    nx = m.groupby("player_id").shift(-1)
    ok = nx.team_id.notna() & (nx.team_id != m.team_id)
    gap = (nx.first_date - m.last_date).dt.days
    ok &= gap.between(-MAX_OVERLAP_DAYS, MAX_GAP_DAYS)
    a, b = m[ok], nx[ok]
    nxt_idx = m.index.to_series().groupby(m.player_id).shift(-1)[ok].astype(int)
    M = pd.DataFrame({
        "player_id": a.player_id.values, "player_name": a.player_name.values,
        "season_from": a.season.values, "season_to": b.season.values,
        "dest_year": b.season_start.astype(int).values,
        "from_team": a.team_name.values, "from_comp": a.competition.values,
        "to_team": b.team_name.values, "to_comp": b.competition.values,
        "from_level": a.level.values, "to_level": b.level.astype(int).values,
        "gap_days": gap[ok].values,
        "src_ok": (a.reliable & (a.listed_position != "")).values,
        "src_idx": a.index.values, "dst_idx": nxt_idx.values,
        "dst_lineup_minutes": b.lineup_minutes.values, "dst_event_minutes": b.event_minutes.values,
        "dst_reliable": b.reliable.astype(bool).values})
    M["split"] = np.where(M.dest_year == TEST_YEAR, "test", np.where(M.dest_year == VAL_YEAR, "validation", "train"))
    return M


def pagerank_ladder(M: pd.DataFrame, damping: float = 0.85, iters: int = 200) -> pd.Series:
    """PageRank (own power iteration) on the league -> league transfer graph of training-period moves.
    A move src -> dst is a 'vote' of src for dst, so leagues that receive players from highly ranked leagues
    rank high."""
    T = M[(M.split == "train") & (M.from_comp != M.to_comp)]
    leagues = sorted(set(T.from_comp) | set(T.to_comp))
    ix = {c: i for i, c in enumerate(leagues)}
    n = len(leagues)
    W = np.zeros((n, n))
    np.add.at(W, (T.from_comp.map(ix).values, T.to_comp.map(ix).values), 1.0)
    out = W.sum(1, keepdims=True)
    Pm = np.where(out > 0, W / np.where(out > 0, out, 1), 1.0 / n)     # dangling leagues jump uniformly
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r = (1 - damping) / n + damping * r @ Pm
    return pd.Series(r / r.sum(), index=leagues).sort_values(ascending=False)


def _test(P, fz, S, labels):
    """Choose k on validation, evaluate on the final test; returns dict like panna.move_test.run."""
    pool, ev = S[S.split == "train"], S[S.split == "validation"]
    val = []
    for fs in ("basic", "full"):
        Zp, Ze = fz.z(P.loc[pool.src_idx], fs), fz.z(P.loc[ev.src_idx], fs)
        for k in K_NEIGHBOURS:
            val.append({"features": fs, "k": k, **scores(ev.dst_role.values, predict_knn(Zp, pool, Ze, ev, k, fz.k), labels)})
    val = pd.DataFrame(val)
    best_k = {fs: int(g.sort_values(["macro_f1", "accuracy"], ascending=False).k.iloc[0]) for fs, g in val.groupby("features")}

    def evaluate(pool, ev):
        y = ev.dst_role.values
        preds = {"position": predict_position(pool, ev), "carry-over": ev.src_role.values}
        for fs in ("basic", "full"):
            Zp, Ze = fz.z(P.loc[pool.src_idx], fs), fz.z(P.loc[ev.src_idx], fs)
            preds[f"movers-kNN ({fs})"] = predict_knn(Zp, pool, Ze, ev, best_k[fs], fz.k)
        return pd.DataFrame({m: scores(y, p, labels) for m, p in preds.items()}).T, preds

    out = {"validation_k": val, "best_k": best_k}
    out["validation"], _ = evaluate(pool, ev)
    tp, te = S[S.split.isin(["train", "validation"])], S[S.split == "test"]
    assert tp.dest_year.max() < TEST_YEAR
    out["test"], out["test_preds"] = evaluate(tp, te)
    out["test_set"], out["test_pool"] = te, tp
    y = te.dst_role.values
    out["vs_carry"] = {m: paired_bootstrap(y, p, out["test_preds"]["carry-over"])
                       for m, p in out["test_preds"].items() if m != "carry-over"}
    return out


def run(seed: int = 0) -> dict:
    P = load_profiles()
    cols = feature_sets(P)
    fz = FrozenIntl(P, cols, seed=seed)
    P["role"] = fz.role(P)
    import panna.move_test as mt
    old = mt.FIT_SEASONS
    mt.FIT_SEASONS = fz.fit_labels
    try:
        names = name_roles(P, P.role.values)
    finally:
        mt.FIT_SEASONS = old
    labels = list(range(fz.k))

    A = all_moves(P)
    A["src_role"] = P.role.values[A.src_idx]
    A["dst_role"] = P.role.values[A.dst_idx]
    A["src_position"] = P.listed_position.values[A.src_idx]
    A["src_position_key"] = P.position_key.values[A.src_idx]
    # leakage guards
    assert P.loc[P.reliable & P.season.isin(fz.fit_labels), "season_start"].max() < VAL_YEAR
    assert not (A.src_idx == A.dst_idx).any()

    ladder = pagerank_ladder(A)
    A["pr_from"], A["pr_to"] = A.from_comp.map(ladder), A.to_comp.map(ladder)
    A["route"] = np.select([A.from_comp.isin(LEVEL_ENG) & A.to_comp.isin(list(LEVEL_ENG) + ["EPL"]),
                            A.to_comp.isin(BIG5)], ["English divisions", "into the big five"], "other")
    out = {"frozen": fz, "names": names, "P": P, "all_moves": A, "ladder": ladder, "cols": cols}

    up = A[A.to_level < A.from_level]
    E = up[up.src_ok]
    S = E[E.dst_reliable]
    out.update({"moves": up, "eligible": E, "scored": S, **_test(P, fz, S, labels)})

    # same experiment within subsets of the test (pool unchanged)
    sub = {}
    for route in ("into the big five", "English divisions", "other"):
        te = out["test_set"]
        msk = (te.route == route).values
        if msk.sum():
            sub[route] = pd.DataFrame({m: scores(te.dst_role.values[msk], p[msk], labels)
                                       for m, p in out["test_preds"].items()}).T
    out["test_by_route"] = sub

    # supplementary 1: "up" by the PageRank ladder (any league change towards a higher PageRank)
    upr = A[(A.from_comp != A.to_comp) & (A.pr_to > A.pr_from) & A.src_ok & A.dst_reliable]
    out["pagerank"] = {"scored": upr, **_test(P, fz, upr, labels)}
    # supplementary 2: ALL club changes (any direction) - is moving up special?
    alls = A[A.src_ok & A.dst_reliable]
    out["any_move"] = {"scored": alls, **_test(P, fz, alls, labels)}

    # stayers: consecutive main-club spells at the same club
    m = P[P.main_club].sort_values(["player_id", "first_date"])
    nx = m.groupby("player_id").shift(-1)
    st = (nx.team_id == m.team_id) & m.reliable & nx.reliable.fillna(False).astype(bool)
    out["stayers_role_kept"] = float((m.role[st].values == P.role.values[m.index.to_series().groupby(m.player_id).shift(-1)[st].astype(int)]).mean())
    out["n_stayers"] = int(st.sum())
    return out


if __name__ == "__main__":
    import time
    t = time.time()
    r = run()
    pd.set_option("display.width", 200)
    fz = r["frozen"]
    print(f"fit {fz.n_fit:,} spells, {fz.n_pcs} PCs, k = {fz.k}; {r['names']}")
    print(r["moves"].groupby("split").agg(candidates=("player_id", "size"), eligible=("src_ok", "sum")))
    print(r["eligible"].groupby("split").dst_reliable.agg(["size", "sum", "mean"]))
    print(r["eligible"].groupby("route").dst_reliable.agg(["size", "sum", "mean"]))
    print("best k", r["best_k"]); print("validation\n", r["validation"].round(3))
    print("TEST\n", r["test"].round(3)); print({k: (round(v[0], 3), tuple(round(x, 3) for x in v[1]), round(v[2], 4)) for k, v in r["vs_carry"].items()})
    for k, v in r["test_by_route"].items(): print(k, "\n", v.round(3))
    print("PageRank ladder top 15\n", r["ladder"].head(15).round(4))
    print("PAGERANK-UP TEST\n", r["pagerank"]["test"].round(3), {k: round(v[2], 4) for k, v in r["pagerank"]["vs_carry"].items()})
    print("ANY MOVE TEST\n", r["any_move"]["test"].round(3), {k: round(v[2], 4) for k, v in r["any_move"]["vs_carry"].items()})
    print("stayers keep role", round(r["stayers_role_kept"], 3), r["n_stayers"])
    print(f"{time.time() - t:.0f} s")
