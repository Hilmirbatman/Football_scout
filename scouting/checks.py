"""Automated checks: data timing, no look-ahead, the similarity code and fair comparisons. Each returns (name, passed)."""
import hashlib

import numpy as np
import pandas as pd

from scouting import data as D
from scouting import evaluate as E
from scouting import minhash as M

OUTCOMES = ["value_next", "value_next_date", "growth", "regular_next"]


def protocol_hash():
    return hashlib.sha256((D.ROOT / "protocol.json").read_bytes()).hexdigest()


def data_checks(d, windows):
    year = pd.Timedelta(days=365)
    has_v, has_n = d.value.notna(), d.value_next.notna()
    out = [
        ("one row per player and season", not d.duplicated(["player_id", "season_start"]).any()),
        ("value dated on or before the decision, at most 365 days old",
         ((d.value_date[has_v] <= d.decision[has_v]) & (d.decision[has_v] - d.value_date[has_v] <= year)).all()),
        ("next value is a new valuation, dated after the decision and at most 1 year + 1 day later",
         ((d.value_next_date[has_n] > d.decision[has_n]) &
          (d.value_next_date[has_n] <= d.decision[has_n] + pd.DateOffset(years=1))).all()),
        ("growth exists only when both values exist", (d.growth.notna() == (has_v & has_n)).all()),
    ]
    lo, hi = D.PROTOCOL["candidate_age"]
    for s in windows:
        pool, ref = D.pool(d, s), D.references(d, s)
        ok = ((pool.group == "CM").all() and D.in_ages(pool.age, lo, hi).all() and (pool.value > 0).all()
              and (pool.value <= D.PROTOCOL["candidate_value_cap_eur"]).all()
              and not pool.player_id.isin(ref.player_id).any()
              and len(ref) == 10 and (ref.value > D.PROTOCOL["candidate_value_cap_eur"]).all())
        out.append((f"window {s}: pool within age/price/position rules, 10 references, no overlap", ok))
    return out


def placebo_checks(d, C, mh, lsh, windows):
    """No candidate is compared with himself among the placebo players (recomputed by an explicit loop)."""
    out = []
    for s in windows:
        f, _ = E.window_features(d, C, s, mh, lsh)
        pool, plc = D.pool(d, s), D.placebo(d, s)
        ip, ic = d.index.get_indexer(pool.index), d.index.get_indexer(plc.index)
        J = M.jaccard(C[ip], C[ic])
        slow = [max(J[i, j] for j in range(len(ic)) if plc.player_id.iloc[j] != pool.player_id.iloc[i]) for i in range(len(ip))]
        out.append((f"window {s}: placebo similarity never compares a candidate with himself", np.allclose(f.placebo_max, slow)))
    return out


def similarity_checks(C, mh, lsh, seed=41):
    rng = np.random.default_rng(seed)
    i, j = rng.choice(len(C), 50, replace=False), rng.choice(len(C), 50, replace=False)
    as_set = lambda row: {(t, k) for t in np.flatnonzero(row) for k in range(row[t])}   # token t, copy k
    explicit = [len(as_set(C[a]) & as_set(C[b])) / max(len(as_set(C[a]) | as_set(C[b])), 1) for a, b in zip(i, j)]
    J = M.jaccard_pairs(C, i, j)
    sig = mh.signatures(C[i[:5]])
    hits = lsh.query(sig, sig)
    return [
        ("count Jaccard equals Jaccard of the explicitly expanded sets (50 random pairs)", np.allclose(J, explicit)),
        ("Jaccard lies in [0, 1] and a set is identical to itself",
         (J >= 0).all() and (J <= 1).all() and np.allclose(M.jaccard_pairs(C, i, i)[C[i].sum(1) > 0], 1)),
        ("identical sets get identical MinHash signatures (estimate 1)", np.allclose(np.diag(M.estimate(sig, sig)), 1)),
        ("identical signatures always collide in LSH", all(r in rows for r, rows in enumerate(hits))),
    ]


def lookahead_checks(d, C, mh, lsh, A, R, stats, season=2022):
    """Scramble every outcome column: the similarity features must not change. Training data must be known in time."""
    rng = np.random.default_rng(0)
    scrambled = d.copy()
    for c in OUTCOMES:
        scrambled[c] = rng.permutation(scrambled[c].values)
    f1, _ = E.window_features(d, C, season, mh, lsh)
    f2, _ = E.window_features(scrambled, C, season, mh, lsh)
    _, cols = E._ridge(stats, True)
    timely = []
    for s in sorted(R.season_start.unique()):
        train = A[(A.season_start < s) & A.growth.notna()]
        timely.append(train.value_next_date.max() <= R.loc[R.season_start == s, "decision"].iloc[0])
    return [
        ("similarity features unchanged when all outcomes are scrambled",
         np.allclose(f1.star_max, f2.star_max) and np.array_equal(f1.star_lsh, f2.star_lsh)),
        ("no outcome column among the ridge features", not set(cols) & set(OUTCOMES)),
        ("every ridge training outcome was observed by the decision it predicts", all(timely)),
    ]


def backtest_checks(P, seasons):
    out = []
    for s in seasons:
        w = P[(P.season_start == s) & (P.strategy != "random")]
        counts = w.groupby(["strategy", "band"]).size().unstack(fill_value=0)
        out.append((f"window {s}: every strategy picks the same number per price band", (counts.nunique() == 1).all()))
    return out


def age_checks(d):
    lo, hi = D.PROTOCOL["candidate_age"]
    a = pd.Series([lo - 0.01, lo, hi + 0.99, hi + 1])
    return [("age rule counts completed years: 25.99 is in, 26.0 and 20.99 are out",
             list(D.in_ages(a, lo, hi)) == [False, True, True, False])]


def shortlist_checks(L, short, season):
    lo, hi = D.PROTOCOL["candidate_age"]
    return [
        ("AGF shortlist: no AGF players", (L.team_name != "AGF").all()),
        ("AGF shortlist: within age, price and position rules",
         D.in_ages(L.age, lo, hi).all() and (L.value <= D.PROTOCOL["candidate_value_cap_eur"]).all() and (L.group == "CM").all()),
        ("AGF shortlist: every player was retrieved by LSH", np.isfinite(L.star_lsh).all()),
        ("AGF shortlist: from the live window and shows no outcome",
         (L.season_start == season).all() and not any(c in short.columns for c in OUTCOMES)),
    ]


def report(checks):
    t = pd.DataFrame(checks, columns=["check", "passed"])
    assert t.passed.all(), t[~t.passed]
    return t
