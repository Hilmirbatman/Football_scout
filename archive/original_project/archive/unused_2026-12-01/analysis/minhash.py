"""Players as documents: shingling + TF.IDF + MinHash + LSH banding (lectures week 1 and "Similar items").

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/minhash.py      -> results/minhash.pkl

Season 2023/24 (calendar-year leagues: 2023), all leagues with usable events. Every team's matches are split
alternately into half A and half B (panna.style._split, the project's split-half yardstick). A player qualifies with
>= 450 event minutes in both halves (outfield), exactly as the existing stability test.

1. Tokens on a 6 x 4 pitch grid (24 zones, a1 .. f4; a = own goal line, f = opponent's):
     P<start><end><+|->   pass, start zone -> end zone, completed or not
     C<start><end>        carry
     S<zone>              shot
     R<from><at><to>      a 3-shingle of the possession: he received a pass played from zone <from> at <at> and his
                          next pass went to <to> (consecutive passes where the receiver passes next)
2. Each player-half = a document (multiset of tokens). TF.IDF (lecture week 1): TF = count / max count in the
   document, IDF = log2(N / n_t). Keep the TOP_K tokens with the highest TF.IDF -> the set of "shingles" that best
   characterise how he plays (common tokens that everyone has get low IDF, so sets do not all look alike).
3. Exact Jaccard similarity of the sets (sparse matrix products), and MinHash signatures with N_HASH random hash
   functions h(x) = (a x + b) mod p; Pr[minhash equal] = Jaccard.
4. LSH: the signature is cut into b bands of r rows; candidates share a band. b, r chosen from the S-curve so that the
   threshold t ~ (1/b)^(1/r) sits below the typical own-half Jaccard.
5. Yardstick: for every player's half-A set, the rank of his own half-B set among all half-B sets (top-1 / top-5 /
   top-10), for exact Jaccard, MinHash + LSH, and the existing cosine profiles (summary + tokens + network + xT).
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy import sparse

from panna.events import STAGE
from panna.style import _split, seasons, half_table, groups, stability, HALF_MIN

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
START = 2023
TOP_K = 150
N_HASH = int(os.environ.get("N_HASH", 480))
P_PRIME = 4294967311


def zones(x, y):
    xi = np.clip((np.asarray(x) / 100 * 6).astype(int), 0, 5)
    yi = np.clip((np.asarray(y) / 100 * 4).astype(int), 0, 3)
    return np.char.add(np.array(list("abcdef"))[xi], (yi + 1).astype(str))


# ---------------------------------------------------------------- 1. tokens per player-half
CACHE_D = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"minhash_tokens_{START}.parquet")
docs = []
for comp, season in ([] if os.path.exists(CACHE_D) else seasons(START)):
    f = os.path.join(STAGE, comp, season, "actions.parquet")
    if not os.path.exists(f):
        continue
    tm = _split(comp, season)
    A = pd.read_parquet(f)
    A = A.merge(tm[["team_id", "match_id", "half"]], on=["team_id", "match_id"])
    A = A.dropna(subset=["x0", "y0"])
    z0 = zones(A.x0, A.y0)
    z1 = zones(A.x1.fillna(A.x0), A.y1.fillna(A.y0))
    kind = A.kind.values
    tok = np.where(kind == "pass", np.char.add(np.char.add(np.char.add("P", z0), z1), np.where(A.success, "+", "-")),
                   np.where(kind == "carry", np.char.add(np.char.add("C", z0), z1), np.char.add("S", z0)))
    T = pd.DataFrame({"player_id": A.player_id.values, "team_id": A.team_id.values, "half": A.half.values, "tok": tok})
    # 3-shingles of the possession: pass i (from zone a) received by the player of pass i+1, who passes to zone c
    Pp = A[A.kind == "pass"].reset_index(drop=True)
    pz0, pz1 = zones(Pp.x0, Pp.y0), zones(Pp.x1.fillna(Pp.x0), Pp.y1.fillna(Pp.y0))
    nxt = Pp.shift(-1)
    link = (Pp.success & (nxt.player_id == Pp.receiver_id) & (nxt.match_id == Pp.match_id)).fillna(False).values
    idx = np.flatnonzero(link)
    R = pd.DataFrame({"player_id": Pp.player_id.values[idx + 1], "team_id": Pp.team_id.values[idx + 1],
                      "half": Pp.half.values[idx + 1],
                      "tok": np.char.add(np.char.add(np.char.add("R", pz0[idx]), pz0[idx + 1]), pz1[idx + 1])})
    T = pd.concat([T, R])
    T["competition"] = comp
    docs.append(T.groupby(["player_id", "team_id", "competition", "half", "tok"]).size().rename("n").reset_index())
    print(comp, season, len(T), flush=True)
D = pd.read_parquet(CACHE_D) if not docs else pd.concat(docs, ignore_index=True)
if docs:
    D.to_parquet(CACHE_D)
D["key"] = D.player_id.astype(str) + "|" + D.team_id.astype(str) + "|" + D.competition.astype(str)

# qualifying players: the same set as the existing split-half test
H, Ffull = half_table(START)
keys = sorted(set(H.index.get_level_values(0)) & set(D.key))
D = D[D.key.isin(keys)]
print(f"players with both halves: {len(keys)}, distinct tokens: {D.tok.nunique()}")

# ---------------------------------------------------------------- variants (exact Jaccard; VARIANTS=1 prints and stops)
if os.environ.get("VARIANTS"):
    from scipy import sparse as sp
    Dv = D.assign(doc=D.key + "#" + D.half)
    ndoc = Dv.doc.nunique()
    kidx = pd.Index(keys)

    def run(sel, weight=None):
        voc = {t: i for i, t in enumerate(sel.tok.unique())}
        mats = {}
        for h in "AB":
            q = sel[sel.half == h]
            v = np.ones(len(q), np.float32) if weight is None else q[weight].values.astype(np.float32)
            mats[h] = sp.csr_matrix((v, (kidx.get_indexer(q.key), q.tok.map(voc).values)), shape=(len(keys), len(voc)))
        MA_, MB_ = mats["A"], mats["B"]
        r = np.empty(len(keys), int)
        for s0 in range(0, len(keys), 500):
            e0 = min(s0 + 500, len(keys))
            if weight is None:
                inter = (MA_[s0:e0] @ MB_.T).toarray()
                J = inter / (np.asarray(MA_[s0:e0].sum(1)) + np.asarray(MB_.sum(1)).T - inter)
            else:                                     # weighted Jaccard sum(min)/sum(max), dense per chunk
                Aa, Bb = MA_[s0:e0].toarray(), MB_.toarray()
                J = np.stack([np.minimum(Aa[i], Bb).sum(1) / np.maximum(Aa[i], Bb).sum(1) for i in range(len(Aa))])
            own = J[np.arange(e0 - s0), np.arange(s0, e0)]
            r[s0:e0] = (J > own[:, None]).sum(1) + 1
        return {"top1": np.mean(r == 1), "top10": np.mean(r <= 10), "median_rank": np.median(r), "vocab": len(voc),
                "mean_set": sel.groupby("doc").size().mean()}

    dft = Dv.groupby("tok").doc.nunique()
    Dv["tf"] = Dv.n / Dv.groupby("doc").n.transform("max")
    Dv["idf"] = np.log2(ndoc / Dv.tok.map(dft))
    Dv["tfidf"] = Dv.tf * Dv.idf
    Dv["rate"] = Dv.n / Dv.groupby("doc").n.transform("sum")          # share of the player's actions
    rows = []
    for mc in ([] if os.environ.get("VARIANTS") == "2" else [1, 3, 5]):
        for k in [50, 150, 400, None]:
            sel = Dv[Dv.n >= mc]
            sel = sel if k is None else sel.sort_values("tfidf", ascending=False).groupby("doc").head(k)
            rows.append({"min_count": mc, "top_k_tfidf": k or "all", **run(sel)})
            print(rows[-1], flush=True)
    # multiset shingles (lecture option: count a shingle twice): token#j for j <= count, capped; Jaccard of these
    # sets = sum(min)/sum(max) of the counts (weighted Jaccard)
    em = H.event_minutes                                    # (key, half) -> event minutes in that half
    Dv["n900"] = np.round(Dv.n * 900 / em.reindex(list(zip(Dv.key, Dv.half))).values).astype(int)
    rows = [] if os.environ.get("VARIANTS") == "2" else rows
    for cap, col in [(20, "n"), (20, "n900"), (50, "n900"), (200, "n900")]:
        sel = Dv[["key", "half", "doc", "tok", col]].rename(columns={col: "n"}).copy()
        sel = sel[sel.n >= 1]
        sel["n"] = sel.n.clip(upper=cap)
        sel = sel.loc[sel.index.repeat(sel.n)]
        sel["tok"] = sel.tok + "#" + (sel.groupby(level=0).cumcount() + 1).astype(str)
        rows.append({"min_count": 1, "top_k_tfidf": f"multiset, {'per 900 min' if col == 'n900' else 'raw counts'}, cap {cap}", **run(sel)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "minhash_variants.csv"), index=False)
    sys.exit(0)

# ---------------------------------------------------------------- 2. multiset shingles (chosen by the variants)
# TF.IDF top-K sets lose the frequency information and identify players worse (results/minhash_variants.csv); the
# lecture's multiset option keeps it: token#j for j = 1..count, with counts per 900 event minutes (so the amount
# played is not a fingerprint), capped at CAP. Jaccard of these sets = sum(min) / sum(max) of the counts.
CAP = 50
D["n900"] = np.round(D.n * 900 / H.event_minutes.reindex(list(zip(D.key, D.half))).values).clip(upper=CAP).astype(int)
Sset = D[D.n900 >= 1][["key", "half", "tok", "n900"]]
Sset = Sset.loc[Sset.index.repeat(Sset.n900)]
Sset["tok"] = Sset.tok + "#" + (Sset.groupby(level=0).cumcount() + 1).astype(str)
tok_id = {t: i for i, t in enumerate(sorted(Sset.tok.unique()))}
Sset = Sset.assign(t=Sset.tok.map(tok_id))
print(f"multiset shingle vocabulary: {len(tok_id)}, mean set size {Sset.groupby(['key', 'half']).size().mean():.0f}")


def matrix(half):
    s = Sset[Sset.half == half]
    r = pd.Index(keys).get_indexer(s.key)
    return sparse.csr_matrix((np.ones(len(s), np.float32), (r, s.t.values)), shape=(len(keys), len(tok_id)))


MA, MB = matrix("A"), matrix("B")
na, nb = np.asarray(MA.sum(1)).ravel(), np.asarray(MB.sum(1)).ravel()


def ranks_from_sim(simfun, n, chunk=1500):
    r = np.empty(n, int)
    for s in range(0, n, chunk):
        S = simfun(s, min(s + chunk, n))
        own = S[np.arange(len(S)), np.arange(s, s + len(S))]
        r[s:s + len(S)] = (S > own[:, None]).sum(1) + 1
    return r


def jacc(s, e):
    inter = (MA[s:e] @ MB.T).toarray()
    return inter / (na[s:e, None] + nb[None, :] - inter)


def summary(r):
    return {"top1": float(np.mean(r == 1)), "top5": float(np.mean(r <= 5)), "top10": float(np.mean(r <= 10)),
            "median_rank": float(np.median(r)), "players": len(r)}


res = {}
r_j = ranks_from_sim(jacc, len(keys))
res["exact Jaccard (multiset shingles)"] = summary(r_j)
own_j = np.array([jacc(i, i + 1)[0, i] for i in range(0, len(keys), 50)])
print("own-half Jaccard: median", np.round(np.median(own_j), 3), "quartiles", np.round(np.quantile(own_j, [.25, .75]), 3))

# ---------------------------------------------------------------- 3. MinHash signatures
rng = np.random.default_rng(0)
a = rng.integers(1, P_PRIME - 1, N_HASH, dtype=np.int64)
b = rng.integers(0, P_PRIME - 1, N_HASH, dtype=np.int64)
hv = ((a[:, None] * np.arange(len(tok_id), dtype=np.int64)[None, :] + b[:, None]) % P_PRIME).astype(np.int64)  # (hash, token)


def signatures(M):
    SIG = np.full((M.shape[0], N_HASH), np.iinfo(np.int64).max, dtype=np.int64)
    for i in range(M.shape[0]):
        cols = M.indices[M.indptr[i]:M.indptr[i + 1]]
        if len(cols):
            SIG[i] = hv[:, cols].min(1)
    return SIG


SA, SB = signatures(MA), signatures(MB)


def mh(s, e):
    return (SA[s:e, None, :] == SB[None, :, :]).mean(2)


# estimation error on a sample
samp = rng.choice(len(keys), 300, replace=False)
cols_s = [rng.choice(len(keys), 50) for _ in samp]
ex = np.concatenate([jacc(i, i + 1)[0, c] for i, c in zip(samp, cols_s)])
es = np.concatenate([mh(i, i + 1)[0, c] for i, c in zip(samp, cols_s)])
ex = np.concatenate([ex, [jacc(i, i + 1)[0, i] for i in samp]])           # plus the own-half pairs
es = np.concatenate([es, [mh(i, i + 1)[0, i] for i in samp]])
res_err = float(np.abs(ex - es).mean())
print(f"MinHash vs exact Jaccard: mean abs error {res_err:.4f} (theory ~ sqrt(J(1-J)/{N_HASH}))")
r_mh = ranks_from_sim(lambda s, e: mh(s, e), len(keys), chunk=max(10, 4800 // N_HASH))     # 40 x n x 120 comparisons per chunk
res["MinHash estimate, all pairs"] = summary(r_mh)

# ---------------------------------------------------------------- 4. LSH banding
own_mh = (SA == SB).mean(1)
print("own-half MinHash similarity: median", np.round(np.median(own_mh), 3))
band_res = []
for bb, rr in [(240, 2), (160, 3), (120, 4), (96, 5), (80, 6), (60, 2), (40, 3), (30, 4)]:
    if bb * rr > N_HASH:
        continue
    t = (1 / bb) ** (1 / rr)
    from collections import defaultdict
    cand = [set() for _ in range(len(keys))]
    for band in range(bb):
        cols = slice(band * rr, (band + 1) * rr)
        buckets = defaultdict(list)
        for j, row in enumerate(map(tuple, SB[:, cols])):
            buckets[row].append(j)
        for i, row in enumerate(map(tuple, SA[:, cols])):
            cand[i].update(buckets.get(row, ()))
    sizes = np.array([len(c) for c in cand])
    hit = np.array([i in cand[i] for i in range(len(keys))])
    # rank among candidates only (own half missing from candidates = not found)
    rk = np.full(len(keys), 10 ** 6)
    for i in range(len(keys)):
        if hit[i]:
            c = np.fromiter(cand[i], int)
            # verify candidates with the EXACT Jaccard (lecture: LSH only proposes, exact similarity decides)
            inter = (MA[i] @ MB[c].T).toarray().ravel()
            sims = inter / (na[i] + nb[c] - inter)
            own = sims[c == i][0]
            rk[i] = int((sims > own).sum()) + 1
    band_res.append({"b": bb, "r": rr, "threshold": t, "own_in_candidates": hit.mean(),
                     "share_of_pairs_checked": sizes.mean() / len(keys), "top1": np.mean(rk == 1),
                     "top10": np.mean(rk <= 10)})
BR = pd.DataFrame(band_res)
print("\nLSH banding:\n", BR.round(3).to_string(index=False))

# ---------------------------------------------------------------- 5. existing cosine profiles on the same players
Hs = H.loc[H.index.get_level_values(0).isin(keys)]
G = groups(Hs)
res["cosine, full profile (current LSH input)"] = stability(Hs, G["full (summary + tokens + network + xT)"])
res["cosine, summary only"] = stability(Hs, G["summary"])
# combined: average of the two similarity ranks' z-scored sims
from panna.style import prep
from panna.methods import _unit
Z = prep(Hs[G["full (summary + tokens + network + xT)"]])
ZA = _unit(Z.xs("A", level="half").loc[keys].values.astype(np.float32))
ZB = _unit(Z.xs("B", level="half").loc[keys].values.astype(np.float32))


def combo(s, e):
    c = ZA[s:e] @ ZB.T
    j = jacc(s, e)
    return (c - c.mean(1, keepdims=True)) / c.std(1, keepdims=True) + (j - j.mean(1, keepdims=True)) / j.std(1, keepdims=True)


res["cosine profile + Jaccard shingles (z-sum)"] = summary(ranks_from_sim(combo, len(keys)))
Rt = pd.DataFrame(res).T
print("\nsplit-half self-identification (same players):\n", Rt.round(3).to_string())
pickle.dump({"results": Rt, "banding": BR, "minhash_err": res_err, "own_jaccard": own_j, "cap": CAP,
             "n_hash": N_HASH, "vocab": len(tok_id), "keys": keys, "SA": SA, "SB": SB},
            open(os.path.join(HERE, "minhash.pkl"), "wb"))
