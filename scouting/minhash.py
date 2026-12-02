"""Course method: shingling, MinHash and LSH banding (own implementation, numpy only).

A player's shingles are action@zone tokens counted per 900 minutes. Token t with count c becomes the set elements
t#1, ..., t#c (a multiset). The Jaccard similarity of two such sets is the weighted Jaccard of the counts,
sum(min) / sum(max), so playing *more* of an action in a zone counts, not only whether it happens at all.
"""
import time

import numpy as np

P = 2_147_483_647                      # prime 2^31 - 1 for the hash family h(x) = (a x + b) mod P


def token_columns(df):
    return sorted(c for c in df.columns if c.startswith("tok:"))


def shingle_counts(df, cols, mult=10, cap=50):
    """Counts per 900 minutes: round(10 x rate per 90), capped. Returns an int array (players x tokens)."""
    return np.minimum(np.rint(df[cols].fillna(0).to_numpy() * mult), cap).astype(np.int16)


def expand(C, cap=50):
    """The multiset as a 0/1 matrix over the universe of elements t#j (tokens x cap columns)."""
    return (C[:, :, None] > np.arange(cap)).reshape(len(C), -1).astype(np.float32)


def jaccard(Ca, Cb, cap=50):
    """Exact Jaccard similarity between every row of Ca and every row of Cb (= weighted Jaccard of counts)."""
    inter = expand(Ca, cap) @ expand(Cb, cap).T
    union = Ca.sum(1)[:, None] + Cb.sum(1)[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def jaccard_pairs(C, i, j):
    """Exact Jaccard for listed pairs (i[k], j[k]), straight from the counts."""
    out = np.empty(len(i))
    for s in range(0, len(i), 200_000):
        a, b = C[i[s:s + 200_000]].astype(np.int32), C[j[s:s + 200_000]].astype(np.int32)
        out[s:s + 200_000] = np.minimum(a, b).sum(1) / np.maximum(np.maximum(a, b).sum(1), 1)
    return out


def exact_top_k(C, k=10, cap=50, chunk=1000):
    """Brute force: each row's k most similar other rows. Returns (indices, similarities, seconds)."""
    t0 = time.perf_counter()
    X, s = expand(C, cap), C.sum(1).astype(np.float32)
    idx = np.empty((len(C), k), dtype=np.int64)
    sim = np.empty((len(C), k))
    for a in range(0, len(C), chunk):
        inter = X[a:a + chunk] @ X.T
        J = inter / np.maximum(s[a:a + chunk, None] + s[None, :] - inter, 1)
        J[np.arange(len(J)), np.arange(a, a + len(J))] = -1                      # not yourself
        top = np.argpartition(-J, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(J, top, 1), axis=1)
        idx[a:a + chunk] = np.take_along_axis(top, order, 1)
        sim[a:a + chunk] = np.take_along_axis(J, idx[a:a + chunk], 1)
    return idx, sim, time.perf_counter() - t0


class MinHash:
    """n_hash random hash functions over the element universe. Because the elements of token t are the prefix
    t#1..t#c, the minimum hash over them is a prefix minimum, precomputed once, so sets are never expanded."""

    def __init__(self, n_tokens, cap=50, n_hash=120, seed=41):
        rng = np.random.default_rng(seed)
        a = rng.integers(1, P, n_hash, dtype=np.int64)[:, None]
        b = rng.integers(0, P, n_hash, dtype=np.int64)[:, None]
        x = np.arange(n_tokens * cap, dtype=np.int64)[None, :]
        H = ((a * x + b) % P).reshape(n_hash, n_tokens, cap)
        prefix = np.minimum.accumulate(H, axis=2)
        self.table = np.concatenate([np.full((n_hash, n_tokens, 1), P, dtype=np.int64), prefix], axis=2)
        self.n_hash, self.n_tokens = n_hash, n_tokens

    def signatures(self, C, chunk=500):
        """MinHash signature of each row of the count matrix: (players x n_hash)."""
        sig = np.empty((len(C), self.n_hash), dtype=np.int64)
        t = np.arange(self.n_tokens)[None, :]
        for s in range(0, len(C), chunk):
            sig[s:s + chunk] = self.table[:, t, C[s:s + chunk]].min(axis=2).T
        return sig


def estimate(sig_a, sig_b):
    """MinHash estimate of Jaccard: the share of hash functions on which the two signatures agree."""
    return (sig_a[:, None, :] == sig_b[None, :, :]).mean(2)


def s_curve(s, bands, rows):
    """Probability that a pair with Jaccard s shares at least one band bucket."""
    return 1 - (1 - np.asarray(s) ** rows) ** bands


class LSH:
    """Banding: split each signature into `bands` bands of `rows` rows; items whose band is identical share a bucket."""

    def __init__(self, bands, rows, seed=41):
        self.bands, self.rows = bands, rows
        self.mult = np.random.default_rng(seed).integers(1, 2**62, rows, dtype=np.int64).astype(np.uint64)

    def keys(self, sig):
        """One bucket key per item and band (players x bands)."""
        s = sig[:, : self.bands * self.rows].reshape(len(sig), self.bands, self.rows).astype(np.uint64)
        return (s * self.mult).sum(axis=2)                                     # wraps mod 2^64: a hash

    def query(self, sig_q, sig_db):
        """For each query row, the database rows that share at least one bucket with it."""
        kq, kd = self.keys(sig_q), self.keys(sig_db)
        found = [set() for _ in range(len(sig_q))]
        for band in range(self.bands):
            buckets = {}
            for j, key in enumerate(kd[:, band]):
                buckets.setdefault(key, []).append(j)
            for i, key in enumerate(kq[:, band]):
                found[i].update(buckets.get(key, ()))
        return found

    def candidate_pairs(self, sig):
        """All pairs (i < j) that share a bucket in at least one band."""
        k, n = self.keys(sig), len(sig)
        codes = []
        for band in range(self.bands):
            order = np.argsort(k[:, band], kind="stable")
            ks = k[order, band]
            starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
            end_of = np.repeat(np.r_[starts[1:], n], np.diff(np.r_[starts, n]))   # bucket end for each position
            cnt = end_of - np.arange(n) - 1                                         # later members in the same bucket
            if cnt.sum() == 0:
                continue
            first = np.repeat(np.arange(n), cnt)
            offset = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            a, b = order[first], order[first + 1 + offset]
            codes.append(np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b))
        if not codes:
            return np.empty((0, 2), dtype=np.int64)
        u = np.unique(np.concatenate(codes))
        return np.stack([u // n, u % n], 1)


def lsh_top_k(C, sig, bands, rows, k=10):
    """Approximate top-k neighbours: LSH candidates, verified with the exact Jaccard. Returns (lists, pairs, seconds)."""
    t0 = time.perf_counter()
    pairs = LSH(bands, rows).candidate_pairs(sig)
    J = jaccard_pairs(C, pairs[:, 0], pairs[:, 1])
    both = np.concatenate([pairs, pairs[:, ::-1]])
    Jb = np.concatenate([J, J])
    order = np.lexsort((-Jb, both[:, 0]))
    both, Jb = both[order], Jb[order]
    starts = np.searchsorted(both[:, 0], np.arange(len(C)))
    ends = np.searchsorted(both[:, 0], np.arange(len(C)), side="right")
    top = [both[s:min(e, s + k), 1] for s, e in zip(starts, ends)]
    return top, len(pairs), time.perf_counter() - t0
