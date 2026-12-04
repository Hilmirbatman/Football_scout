"""Similarity features per decision window, the regression tests and the budget-matched backtest."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scouting import data as D
from scouting import minhash as M

PR = D.PROTOCOL


def _z(x):
    return (x - x.mean()) / x.std()


def window_features(d, C, season, mh, lsh, ref_ages=None, cap=None, ages=None):
    """For one decision window: each affordable candidate's similarity to every reference player (exact Jaccard),
    whether LSH retrieved him for that reference, and his similarity to the placebo ('typical') players."""
    pool, ref, plc = D.pool(d, season, cap, ages), D.references(d, season, ages=ref_ages), D.placebo(d, season)
    ip, ir, ic = (d.index.get_indexer(x.index) for x in (pool, ref, plc))
    J = M.jaccard(C[ip], C[ir])                                     # candidates x references
    found = lsh.query(mh.signatures(C[ir]), mh.signatures(C[ip]))   # per reference: retrieved candidate rows
    hit = np.zeros_like(J, dtype=bool)
    for r, rows in enumerate(found):
        hit[list(rows), r] = True
    J_lsh = np.where(hit, J, -np.inf)                               # what the LSH search can see
    out = pool.copy()
    out["star_max"] = J.max(1)
    out["star_top3"] = np.sort(J, 1)[:, -3:].mean(1)
    out["star_lsh"] = J_lsh.max(1)                                  # -inf: not retrieved for any reference
    out["nearest_ref"] = ref.player_name.values[J.argmax(1)]
    out["nearest_ref_row"] = ir[J.argmax(1)]
    Jp = M.jaccard(C[ip], C[ic])
    self_pair = pool.player_id.values[:, None] == plc.player_id.values[None, :]
    Jp[self_pair] = -np.inf                                         # a candidate is never compared with himself
    out["placebo_max"] = Jp.max(1)
    # recall of each reference's exact top-10 candidates among the LSH-retrieved ones
    top10 = np.argsort(-J, 0)[:10]
    recall = np.mean([hit[top10[:, r], r].mean() for r in range(J.shape[1])])
    checked = hit.mean()
    return out, {"season": season, "pool": len(pool), "lsh_recall_top10": recall, "share_checked": checked,
                 "placebo_self_pairs_removed": int(self_pair.sum())}


def choose_lsh(d, C, mh, season, grid):
    """Recall of each reference's exact top-10 candidates and share of pairs checked, for each bands x rows setting."""
    rows = []
    for b, r in grid:
        _, a = window_features(d, C, season, mh, M.LSH(b, r))
        rows.append({"bands": b, "rows": r, "threshold": (1 / b) ** (1 / r),
                     "recall_top10": a["lsh_recall_top10"], "share_checked": a["share_checked"]})
    return pd.DataFrame(rows)


def build(d, C, mh, lsh, seasons, ref_ages=None, cap=None, ages=None):
    parts, audit = [], []
    for s in seasons:
        f, a = window_features(d, C, s, mh, lsh, ref_ages, cap, ages)
        parts.append(f)
        audit.append(a)
    A = pd.concat(parts)
    for c in ["star_max", "star_top3", "placebo_max"]:
        A[c + "_z"] = A.groupby("season_start")[c].transform(_z)
    A["output"] = D.current_output(d).reindex(A.index)
    return A, pd.DataFrame(audit)


# ---------------------------------------------------------------- 1. does resemblance carry information? (OLS)
CONTROLS = "log_value + age + age2 + log_minutes + C(competition) + C(season_start)"


def ols(A, terms):
    D_ = A.dropna(subset=["growth", "age"])
    m = smf.ols(f"growth ~ {terms} + {CONTROLS}", D_).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D_.player_id)[0]})
    rows = []
    for t in terms.split(" + "):
        lo, hi = m.conf_int().loc[t]
        rows.append({"term": t, "coef": m.params[t], "low": lo, "high": hi, "p": m.pvalues[t],
                     "pct_per_sd": 100 * (np.exp(m.params[t]) - 1), "n": int(m.nobs)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. does similarity improve predictions? (ridge)
SIM = ["star_max_z", "star_top3_z", "placebo_max_z"]


def _ridge(stats, with_sim):
    num = ["age", "age2", "log_value", "log_minutes"] + stats + (SIM if with_sim else [])
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                             ("league", OneHotEncoder(handle_unknown="ignore"), ["competition"])])
    return make_pipeline(pre, Ridge(alpha=PR["ridge_alpha"])), num + ["competition"]


def ridge_predictions(A, stats):
    """Rolling: each evaluation window is predicted by models trained only on earlier windows (outcome known by then)."""
    out, done = [], {}
    for s in sorted(A.season_start.unique()):
        train = A[(A.season_start < s) & A.growth.notna() & A.age.notna()]
        test = A[A.season_start == s].copy()
        if train.season_start.nunique() < 2:
            continue
        for name, flag in [("ridge_base", False), ("ridge_sim", True)]:
            model, cols = _ridge(stats, flag)
            model.fit(train[cols], train.growth)
            test[name] = model.predict(test[cols])
            # error range: 90th percentile of absolute errors on the previous window, predicted out of sample
            prev = done.get(train.season_start.max())
            err = None if prev is None else (prev[name] - prev.growth).abs().dropna()
            test[name + "_err90"] = np.quantile(err, 0.9) if err is not None and len(err) else np.nan
        done[s] = test
        out.append(test)
    return pd.concat(out)


def ridge_metrics(R, seasons, reps=2000, seed=41):
    """Out-of-sample RMSE and rank correlation of each model; paired bootstrap of the difference over players."""
    E = R[R.season_start.isin(seasons) & R.growth.notna()]
    rows = []
    for m in ["ridge_base", "ridge_sim"]:
        rows.append({"model": m, "n": len(E), "rmse": np.sqrt(np.mean((E[m] - E.growth) ** 2)),
                     "spearman": spearmanr(E[m], E.growth).statistic})
    rng = np.random.default_rng(seed)
    pid = pd.factorize(E.player_id)[0]
    groups = [np.flatnonzero(pid == g) for g in range(pid.max() + 1)]
    diffs = []
    for _ in range(reps):
        ix = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        e = E.iloc[ix]
        diffs.append([np.sqrt(np.mean((e.ridge_sim - e.growth) ** 2)) - np.sqrt(np.mean((e.ridge_base - e.growth) ** 2)),
                      spearmanr(e.ridge_sim, e.growth).statistic - spearmanr(e.ridge_base, e.growth).statistic])
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    delta = {"rmse_diff": rows[1]["rmse"] - rows[0]["rmse"], "rmse_low": lo[0], "rmse_high": hi[0],
             "spearman_diff": rows[1]["spearman"] - rows[0]["spearman"], "spearman_low": lo[1], "spearman_high": hi[1]}
    return pd.DataFrame(rows), delta


# ---------------------------------------------------------------- 3. would it have helped a club? (backtest)
STRATEGIES = {                          # score: higher = picked first
    "star-like (LSH)": lambda w: w.star_lsh,
    "cheapest": lambda w: -w.value,
    "current output": lambda w: w.output,
    "ridge without similarity": lambda w: w.ridge_base,
    "ridge with similarity": lambda w: w.ridge_sim,
    "placebo (median-like)": lambda w: w.placebo_max,
}


def band_quota(w, n=PR["backtest_picks_per_window"], bands=None):
    """Picks per price band, proportional to the pool (largest remainder), identical for every strategy."""
    band = pd.cut(w.value, bands or PR["price_bands_eur"], labels=False, include_lowest=True)
    share = band.value_counts().sort_index() / len(w) * n
    q = np.floor(share).astype(int)
    q[(share - q).sort_values(ascending=False).index[: n - q.sum()]] += 1
    return band, q


def backtest(R, seasons, strategies=None, bands=None):
    """Each strategy picks the same number of players per price band in every window; random = the band-weighted pool."""
    strategies = STRATEGIES if strategies is None else strategies
    picks, expected = [], []
    for s in seasons:
        w = R[R.season_start == s].copy()
        band, q = band_quota(w, bands=bands)
        w["band"] = band
        # scenarios (not bounds): missing outcomes set to the window's 10th / 90th percentile
        lo, hi = np.nanpercentile(w.growth, [10, 90])
        w["growth_p10"], w["growth_p90"] = w.growth.fillna(lo), w.growth.fillna(hi)
        # true bounds for a yes/no outcome: did the value increase? missing = no (low) or yes (high)
        known = w.value_next.notna()
        w["increase"] = np.where(known, (w.value_next > w.value).astype(float), np.nan)
        w["increase_low"], w["increase_high"] = w.increase.fillna(0.0), w.increase.fillna(1.0)
        for name, score in strategies.items():
            w["_s"] = score(w)
            chosen = [w[w.band == b].nlargest(k, "_s") for b, k in q.items() if k > 0]
            picks.append(pd.concat(chosen).assign(strategy=name))
        weight = w.band.map(q / w.band.value_counts())                 # random: each pool player weighted by its band's quota
        picks.append(w.assign(strategy="random", weight=weight))
    P = pd.concat(picks)
    P["weight"] = P.weight.fillna(1.0)
    return P


def summarise(P, reps=2000, seed=41):
    """Strategy results. The interval for 'difference to random' resamples PLAYERS (all their seasons together) and
    recomputes the strategy and the random baseline on the same draw, so repeated players and shared uncertainty count."""
    rng = np.random.default_rng(seed)
    ids, uniq = pd.factorize(P.player_id)
    P = P.assign(_id=ids)
    B = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=reps).astype(float)   # reps x players
    seasons = sorted(P.season_start.unique())

    def wmean(x, ww):
        ok = x.notna()
        return np.average(x[ok], weights=ww[ok]) if ok.any() else np.nan

    def window_means(g):
        """Mean over windows of each window's weighted mean observed growth: point value and bootstrap replicates."""
        point, boot = [], []
        for s in seasons:
            x = g[(g.season_start == s) & g.growth.notna()]
            point.append(np.average(x.growth, weights=x.weight) if len(x) else np.nan)
            bw = B[:, x._id.values] * x.weight.values
            den = bw.sum(1)
            boot.append(np.divide(bw @ x.growth.values, den, out=np.full(reps, np.nan), where=den > 0))
        return np.nanmean(point), np.nanmean(np.array(boot), axis=0)

    rnd_point, rnd_boot = window_means(P[P.strategy == "random"])
    rows = []
    for name, g in P.groupby("strategy", sort=False):
        w = g.weight
        obs = g.growth.notna()
        r = {"strategy": name, "picks": round(w.sum()), "mean_price_m": np.average(g.value, weights=w) / 1e6,
             "coverage": np.average(obs, weights=w), "mean_log_growth": wmean(g.growth, w),
             "scenario_p10": np.average(g.growth_p10, weights=w), "scenario_p90": np.average(g.growth_p90, weights=w),
             "increase_rate": wmean(g.increase, w),
             "increase_low": np.average(g.increase_low, weights=w), "increase_high": np.average(g.increase_high, weights=w),
             "regular_next": wmean(g.regular_next, w),
             "eur_gain_per_eur": (np.average((g.value_next - g.value)[obs], weights=w[obs]) /
                                  np.average(g.value[obs], weights=w[obs]))}
        if name != "random":
            point, boot = window_means(g)
            diffs = boot - rnd_boot
            r["diff_vs_random"] = point - rnd_point
            r["diff_low"], r["diff_high"] = np.nanpercentile(diffs, [2.5, 97.5])
        rows.append(r)
    return pd.DataFrame(rows)


def explain(C, i, j, cols, typical, k=3):
    """Why candidate i resembles reference j: the shared tokens where both are furthest above a typical CM."""
    shared = np.minimum(C[i], C[j]).astype(float)
    lift = shared / np.maximum(typical, 1)
    top = np.argsort(-lift)[:k]
    return ", ".join(cols[t].replace("tok:", "") for t in top if shared[t] > 0)


def self_identification(d, C, s0, s1):
    """Representation check: does a CM's season-s0 set find his own season-s1 set among all season-s1 CMs?"""
    a = d[(d.season_start == s0) & (d.group == "CM")]
    b = d[(d.season_start == s1) & (d.group == "CM")]
    common = a[a.player_id.isin(b.player_id)]
    J = M.jaccard(C[d.index.get_indexer(common.index)], C[d.index.get_indexer(b.index)])
    col = pd.Index(b.player_id).get_indexer(common.player_id)
    own = J[np.arange(len(common)), col]
    rank = (J > own[:, None]).sum(1) + 1
    return {"players": len(common), "top1": (rank == 1).mean(), "top10": (rank <= 10).mean(),
            "median_rank": np.median(rank), "own_jaccard": np.median(own), "random_pair_jaccard": np.median(J)}


def excess_shingles(raw, d):
    """Counts above the median 2016 central midfielder (floored at 0): only what a player does MORE than usual."""
    dev = ((d.season_start == 2016) & (d.group == "CM")).values
    typical = np.quantile(raw[dev], 0.5, axis=0).round().astype(raw.dtype)
    return np.maximum(raw - typical, 0), typical
