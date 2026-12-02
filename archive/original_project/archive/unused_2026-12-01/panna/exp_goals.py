"""Experiments to improve the goals / scoreline model (panna.goals_model). Nothing here modifies existing files.

    OMP_NUM_THREADS=1 python -m panna.exp_goals dc        # Dixon-Coles time-decay ratings (cached), xi chosen on 2017-2023
    OMP_NUM_THREADS=1 python -m panna.exp_goals lambdas   # all lambda models, fitted 2017-2023 -> predict 2024 (cached)
    OMP_NUM_THREADS=1 python -m panna.exp_goals val       # count distributions, dependence, blends: 2024 validation table
    OMP_NUM_THREADS=1 python -m panna.exp_goals final     # refit chosen setup on 2017-2024, test 2025 once, market comparison

Selection uses 2024 only. Odds are read only in `final`, after every choice is frozen.
Outputs: EXP/goals_*.pkl caches, EXP/goals_preds.parquet (2024 validation + 2025 test per-match predictions).

Pieces
A. Lambdas (expected goals per side)
   - hgb_goals / hgb_xg: the current HistGradientBoosting Poisson models (panna.goals_model.expected_goals)
   - lgb_goals / lgb_xg: LightGBM Poisson, hyper-parameters tuned with optuna on the 2024 Poisson deviance
   - sym_goals / sym_xg: one "team perspective" model: each match gives two rows (team attacking, opponent
     defending, is_home flag), so home and away goals share one model and twice the data
   - *_dc: the same with Dixon-Coles time-decayed attack/defence ratings (goals and xG versions) added as features;
     ratings are refitted for every match day per league from strictly earlier matches only
B. Count distribution / dependence on top of the lambdas (parameters fitted by maximum likelihood on 2024):
   independent Poisson, Dixon-Coles rho, bivariate Poisson (shared component lambda3 = c * min(lh, la)),
   diagonal-inflated bivariate Poisson (Karlis & Ntzoufras 2003/2005), Conway-Maxwell-Poisson marginals (dispersion
   nu) + DC rho, negative binomial marginals, a lambda recalibration log(l') = a + b log(l).
C. Blends of lambda models, weights fitted on 2024 exact-score log loss.
"""
from __future__ import annotations

import os
import pickle
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"   # machine shared with other jobs: single thread

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.optimize import minimize

from panna.download import PROCESSED
from panna import goals_model as gm

EXP = os.path.join(os.path.expanduser("~"), ".cache", "pannadata", "processed", "exp")
os.makedirs(EXP, exist_ok=True)
G = gm.G
K = np.arange(G)
BASE_W, BASE_RHO = 0.5, -0.05          # current model (goals_results.pkl): weight on goals model, DC rho


def _p(name):
    return os.path.join(EXP, name)


def _cache(name, fn, force=False):
    path = _p(name)
    if os.path.exists(path) and not force:
        return pickle.load(open(path, "rb"))
    t = time.time()
    out = fn()
    pickle.dump(out, open(path, "wb"))
    print(f"  [{name}] {time.time() - t:.0f}s", flush=True)
    return out


# ====================================================================== Dixon-Coles time-decay ratings
def dc_ratings(F: pd.DataFrame, half_life: float, target: str = "goals", prior: float = 3.0,
               iters: int = 3) -> pd.DataFrame:
    """Per league, for every match day d: fit lambda_home = H * A_home * D_away, lambda_away = A_away * D_home
    (Maher / Dixon-Coles multiplicative Poisson) on that league's matches strictly before d, weighted
    0.5 ** (age_days / half_life), window 4 half-lives (max 4 years). Attack A_i shrunk to the league mean with
    `prior` pseudo-matches, defence D_j to 1. Fitted by iterative proportional (Poisson-likelihood) updates, warm
    started from the previous match day. target 'goals' uses hg/ag, 'xg' uses home_xg/away_xg (quasi-Poisson).
    Returns per match: dc_lh, dc_la, home_dc_att, home_dc_def, away_dc_att, away_dc_def, home_dc_n, away_dc_n."""
    hcol, acol = ("hg", "ag") if target == "goals" else ("home_xg", "away_xg")
    window = min(4 * half_life, 1460)
    out = []
    for comp, g in F.groupby("competition", sort=False):
        g = g.sort_values("date")
        teams = pd.Index(pd.unique(np.r_[g.home_team_id.values, g.away_team_id.values]))
        hi_, ai_ = teams.get_indexer(g.home_team_id), teams.get_indexer(g.away_team_id)
        days = (g.date - pd.Timestamp("2000-01-01")).dt.days.values.astype(float)
        yh, ya = g[hcol].values.astype(float), g[acol].values.astype(float)
        ok = ~(np.isnan(yh) | np.isnan(ya))
        nT = len(teams)
        A, D, H = np.full(nT, 1.3), np.ones(nT), 1.15
        res = np.full((len(g), 8), np.nan)
        udays = np.unique(days)
        for d in udays:
            lo, hi = np.searchsorted(days, d - window), np.searchsorted(days, d)
            rows = np.flatnonzero(days == d)
            if hi - lo >= 30:
                s = slice(lo, hi)
                w = 0.5 ** ((d - days[s]) / half_life) * ok[s]
                h, a = hi_[s], ai_[s]
                gh, ga = np.nan_to_num(yh[s]) * w, np.nan_to_num(ya[s]) * w
                n_t = np.bincount(h, w, nT) + np.bincount(a, w, nT)
                Abar = (gh.sum() + ga.sum()) / max(2 * w.sum(), 1e-9)
                scored = np.bincount(h, gh, nT) + np.bincount(a, ga, nT)
                conceded = np.bincount(a, gh, nT) + np.bincount(h, ga, nT)
                for _ in range(iters):
                    expA = np.bincount(h, w * H * D[a], nT) + np.bincount(a, w * D[h], nT)
                    A = (scored + prior * Abar) / (expA + prior)
                    expD = np.bincount(a, w * H * A[h], nT) + np.bincount(h, w * A[a], nT)
                    D = (conceded + prior * Abar) / (expD + prior * Abar)
                    D /= np.exp(np.average(np.log(D), weights=n_t + 1e-9))
                    H = gh.sum() / max((w * A[h] * D[a]).sum(), 1e-9)
                th, ta = hi_[rows], ai_[rows]
                res[rows] = np.c_[H * A[th] * D[ta], A[ta] * D[th], A[th], D[th], A[ta], D[ta], n_t[th], n_t[ta]]
        out.append(pd.DataFrame(res, index=g.index, columns=["dc_lh", "dc_la", "home_dc_att", "home_dc_def",
                                                             "away_dc_att", "away_dc_def", "home_dc_n", "away_dc_n"]))
    return pd.concat(out).loc[F.index]


def choose_dc(F, tr):
    """Half-life chosen by the exact-score log loss of the pure DC model (rho 0) on the 2017-2023 training matches
    (no validation data involved)."""
    rows, store = [], {}
    for target in ("goals", "xg"):
        for hl in (120, 240, 365, 540, 730):
            R = dc_ratings(F, hl, target)
            m = tr & R.dc_lh.notna().values
            lh, la = R.dc_lh.values[m], R.dc_la.values[m]
            if target == "xg":   # xG ratings -> goals: league's recent goals/xG ratio
                r = np.nan_to_num(F.lg_ratio_365.values[m], nan=1.0)
                lh, la = lh * r, la * r
            ll = score_ll(grid(np.clip(lh, .05, 6), np.clip(la, .05, 6)), F.hg.values[m], F.ag.values[m]).mean()
            rows.append({"target": target, "half_life": hl, "train score ll": ll, "n": int(m.sum())})
            store[(target, hl)] = R
            print(rows[-1], flush=True)
    T = pd.DataFrame(rows)
    best = {t: int(T[T.target == t].sort_values("train score ll").half_life.iloc[0]) for t in ("goals", "xg")}
    Rg, Rx = store[("goals", best["goals"])], store[("xg", best["xg"])]
    ratio = F.lg_ratio_365.values
    feats = pd.DataFrame(index=F.index)
    for pre, R in (("dcg", Rg), ("dcx", Rx)):
        mult = np.nan_to_num(ratio, nan=1.0) if pre == "dcx" else 1.0
        feats[f"home_{pre}_lam"] = R.dc_lh.values * mult
        feats[f"away_{pre}_lam"] = R.dc_la.values * mult
        for c in ("att", "def"):
            feats[f"home_{pre}_{c}"] = R[f"home_dc_{c}"].values
            feats[f"away_{pre}_{c}"] = R[f"away_dc_{c}"].values
    feats["home_dc_n"], feats["away_dc_n"] = Rg.home_dc_n.values, Rg.away_dc_n.values
    feats[f"dcg_lam_diff"] = feats.home_dcg_lam - feats.away_dcg_lam
    feats[f"dcx_lam_diff"] = feats.home_dcx_lam - feats.away_dcx_lam
    return {"table": T, "best": best, "feats": feats}


# ====================================================================== scoreline distributions
def _pois(lam):
    return np.exp(K[None, :] * np.log(lam[:, None]) - lam[:, None] - gammaln(K + 1)[None, :])


def grid(lh, la, rho=0.0, c3=0.0, pinf=None, nu=None, nb=None, ph=None, pa=None):
    """(n, G, G) scoreline probabilities.
    rho: Dixon-Coles low-score correction. c3: bivariate Poisson shared component lambda3 = c3 * min(lh, la)
    (means kept at lh, la). pinf: diagonal inflation (p, theta0..theta3) mixture with a draw distribution.
    nu: COM-Poisson dispersion (home, away). nb: negative binomial size (home, away)."""
    lh, la = np.asarray(lh, float), np.asarray(la, float)
    if ph is None:
        if nu is not None:
            ph, pa = com_pmf(lh, nu[0]), com_pmf(la, nu[1])
        elif nb is not None:
            ph, pa = nb_pmf(lh, nb[0]), nb_pmf(la, nb[1])
        elif c3:
            l3 = c3 * np.minimum(lh, la)
            return _bp_grid(lh - l3, la - l3, l3, rho, pinf)
        else:
            ph, pa = _pois(lh), _pois(la)
    M = ph[:, :, None] * pa[:, None, :]
    if rho:
        M[:, 0, 0] *= 1 - lh * la * rho
        M[:, 0, 1] *= 1 + lh * rho
        M[:, 1, 0] *= 1 + la * rho
        M[:, 1, 1] *= 1 - rho
    M = np.clip(M, 1e-300, None)
    M /= M.sum(axis=(1, 2), keepdims=True)
    return _inflate(M, pinf)


def _inflate(M, pinf):
    if pinf is None:
        return M
    p, th = pinf[0], np.asarray(pinf[1:])
    th = th / th.sum()
    M = (1 - p) * M
    for k, t in enumerate(th):
        M[:, k, k] += p * t
    return M


def _bp_grid(l1, l2, l3, rho=0.0, pinf=None):
    """Bivariate Poisson: X = X1 + X3, Y = X2 + X3."""
    p1, p2, p3 = _pois(l1), _pois(l2), _pois(l3)
    M = np.zeros((len(l1), G, G))
    for k in range(G):
        # P(X=i,Y=j) = sum_k p3[k] p1[i-k] p2[j-k]
        a = np.zeros((len(l1), G)); a[:, k:] = p1[:, :G - k]
        b = np.zeros((len(l1), G)); b[:, k:] = p2[:, :G - k]
        M += p3[:, k, None, None] * a[:, :, None] * b[:, None, :]
    lh, la = l1 + l3, l2 + l3
    if rho:
        M[:, 0, 0] *= 1 - lh * la * rho
        M[:, 0, 1] *= 1 + lh * rho
        M[:, 1, 0] *= 1 + la * rho
        M[:, 1, 1] *= 1 - rho
    M = np.clip(M, 1e-300, None)
    M /= M.sum(axis=(1, 2), keepdims=True)
    return _inflate(M, pinf)


_COM = {}


def com_pmf(lam, nu, kmax=30):
    """Mean-parametrised Conway-Maxwell-Poisson pmf on 0..G-1 (normalised over 0..kmax): for each nu a table of
    log-rate -> mean is built once and inverted by interpolation."""
    key = round(float(nu), 4)
    if key not in _COM:
        lr = np.linspace(-8, 8 * max(nu, 0.3) + 4, 4000)
        k = np.arange(kmax + 1)
        lp = lr[:, None] * k[None, :] - nu * gammaln(k + 1)[None, :]
        lp -= lp.max(1, keepdims=True)
        p = np.exp(lp); p /= p.sum(1, keepdims=True)
        _COM[key] = (lr, (p * k).sum(1))
    lr, mean = _COM[key]
    x = np.interp(np.asarray(lam), mean, lr)
    k = np.arange(kmax + 1)
    lp = x[:, None] * k[None, :] - nu * gammaln(k + 1)[None, :]
    lp -= lp.max(1, keepdims=True)
    p = np.exp(lp); p /= p.sum(1, keepdims=True)
    return p[:, :G]


def nb_pmf(lam, size):
    lam = np.asarray(lam)[:, None]
    k = K[None, :]
    return np.exp(gammaln(k + size) - gammaln(size) - gammaln(k + 1) + size * np.log(size / (size + lam))
                  + k * np.log(lam / (size + lam)))


def score_ll(M, hg, ag):
    hg, ag = np.minimum(hg.astype(int), G - 1), np.minimum(ag.astype(int), G - 1)
    return -np.log(np.clip(M[np.arange(len(hg)), hg, ag], 1e-12, 1))


def market_lls(M, hg, ag) -> dict:
    """Per-match log-loss vectors: exact score, 1X2, over 2.5, BTTS."""
    hg, ag = hg.astype(int), ag.astype(int)
    i, j = np.meshgrid(K, K, indexing="ij")
    P3 = np.stack([(M * (i > j)).sum((1, 2)), (M * (i == j)).sum((1, 2)), (M * (i < j)).sum((1, 2))], 1)
    y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    po = (M * ((i + j) > 2.5)).sum((1, 2))
    pb = (M * ((i > 0) & (j > 0))).sum((1, 2))
    ov, bt = (hg + ag) > 2.5, (hg > 0) & (ag > 0)
    ll = lambda p: -np.log(np.clip(p, 1e-12, 1))
    return {"score": score_ll(M, hg, ag), "1X2": ll(P3[np.arange(len(y)), y]),
            "over2.5": ll(np.where(ov, po, 1 - po)), "btts": ll(np.where(bt, pb, 1 - pb)),
            "_P3": P3, "_po": po, "_pb": pb}


def summary(M, hg, ag) -> dict:
    L = market_lls(M, hg, ag)
    return {k: round(float(v.mean()), 5) for k, v in L.items() if not k.startswith("_")}


# ---------------------------------------------------------------------- fitting distribution parameters
def fit_dist(kind, lh, la, hg, ag):
    """Maximum likelihood (exact score) of the distribution parameters for fixed lambdas. Returns (params, nll)."""
    def nll(theta):
        try:
            return score_ll(make(kind, theta, lh, la), hg, ag).mean()
        except FloatingPointError:
            return 9.0
    x0, bounds = {"poisson": ([], []),
                  "dc": ([-0.05], [(-0.3, 0.3)]),
                  "bp": ([0.05], [(0.0, 0.6)]),
                  "bp+dc": ([0.05, -0.05], [(0.0, 0.6), (-0.3, 0.3)]),
                  "dc+infl": ([-0.05, 0.02, 0.4, 0.4, 0.15], [(-0.3, 0.3), (0, 0.3), (1e-3, 1), (1e-3, 1), (1e-3, 1)]),
                  "bp+infl": ([0.05, 0.02, 0.4, 0.4, 0.15], [(0, 0.6), (0, 0.3), (1e-3, 1), (1e-3, 1), (1e-3, 1)]),
                  "com+dc": ([1.0, 1.0, -0.05], [(0.5, 2.0), (0.5, 2.0), (-0.3, 0.3)]),
                  "nb+dc": ([30.0, 30.0, -0.05], [(2, 500), (2, 500), (-0.3, 0.3)]),
                  "calib+dc": ([0.0, 1.0, 0.0, 1.0, -0.05], [(-.5, .5), (.6, 1.4), (-.5, .5), (.6, 1.4), (-.3, .3)]),
                  }[kind]
    if not x0:
        return [], score_ll(make(kind, [], lh, la), hg, ag).mean()
    r = minimize(nll, x0, method="L-BFGS-B" if kind not in ("com+dc",) else "Nelder-Mead",
                 bounds=bounds if kind != "com+dc" else None, options={"maxiter": 300})
    return list(np.round(r.x, 5)), float(r.fun)


def make(kind, th, lh, la):
    if kind == "poisson":
        return grid(lh, la)
    if kind == "dc":
        return grid(lh, la, rho=th[0])
    if kind == "bp":
        return grid(lh, la, c3=th[0])
    if kind == "bp+dc":
        return grid(lh, la, c3=th[0], rho=th[1])
    if kind == "dc+infl":
        return grid(lh, la, rho=th[0], pinf=[th[1], *th[2:5], 1e-3])
    if kind == "bp+infl":
        return grid(lh, la, c3=th[0], pinf=[th[1], *th[2:5], 1e-3])
    if kind == "com+dc":
        nu = np.clip(th[:2], 0.5, 2.0)
        return grid(lh, la, rho=th[2], nu=nu)
    if kind == "nb+dc":
        return grid(lh, la, rho=th[2], nb=th[:2])
    if kind == "calib+dc":
        return grid(np.clip(np.exp(th[0]) * lh ** th[1], .05, 6), np.clip(np.exp(th[2]) * la ** th[3], .05, 6), rho=th[4])
    raise ValueError(kind)


# ====================================================================== lambda models
def sym_maps(feats):
    """Team-perspective mapping: home_x/away_x -> team_x/opp_x; *_diff negated for the away row; rest shared."""
    pairs, diffs, shared = [], [], []
    for c in feats:
        if c.startswith("home_") and "away_" + c[5:] in feats:
            pairs.append(c[5:])
        elif c.startswith("away_") and "home_" + c[5:] in feats:
            continue
        elif c.endswith("_diff"):
            diffs.append(c)
        else:
            shared.append(c)
    return pairs, diffs, shared


def sym_frame(F, feats, rows):
    """Rows of F -> (X_home_perspective, X_away_perspective) with identical columns."""
    pairs, diffs, shared = sym_maps(feats)
    S = F.loc[rows] if not isinstance(rows, np.ndarray) else F[rows]
    def one(home):
        a, b = ("home_", "away_") if home else ("away_", "home_")
        d = {f"team_{p}": S[a + p].values for p in pairs}
        d.update({f"opp_{p}": S[b + p].values for p in pairs})
        d.update({c: (S[c].values if home else -S[c].values) for c in diffs})
        d.update({c: S[c].values for c in shared})
        d["is_home"] = np.full(len(S), 1.0 if home else 0.0)
        return pd.DataFrame(d).astype(float)
    return one(True), one(False)


def lgb_model(params, n):
    import lightgbm as lgb
    p = dict(objective="poisson", n_estimators=n, learning_rate=0.03, num_leaves=15, min_child_samples=100,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, num_threads=1, verbose=-1,
             random_state=0)
    p.update(params)
    return lgb.LGBMRegressor(**p)


def hgb_model():
    return gm._reg()


def _xg_to_goals(F, pred_fit, fit_m, pred_m, goal_col, pred):
    """Same conversion as goals_model: league's recent goals/xG ratio times a global correction from training."""
    ratio = F.lg_ratio_365.values
    fallback = 1.0
    r_fit = np.nan_to_num(ratio[fit_m], nan=fallback)
    adj = F[goal_col].values[fit_m].sum() / (pred_fit * r_fit).sum()
    return pred * np.nan_to_num(ratio[pred_m], nan=fallback) * adj


def fit_predict(kind, F, feats, fit_m, pred_m, target, params=None, n_est=600):
    """Returns (lh, la) on pred_m. kind: 'hgb' | 'lgb' | 'sym' (LightGBM on the doubled team-perspective data)."""
    hcol, acol = ("hg", "ag") if target == "goals" else ("home_xg", "away_xg")
    X = F[feats].astype(float)
    if kind in ("hgb", "lgb"):
        lam = []
        for col, gcol in ((hcol, "hg"), (acol, "ag")):
            m = fit_m & F[col].notna().values
            reg = hgb_model() if kind == "hgb" else lgb_model(params or {}, n_est)
            reg.fit(X[m], F[col].values[m].astype(float))
            pred = reg.predict(X[pred_m])
            if target == "xg":
                pred = _xg_to_goals(F, reg.predict(X[m]), m, pred_m, gcol, pred)
            lam.append(np.clip(pred, 0.05, 6))
        return tuple(lam)
    if kind == "sym":
        m = fit_m & F[hcol].notna().values & F[acol].notna().values
        Xh, Xa = sym_frame(F, feats, m)
        Xs = pd.concat([Xh, Xa], ignore_index=True)
        ys = np.r_[F[hcol].values[m], F[acol].values[m]].astype(float)
        reg = lgb_model(params or {}, n_est).fit(Xs, ys)
        Ph, Pa = sym_frame(F, feats, pred_m)
        out = []
        for P, Xf, gcol in ((Ph, Xh, "hg"), (Pa, Xa, "ag")):
            pred = reg.predict(P)
            if target == "xg":
                pred = _xg_to_goals(F, reg.predict(Xf), m, pred_m, gcol, pred)
            out.append(np.clip(pred, 0.05, 6))
        return tuple(out)
    raise ValueError(kind)


def tune_lgb(F, feats, tr, va, sym=False, n_trials=25):
    """optuna on the 2024 Poisson deviance of the goals target (home + away), early stopping on 2024 picks
    n_estimators. Returns (params, n_estimators)."""
    import lightgbm as lgb
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    X = F[feats].astype(float)
    if sym:
        m = tr & F.hg.notna().values
        Xh, Xa = sym_frame(F, feats, m)
        Xt = pd.concat([Xh, Xa], ignore_index=True); yt = np.r_[F.hg.values[m], F.ag.values[m]].astype(float)
        Vh, Va = sym_frame(F, feats, va)
        Xv = pd.concat([Vh, Va], ignore_index=True); yv = np.r_[F.hg.values[va], F.ag.values[va]].astype(float)
        sets = [(Xt, yt, Xv, yv)]
    else:
        sets = [(X[tr], F[c].values[tr].astype(float), X[va], F[c].values[va].astype(float)) for c in ("hg", "ag")]

    def objective(trial):
        params = dict(learning_rate=trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                      num_leaves=trial.suggest_int("num_leaves", 4, 48, log=True),
                      min_child_samples=trial.suggest_int("min_child_samples", 20, 800, log=True),
                      colsample_bytree=trial.suggest_float("colsample_bytree", 0.2, 1.0),
                      subsample=trial.suggest_float("subsample", 0.5, 1.0),
                      reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 30, log=True),
                      max_bin=trial.suggest_categorical("max_bin", [63, 255]))
        tot, iters = 0.0, []
        for Xa_, ya_, Xb_, yb_ in sets:
            reg = lgb_model(params, 1500)
            reg.fit(Xa_, ya_, eval_set=[(Xb_, yb_)], eval_metric="poisson",
                    callbacks=[lgb.early_stopping(50, verbose=False)])
            mu = reg.predict(Xb_)
            tot += float(np.mean(mu - yb_ * np.log(np.clip(mu, 1e-9, None))))
            iters.append(reg.best_iteration_)
        trial.set_user_attr("n", int(np.mean(iters)))
        return tot
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(objective, n_trials=n_trials)
    return st.best_params, st.best_trial.user_attrs["n"], st.best_value


# ====================================================================== stages
def load_all():
    F, feats, _ = gm.load()
    tr, va, te = gm.splits(F)
    return F, feats, tr, va, te


def stage_dc():
    F, feats, tr, va, te = load_all()
    return _cache("goals_dc.pkl", lambda: choose_dc(F, tr))


def stage_lambdas(force=False):
    F, feats, tr, va, te = load_all()
    DC = stage_dc()
    F = F.join(DC["feats"])
    dc_cols = list(DC["feats"].columns)
    feats_dc = feats + dc_cols

    def _tune():
        t = tune_lgb(F, feats, tr, va, sym=False, n_trials=8)
        return {"lgb": t, "sym": t}          # compute budget: the team-perspective model reuses the per-side params
    tuned = _cache("goals_tuned.pkl", _tune, force=force)
    print({k: v for k, v in tuned.items()}, flush=True)

    def build():
        L = {}
        L["hgb_goals"] = fit_predict("hgb", F, feats, tr, va, "goals")
        L["hgb_xg"] = fit_predict("hgb", F, feats, tr, va, "xg")
        for kind in ("lgb", "sym"):
            prm, n, _ = tuned[kind]
            for target in ("goals", "xg"):
                L[f"{kind}_{target}"] = fit_predict(kind, F, feats, tr, va, target, prm, n)
                print("  done", kind, target, flush=True)
        for target in ("goals", "xg"):
            L[f"sym_{target}_dc"] = fit_predict("sym", F, feats_dc, tr, va, target, *tuned["sym"][:2])
        L["hgb_goals_dc"] = fit_predict("hgb", F, feats_dc, tr, va, "goals")
        L["hgb_xg_dc"] = fit_predict("hgb", F, feats_dc, tr, va, "xg")
        # pure DC ratings (no ML) as a reference
        L["dc_goals_only"] = (np.clip(np.nan_to_num(F.home_dcg_lam.values[va], nan=1.4), .05, 6),
                              np.clip(np.nan_to_num(F.away_dcg_lam.values[va], nan=1.1), .05, 6))
        return L
    return _cache("goals_lambdas_val.pkl", build, force=force)


BLEND_SETS = {
    "baseline (hgb goals+xg 50/50)": ["hgb_goals", "hgb_xg"],
    "hgb + dc feats": ["hgb_goals_dc", "hgb_xg_dc"],
    "lgb": ["lgb_goals", "lgb_xg"],
    "sym": ["sym_goals", "sym_xg"],
    "sym + dc feats": ["sym_goals_dc", "sym_xg_dc"],
    "all without dc": ["hgb_goals", "hgb_xg", "lgb_goals", "lgb_xg", "sym_goals", "sym_xg"],
    "all with dc": ["hgb_goals_dc", "hgb_xg_dc", "sym_goals_dc", "sym_xg_dc"],
    "everything": ["hgb_goals", "hgb_xg", "lgb_goals", "lgb_xg", "sym_goals", "sym_xg",
                   "hgb_goals_dc", "hgb_xg_dc", "sym_goals_dc", "sym_xg_dc"],
}


def blend(L, names, w):
    w = np.asarray(w, float)
    return (sum(wi * L[n][0] for wi, n in zip(w, names)), sum(wi * L[n][1] for wi, n in zip(w, names)))


def fit_blend(L, names, hg, ag, rho=BASE_RHO):
    """Non-negative weights summing to 1 (softmax), exact-score log loss with DC rho."""
    if len(names) == 1:
        return np.array([1.0])
    def f(z):
        w = np.exp(z - z.max()); w /= w.sum()
        lh, la = blend(L, names, w)
        return score_ll(grid(lh, la, rho=rho), hg, ag).mean()
    r = minimize(f, np.zeros(len(names)), method="Nelder-Mead", options={"maxiter": 400 * len(names), "xatol": 1e-3})
    w = np.exp(r.x - r.x.max()); return w / w.sum()


def stage_val():
    F, feats, tr, va, te = load_all()
    L = stage_lambdas()
    hv, av = F.hg.values[va].astype(int), F.ag.values[va].astype(int)
    rng = np.random.default_rng(0)
    # 2-fold split of 2024 by match week for honest checks of fitted parameters
    wk = ((F.date[va] - F.date[va].min()).dt.days.values // 7)
    fold = np.isin(wk, rng.permutation(np.unique(wk))[: len(np.unique(wk)) // 2])
    rows = []
    # 1. single lambda models, DC rho fixed at the current -0.05
    for name, (lh, la) in L.items():
        rows.append({"section": "lambda model (rho -0.05)", "setup": name, **summary(grid(lh, la, rho=BASE_RHO), hv, av)})
    # 2. blends (current fixed 50/50 + fitted weights); 2-fold CV score for fitted weights
    blends = {}
    for bname, names in BLEND_SETS.items():
        if bname.startswith("baseline"):
            w = np.array([BASE_W, 1 - BASE_W])
        else:
            w = fit_blend(L, names, hv, av)
        lh, la = blend(L, names, w)
        cv = np.zeros(len(hv))
        if not bname.startswith("baseline"):
            for f_ in (fold, ~fold):
                Lf = {n: (L[n][0][~f_], L[n][1][~f_]) for n in names}
                wf = fit_blend(Lf, names, hv[~f_], av[~f_])
                lhf, laf = blend({n: (L[n][0][f_], L[n][1][f_]) for n in names}, names, wf)
                cv[f_] = score_ll(grid(lhf, laf, rho=BASE_RHO), hv[f_], av[f_])
        else:
            cv = score_ll(grid(lh, la, rho=BASE_RHO), hv, av)
        blends[bname] = (names, w, lh, la)
        rows.append({"section": "blend (rho -0.05)", "setup": bname,
                     "weights": dict(zip(names, np.round(w, 3))), **summary(grid(lh, la, rho=BASE_RHO), hv, av),
                     "score 2-fold CV": round(float(cv.mean()), 5)})
        print(rows[-1], flush=True)
    V = pd.DataFrame(rows)
    # 3. distributions on top of the baseline lambdas and the best blend (by 2-fold CV exact score)
    bl = V[V.section.str.startswith("blend")].sort_values("score 2-fold CV")
    best_blend = bl.setup.iloc[0]
    drows = []
    dist_params = {}
    for bname in ("baseline (hgb goals+xg 50/50)", best_blend):
        names, w, lh, la = blends[bname]
        for kind in ("poisson", "dc", "bp", "bp+dc", "dc+infl", "bp+infl", "com+dc", "nb+dc", "calib+dc"):
            th, _ = fit_dist(kind, lh, la, hv, av)
            M = make(kind, th, lh, la)
            cv = np.zeros(len(hv))
            for f_ in (fold, ~fold):
                thf, _ = fit_dist(kind, lh[~f_], la[~f_], hv[~f_], av[~f_])
                cv[f_] = score_ll(make(kind, thf, lh[f_], la[f_]), hv[f_], av[f_])
            dist_params[(bname, kind)] = th
            drows.append({"section": "distribution", "setup": f"{bname} | {kind}", "params": th,
                          **summary(M, hv, av), "score 2-fold CV": round(float(cv.mean()), 5)})
            print(drows[-1], flush=True)
    D = pd.DataFrame(drows)
    res = {"lambda_and_blend": V, "dist": D, "blends": {k: (v[0], v[1]) for k, v in blends.items()},
           "dist_params": dist_params, "best_blend": best_blend}
    pickle.dump(res, open(_p("goals_val.pkl"), "wb"))
    return res


def choose(res):
    """Final setup = lowest 2-fold-CV exact-score log loss among the distribution rows (on any lambdas)."""
    D = res["dist"].sort_values("score 2-fold CV")
    setup = D.setup.iloc[0]
    bname, kind = setup.split(" | ")
    return bname, kind, res["dist_params"][(bname, kind)], res["blends"][bname]


def stage_final():
    res = pickle.load(open(_p("goals_val.pkl"), "rb"))
    bname, kind, th, (names, w) = choose(res)
    print("chosen:", bname, kind, th, dict(zip(names, np.round(w, 3))), flush=True)
    F, feats, tr, va, te = load_all()
    DC = stage_dc()
    F = F.join(DC["feats"])
    feats_dc = feats + list(DC["feats"].columns)
    tuned = pickle.load(open(_p("goals_tuned.pkl"), "rb"))
    trva = tr | va

    def build():
        T = {}
        need = set(names) | {"hgb_goals", "hgb_xg"}
        for n in need:
            kind_, target = n.split("_")[0], n.split("_")[1]
            fs = feats_dc if n.endswith("_dc") else feats
            prm, nest = (tuned[kind_][0], tuned[kind_][1]) if kind_ in tuned else (None, 600)
            T[n] = fit_predict(kind_, F, fs, trva, te, target, prm, nest)
            print("  test fit", n, flush=True)
        return T
    T = _cache("goals_lambdas_test.pkl", build)
    ht, at = F.hg.values[te].astype(int), F.ag.values[te].astype(int)

    Mb = grid(BASE_W * T["hgb_goals"][0] + (1 - BASE_W) * T["hgb_xg"][0],
              BASE_W * T["hgb_goals"][1] + (1 - BASE_W) * T["hgb_xg"][1], rho=BASE_RHO)
    lh, la = blend(T, names, w)
    Mn = make(kind, th, lh, la)
    Lb, Ln = market_lls(Mb, ht, at), market_lls(Mn, ht, at)
    from panna.exp_eval import boot
    test = {}
    for k in ("score", "1X2", "over2.5", "btts"):
        test[k] = {"current": round(float(Lb[k].mean()), 5), "new": round(float(Ln[k].mean()), 5),
                   "new − current [mean, 2.5%, 97.5%]": boot(Ln[k] - Lb[k])}
    print(pd.DataFrame(test).T, flush=True)

    # ---- market comparison (odds read only here)
    from panna import odds
    Tm = F[te][["match_id", "competition", "date", "home_team", "away_team", "hg", "ag"]].copy()
    Tm["pos"] = np.arange(len(Tm))
    D = Tm.join(odds.match_odds(Tm, odds.read_odds()), how="inner")
    pos = D.pos.values
    y = np.where(ht > at, 0, np.where(ht == at, 1, 2))[pos]
    book = D[["pH", "pD", "pA"]].values
    llk = -np.log(np.clip(book[np.arange(len(y)), y], 1e-12, 1))
    mkt = {"1X2": {"n": len(D), "market": round(float(llk.mean()), 5),
                   "current": round(float(Lb["1X2"][pos].mean()), 5), "new": round(float(Ln["1X2"][pos].mean()), 5),
                   "current − market": boot(Lb["1X2"][pos] - llk), "new − market": boot(Ln["1X2"][pos] - llk)}}
    Do = D[D.pO.notna()]
    po_ = Do.pos.values
    ov = (ht[po_] + at[po_]) > 2.5
    llo = -np.log(np.clip(np.where(ov, Do.pO.values, 1 - Do.pO.values), 1e-12, 1))
    mkt["over/under 2.5"] = {"n": len(Do), "market": round(float(llo.mean()), 5),
                             "current": round(float(Lb["over2.5"][po_].mean()), 5),
                             "new": round(float(Ln["over2.5"][po_].mean()), 5),
                             "current − market": boot(Lb["over2.5"][po_] - llo),
                             "new − market": boot(Ln["over2.5"][po_] - llo)}
    print(mkt, flush=True)

    # ---- per-match predictions: 2024 validation (models fitted 2017-2023) and 2025 test (fitted 2017-2024)
    Lv = stage_lambdas()
    lhv, lav = blend(Lv, names, w)
    Mv = make(kind, th, lhv, lav)
    out = []
    for split, mask, l1, l2, M in (("val_2024", va, lhv, lav, Mv), ("test_2025", te, lh, la, Mn)):
        mk = gm.markets(M)
        out.append(pd.DataFrame({"match_id": F.match_id.values[mask], "split": split, "lambda_home": l1,
                                 "lambda_away": l2, "p_home": mk.p_home.values, "p_draw": mk.p_draw.values,
                                 "p_away": mk.p_away.values, "p_over_2.5": mk["p_over_2.5"].values,
                                 "p_btts": mk.p_btts.values, "hg": F.hg.values[mask], "ag": F.ag.values[mask]}))
    P = pd.concat(out, ignore_index=True)
    P.to_parquet(_p("goals_preds.parquet"), index=False)
    final = {"chosen": (bname, kind, th, dict(zip(names, w))), "test": test, "market": mkt,
             "test_summary_current": summary(Mb, ht, at), "test_summary_new": summary(Mn, ht, at)}
    pickle.dump(final, open(_p("goals_final.pkl"), "wb"))
    return final


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 120)
    st = sys.argv[1] if len(sys.argv) > 1 else "val"
    if st == "dc":
        r = stage_dc(); print(r["table"]); print(r["best"])
    elif st == "lambdas":
        stage_lambdas(force="--force" in sys.argv)
    elif st == "val":
        r = stage_val(); print(r["lambda_and_blend"].drop(columns=["weights"], errors="ignore")); print(r["dist"])
    elif st == "final":
        stage_final()
