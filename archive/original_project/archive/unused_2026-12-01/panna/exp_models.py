"""Learning-algorithm experiments for the 1X2 outcome model: model choice, tuning, time-decay weights, ordinal /
multinomial linear models, blending with the Poisson scoreline model, calibration / stacking, drift-normalised xG
features and feature selection. Selection uses only 2017-2023 (inner split 2017-2022 -> 2023) and the 2024
validation season; 2025 is scored once, at the end (`final`).

    python -m panna.exp_models val      # all validation experiments (~30-40 min, 2 threads) -> exp/_cache/val.pkl
    python -m panna.exp_models final    # refit the chosen pipeline on 2017-2024, score 2025 once, save predictions

Outputs: PROCESSED/exp/models_preds.parquet (match_id, season_start, pH, pD, pA for 2024 val + 2025 test),
PROCESSED/exp/models_features.parquet (drift-normalised xG features + league rates, indexed by match_id).
See experiments/models.md.
"""
from __future__ import annotations

import os
import pickle
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd

from panna.download import PROCESSED
from panna.exp_eval import boot, gb, load_base, log_loss_vec, masks

EXP = os.path.join(PROCESSED, "exp")
CACHE = os.path.join(EXP, "_cache")
os.makedirs(CACHE, exist_ok=True)
NJ = 1

# xG-based features whose level drifts with the Opta xG tagging (xelo_diff is a rating difference: left as is)
XG_FEATS = ["home_r_xf", "home_r_xa", "away_r_xf", "away_r_xa", "home_ew_xf", "home_ew_xa", "away_ew_xf",
            "away_ew_xa", "home_l30_xf", "home_l30_xa", "away_l30_xf", "away_l30_xa", "home_venue_xf",
            "home_venue_xa", "away_venue_xf", "away_venue_xa", "ew_xg_diff"]
LG = ["lg_goals_365", "lg_xg_365", "lg_ratio_365"]
KEY = ["elo_diff", "elo2_diff", "xelo_diff", "ew_xg_diff", "xi_rating_diff", "xi_value_diff", "value_vs_usual_diff",
       "league_home_win", "league_draw", "home_ppg", "away_ppg", "rest_diff", "home_draw_rate", "away_draw_rate"]


# ---------------------------------------------------------------- data
def data() -> tuple[pd.DataFrame, list[str]]:
    from panna.goals_model import league_rates
    F, feats = load_base()
    F = F.join(league_rates(F))
    tr, _, _ = masks(F)
    fill = float(F.loc[tr, "lg_ratio_365"].median())
    r = F.lg_ratio_365.fillna(fill).values
    for c in XG_FEATS:
        F[f"{c}_n"] = F[c].values * r           # xG expressed in "goals" at the league's current conversion rate
    return F, feats


def feature_sets(feats):
    norm = [f"{c}_n" if c in XG_FEATS else c for c in feats]
    return {"base": feats, "base+lg": feats + LG, "norm+lg": norm + LG, "base+norm+lg": feats + [f"{c}_n" for c in XG_FEATS] + LG}


def save_features(F):
    cols = [f"{c}_n" for c in XG_FEATS] + LG
    F.set_index("match_id")[cols].to_parquet(os.path.join(EXP, "models_features.parquet"))


def decay_w(F, mask, half_life_years):
    if not half_life_years:
        return None
    age = (F.date[mask].max() - F.date[mask]).dt.days.values / 365.25
    return 0.5 ** (age / half_life_years)


# ---------------------------------------------------------------- models
def lgbm(params=None, seed=0):
    import lightgbm as lgb
    p = dict(objective="multiclass", n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=100,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=NJ, verbose=-1,
             random_state=seed)
    p.update(params or {})
    return lgb.LGBMClassifier(**p)


def xgbm(params=None, seed=0):
    import xgboost as xgb
    p = dict(objective="multi:softprob", n_estimators=600, learning_rate=0.03, max_depth=4, min_child_weight=20,
             subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=NJ, tree_method="hist", random_state=seed)
    p.update(params or {})
    return xgb.XGBClassifier(**p)


def fit_pred(make, F, cols, fit, pred, w=None, seeds=(0,)):
    X, y = F[cols].astype(float), F.y.values
    P = 0
    for s in seeds:
        m = make(s).fit(X[fit], y[fit], sample_weight=w)
        P = P + m.predict_proba(X[pred])
    return P / len(seeds)


def linear_design(F, cols, fit):
    X = F[cols].astype(float)
    med = X[fit].median()
    Z = X.fillna(med)
    mu, sd = Z[fit].mean(), Z[fit].std().replace(0, 1)
    Z = ((Z - mu) / sd).clip(-6, 6)
    miss = X[[c for c in cols if X[c].isna().any()]].isna().astype(float).add_suffix("_na")
    return Z, miss


def multinomial_lr(F, cols, fit, pred, C=0.05):
    from sklearn.linear_model import LogisticRegression
    Z, miss = linear_design(F, cols, fit)
    Z = pd.concat([Z, miss], axis=1).values
    m = LogisticRegression(C=C, max_iter=2000).fit(Z[fit], F.y.values[fit])
    return m.predict_proba(Z[pred])


def ordinal_logit(F, cols, fit, pred):
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    Z, _ = linear_design(F, cols, fit)
    # order: away win < draw < home win
    yo = 2 - F.y.values
    res = OrderedModel(yo[fit], Z.values[fit], distr="logit").fit(method="bfgs", disp=False, maxiter=500)
    Po = res.model.predict(res.params, exog=Z.values[pred])     # columns: A, D, H
    return Po[:, ::-1]


def poisson_1x2(F, feats, fit, pred, w_goals=0.5, rho=-0.05):
    """1X2 from the Poisson / Dixon-Coles scoreline model of panna.goals_model (w and rho as chosen there on 2024)."""
    from panna.goals_model import expected_goals, markets, score_grid
    E = expected_goals(F, feats + LG, fit, pred)
    lh = w_goals * E["goals"][0] + (1 - w_goals) * E["xg"][0]
    la = w_goals * E["goals"][1] + (1 - w_goals) * E["xg"][1]
    return markets(score_grid(lh, la, rho))[["p_home", "p_draw", "p_away"]].values


# ---------------------------------------------------------------- calibration / stacking
def _logp(P):
    return np.log(np.clip(P, 1e-6, 1))


def stacker_fit(Ps, y, C=1.0):
    """Multinomial logistic on the log-probabilities of one or more members: one member = Dirichlet calibration
    (Kull et al. 2019), several = a learned log-linear blend + calibration."""
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=1000).fit(np.hstack([_logp(P) for P in Ps]), y)


def stacker_pred(m, Ps):
    return m.predict_proba(np.hstack([_logp(P) for P in Ps]))


def temp_fit(P, y):
    from scipy.optimize import minimize_scalar
    L = _logp(P)
    f = lambda t: log_loss_vec(_softmax(L / t), y).mean()
    return minimize_scalar(f, bounds=(0.5, 2.0), method="bounded").x


def _softmax(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)


def geo_blend(Ps, ws):
    return _softmax(sum(w * _logp(P) for w, P in zip(ws, Ps)))


def cv_on_val(F, va, fit_fn, pred_fn, k=10):
    """Honest validation score for anything fitted on 2024 itself (calibrators, blends): grouped K-fold by
    calendar week inside 2024, each fold predicted by a calibrator fitted on the other folds."""
    from sklearn.model_selection import GroupKFold
    y = F.y.values[va]
    wk = ((F.date[va] - F.date[va].min()).dt.days.values // 7)
    out = np.zeros((va.sum(), 3))
    idx = np.arange(va.sum())
    for a, b in GroupKFold(k).split(idx, y, wk):
        out[b] = pred_fn(fit_fn(a, y[a]), b)
    return out


# ---------------------------------------------------------------- tuning (inner split: 2017-2022 -> 2023)
def tune(F, cols, kind="lgbm", n_trials=40):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tr, _, _ = masks(F)
    a = tr & (F.season_start <= 2022).values
    b = tr & (F.season_start == 2023).values
    X, y = F[cols].astype(float), F.y.values

    def obj(t):
        if kind == "lgbm":
            p = dict(learning_rate=0.03, n_estimators=2000,
                     num_leaves=t.suggest_int("num_leaves", 4, 48, log=True),
                     min_child_samples=t.suggest_int("min_child_samples", 20, 800, log=True),
                     colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
                     subsample=t.suggest_float("subsample", 0.5, 1.0),
                     reg_lambda=t.suggest_float("reg_lambda", 1e-3, 50, log=True),
                     min_split_gain=t.suggest_float("min_split_gain", 0, 0.5),
                     max_bin=t.suggest_categorical("max_bin", [63, 127, 255]))
            import lightgbm as lgb
            m = lgbm(p).fit(X[a], y[a], eval_set=[(X[b], y[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
            t.set_user_attr("n", int(m.best_iteration_))
            return m.best_score_["valid_0"]["multi_logloss"]
        p = dict(learning_rate=0.03, n_estimators=2000, early_stopping_rounds=100, eval_metric="mlogloss",
                 max_depth=t.suggest_int("max_depth", 2, 7),
                 min_child_weight=t.suggest_float("min_child_weight", 1, 300, log=True),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
                 subsample=t.suggest_float("subsample", 0.5, 1.0),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-2, 100, log=True),
                 gamma=t.suggest_float("gamma", 0, 2))
        m = xgbm(p).fit(X[a], y[a], eval_set=[(X[b], y[b])], verbose=False)
        t.set_user_attr("n", int(m.best_iteration) + 1)
        return float(m.evals_result()["validation_0"]["mlogloss"][m.best_iteration])

    st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=0))
    st.optimize(obj, n_trials=n_trials)
    p = dict(st.best_params)
    # refit on 2017-2023: ~ +15% iterations for the extra season of data
    p["n_estimators"] = int(st.best_trial.user_attrs["n"] * 1.15)
    p["learning_rate"] = 0.03
    return p, st.best_value


def perm_select(F, cols, params, n_repeats=3):
    """Permutation importance (log loss) on the inner 2023 holdout; returns features with importance <= 0."""
    from sklearn.inspection import permutation_importance
    tr, _, _ = masks(F)
    a = tr & (F.season_start <= 2022).values
    b = tr & (F.season_start == 2023).values
    X, y = F[cols].astype(float), F.y.values
    m = lgbm(params).fit(X[a], y[a])
    r = permutation_importance(m, X[b], y[b], scoring="neg_log_loss", n_repeats=n_repeats, random_state=0, n_jobs=1)
    imp = pd.Series(r.importances_mean, index=cols).sort_values()
    return imp


# ---------------------------------------------------------------- validation run
def run_val():
    t0 = time.time()
    F, feats = data()
    save_features(F)
    tr, va, te = masks(F)
    y, yv = F.y.values, F.y.values[va]
    S = feature_sets(feats)
    R, P = [], {}
    cpath = os.path.join(CACHE, "val.pkl")
    if os.path.exists(cpath):
        R, P = pickle.load(open(cpath, "rb"))

    def rec(name, Pv, note=""):
        P[name] = Pv
        R[:] = [r for r in R if r["model"] != name]
        R.append({"model": name, "val log loss": float(log_loss_vec(Pv, yv).mean()), "note": note})
        print(f"{time.time() - t0:7.0f}s  {name:55s} {R[-1]['val log loss']:.5f}  {note}", flush=True)
        pickle.dump((R, P), open(cpath, "wb"))

    def have(name):
        return name in P

    # 1. reference and feature sets with the reference learner
    for k, cols in S.items():
        if not have(f"HGB ref [{k}]"):
            rec(f"HGB ref [{k}]", fit_pred(lambda s: gb(), F, cols, tr, va))
    # 2. LightGBM / XGBoost defaults
    if not have("LGBM default [base]"):
        rec("LGBM default [base]", fit_pred(lambda s: lgbm(seed=s), F, S["base"], tr, va))
    # 3. Optuna (inner split) for LightGBM on base and norm+lg, XGBoost on base
    tp = os.path.join(CACHE, "tuned.pkl")
    T = pickle.load(open(tp, "rb")) if os.path.exists(tp) else {}
    for key, kind, fs in [("lgbm base", "lgbm", "base")]:      # budget cut (shared machine): one study only
        if key not in T:
            T[key] = tune(F, S[fs], kind, n_trials=40 if kind == "lgbm" else 25)
            pickle.dump(T, open(tp, "wb"))
            print("tuned", key, T[key], flush=True)
    for key, kind, fs in [("lgbm base", "lgbm", "base")]:
        name = f"{kind.upper()} tuned [{fs}]"
        mk = (lambda s, p=T[key][0]: lgbm(p, s)) if kind == "lgbm" else (lambda s, p=T[key][0]: xgbm(p, s))
        if not have(name):
            rec(name, fit_pred(mk, F, S[fs], tr, va), f"inner-2023 LL {T[key][1]:.5f}")
    pL = T["lgbm base"][0]
    # LGBM tuned params on the other feature sets
    for fs in ("norm+lg",):
        if not have(f"LGBM tuned [{fs}]"):
            rec(f"LGBM tuned [{fs}]", fit_pred(lambda s: lgbm(pL, s), F, S[fs], tr, va))
    # 4. time-decay sample weights (half-life in years)
    for h in (2, 5):
        n = f"LGBM tuned [base] decay hl={h}y"
        if not have(n):
            rec(n, fit_pred(lambda s: lgbm(pL, s), F, S["base"], tr, va, w=decay_w(F, tr, h)))
    # 5. feature selection by permutation importance on the inner 2023 holdout
    sp = os.path.join(CACHE, "perm.pkl")
    if not os.path.exists(sp):
        pickle.dump(perm_select(F, S["base"], pL), open(sp, "wb"))
    imp = pickle.load(open(sp, "rb"))
    keep = [c for c in S["base"] if imp[c] > 0]
    if not have("LGBM tuned [base, perm>0]"):
        rec("LGBM tuned [base, perm>0]", fit_pred(lambda s: lgbm(pL, s), F, keep, tr, va), f"{len(keep)} features")
    # 6. seed bagging
    if not have("LGBM tuned [base] x3 seeds"):
        rec("LGBM tuned [base] x3 seeds", fit_pred(lambda s: lgbm(pL, s), F, S["base"], tr, va, seeds=range(3)))
    # 7. linear models
    if not have("multinomial LR [all base]"):
        rec("multinomial LR [all base]", multinomial_lr(F, S["base"], tr, va))
    if not have("multinomial LR [key]"):
        rec("multinomial LR [key]", multinomial_lr(F, KEY, tr, va, C=1.0))
    if not have("ordinal logit [key]"):
        rec("ordinal logit [key]", ordinal_logit(F, KEY, tr, va))
    # 8. Poisson scoreline model
    if not have("Poisson-DC scoreline 1X2"):
        rec("Poisson-DC scoreline 1X2", poisson_1x2(F, feats, tr, va))
    pickle.dump((R, P), open(cpath, "wb"))
    return F, R, P, imp


def stack_report(F, P):
    """Calibration, blends and stacks, all scored on 2024 with 10-fold grouped (by week) CV inside 2024."""
    _, va, _ = masks(F)
    yv = F.y.values[va]
    rows = []

    def add(name, Pv, note=""):
        rows.append({"model": name, "val log loss": float(log_loss_vec(Pv, yv).mean()), "note": note})
        print(f"{name:60s} {rows[-1]['val log loss']:.5f} {note}", flush=True)
        return Pv

    best_gbm = min([k for k in P if k.startswith(("LGBM", "XGB", "HGB"))], key=lambda k: log_loss_vec(P[k], yv).mean())
    print("best single GBM on val:", best_gbm)
    members = {"gbm": P[best_gbm], "hgb": P["HGB ref [base]"], "pois": P["Poisson-DC scoreline 1X2"],
               "ord": P["ordinal logit [key]"], "mlr": P["multinomial LR [all base]"],
               "lgbm_norm": P["LGBM tuned [norm+lg]"]}
    for nm, Pm in [("gbm", members["gbm"]), ("hgb", members["hgb"])]:
        add(f"temperature [{nm}]", cv_on_val(F, va, lambda a, ya, Pm=Pm: temp_fit(Pm[a], ya),
                                              lambda t, b, Pm=Pm: _softmax(_logp(Pm[b]) / t)))
        add(f"Dirichlet [{nm}]", cv_on_val(F, va, lambda a, ya, Pm=Pm: stacker_fit([Pm[a]], ya, C=1.0),
                                            lambda m, b, Pm=Pm: stacker_pred(m, [Pm[b]])))
    combos = {"gbm+pois": ["gbm", "pois"], "hgb+pois": ["hgb", "pois"], "gbm+hgb+pois": ["gbm", "hgb", "pois"],
              "gbm+pois+ord": ["gbm", "pois", "ord"], "gbm+ord": ["gbm", "ord"],
              "gbm+lgbm_norm+pois": ["gbm", "lgbm_norm", "pois"], "gbm+pois+mlr": ["gbm", "pois", "mlr"]}
    for cname, ms in combos.items():
        Ps = [members[m] for m in ms]
        # (a) geometric (log-linear) blend with non-negative weights summing to 1, grid-searched in CV
        grid = _simplex(len(Ps))
        def fit_g(a, ya, Ps=Ps):
            return min(grid, key=lambda w: log_loss_vec(geo_blend([p[a] for p in Ps], w), ya).mean())
        add(f"geo-blend [{cname}]", cv_on_val(F, va, fit_g, lambda w, b, Ps=Ps: geo_blend([p[b] for p in Ps], w)))
        # (b) linear opinion pool
        def fit_l(a, ya, Ps=Ps):
            return min(grid, key=lambda w: log_loss_vec(sum(wi * p[a] for wi, p in zip(w, Ps)), ya).mean())
        add(f"linear blend [{cname}]", cv_on_val(F, va, fit_l, lambda w, b, Ps=Ps: sum(wi * p[b] for wi, p in zip(w, Ps))))
        # (c) multinomial-logistic stack on log-probs (blend + Dirichlet calibration)
        add(f"LR stack [{cname}]", cv_on_val(F, va, lambda a, ya, Ps=Ps: stacker_fit([p[a] for p in Ps], ya, C=0.1),
                                             lambda m, b, Ps=Ps: stacker_pred(m, [p[b] for p in Ps])))
    # also: plain fixed 50/50 geometric and linear blends (no fitting on 2024)
    add("geo 50/50 [gbm+pois] (no fit)", geo_blend([members["gbm"], members["pois"]], [0.5, 0.5]))
    add("linear 50/50 [gbm+pois] (no fit)", 0.5 * members["gbm"] + 0.5 * members["pois"])
    return pd.DataFrame(rows), best_gbm


def _simplex(k, step=0.05):
    if k == 1:
        return [(1.0,)]
    g = np.round(np.arange(0, 1 + 1e-9, step), 4)
    if k == 2:
        return [(a, 1 - a) for a in g]
    return [(a, b, round(1 - a - b, 4)) for a in g for b in g if a + b <= 1 + 1e-9]


# ---------------------------------------------------------------- final pipeline (run once)
MEMBERS = {   # name in the validation cache -> how to refit it on 2017-2024
    "gbm": "LGBM tuned [norm+lg]",
    "pois": "Poisson-DC scoreline 1X2",
    "mlr": "multinomial LR [all base]",
}
STACK = "LR stack"   # multinomial logistic on the members' log-probabilities, C=0.1, fitted on 2024


def run_final():
    from panna.exp_eval import score_probs
    F, feats = data()
    tr, va, te = masks(F)
    trva = tr | va
    y = F.y.values
    S = feature_sets(feats)
    R, P = pickle.load(open(os.path.join(CACHE, "val.pkl"), "rb"))
    T = pickle.load(open(os.path.join(CACHE, "tuned.pkl"), "rb"))
    pL = T["lgbm base"][0]
    refit = {"LGBM tuned [norm+lg]": lambda: fit_pred(lambda s: lgbm(pL, s), F, S["norm+lg"], trva, te),
             "LGBM tuned [base] x3 seeds": lambda: fit_pred(lambda s: lgbm(pL, s), F, S["base"], trva, te, seeds=range(3)),
             "Poisson-DC scoreline 1X2": lambda: poisson_1x2(F, feats, trva, te),
             "ordinal logit [key]": lambda: ordinal_logit(F, KEY, trva, te),
             "multinomial LR [all base]": lambda: multinomial_lr(F, S["base"], trva, te)}
    names = list(MEMBERS.values())
    Pv = [P[n] for n in names]
    Pt = [refit[n]() for n in names]
    # validation predictions of the pipeline: out-of-fold (by week) inside 2024, so they are honest
    Pv_stack = cv_on_val(F, va, lambda a, ya: stacker_fit([p[a] for p in Pv], ya, C=0.1),
                         lambda m, b: stacker_pred(m, [p[b] for p in Pv]))
    m = stacker_fit(Pv, y[va], C=0.1)
    Pt_stack = stacker_pred(m, Pt)
    out = score_probs(Pv_stack, Pt_stack)
    # reference: gb() on the 85 features refitted on 2017-2024
    Pt_ref = fit_pred(lambda s: gb(), F, S["base"], trva, te)
    ll_ref, ll_new = log_loss_vec(Pt_ref, y[te]), log_loss_vec(Pt_stack, y[te])
    out["test reference (gb, 85 feats)"] = round(float(ll_ref.mean()), 5)
    out["test new - reference [mean, lo, hi]"] = boot(ll_new - ll_ref)
    for n, p in zip(MEMBERS, Pt):
        out[f"test member {n}"] = round(float(log_loss_vec(p, y[te]).mean()), 5)
        out[f"test member {n} - reference"] = boot(log_loss_vec(p, y[te]) - ll_ref)
    out["stack coefficients"] = np.round(m.coef_, 3).tolist()
    # RPS for completeness
    def rps(Pp, yy):
        c, o = np.cumsum(Pp, 1)[:, :2], np.cumsum(np.eye(3)[yy], 1)[:, :2]
        return ((c - o) ** 2).sum(1) / 2
    out["test RPS new / reference"] = (round(float(rps(Pt_stack, y[te]).mean()), 5), round(float(rps(Pt_ref, y[te]).mean()), 5))
    pv = pd.DataFrame(Pv_stack, columns=["pH", "pD", "pA"]).assign(match_id=F.match_id.values[va], season_start=VAL_)
    pt = pd.DataFrame(Pt_stack, columns=["pH", "pD", "pA"]).assign(match_id=F.match_id.values[te], season_start=TEST_)
    pd.concat([pv, pt])[["match_id", "season_start", "pH", "pD", "pA"]].to_parquet(os.path.join(EXP, "models_preds.parquet"), index=False)
    pickle.dump({"out": out, "Pt": Pt, "Pt_ref": Pt_ref, "Pt_stack": Pt_stack}, open(os.path.join(CACHE, "final.pkl"), "wb"))
    return out


VAL_, TEST_ = 2024, 2025


if __name__ == "__main__":
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
    step = sys.argv[1] if len(sys.argv) > 1 else "val"
    if step == "val":
        F, R, P, imp = run_val()
        print(pd.DataFrame(R).sort_values("val log loss").to_string(index=False))
        print("perm importance (inner 2023), lowest 15:\n", imp.head(15).round(5))
        S, best = stack_report(F, P)
        S.to_csv(os.path.join(CACHE, "stack.csv"), index=False)
        pd.DataFrame(R).to_csv(os.path.join(CACHE, "single.csv"), index=False)
    elif step == "final":
        for k, v in run_final().items():
            print(f"{k}: {v}")
