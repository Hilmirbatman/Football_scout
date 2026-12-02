"""Goals model: predict each team's expected goals before the match, turn them into a full scoreline distribution,
and read off every market (1X2, over/under, both teams to score, clean sheets, correct score).

    python -m panna.goals_model        # ~3 min -> PROCESSED/goals_results.pkl, goals_predictions_2025.csv

1. Expected goals per team: two Poisson gradient-boosting regressions (home goals, away goals) on all pre-match
   features from panna.match_features (Elo variants, xG form, lineup, congestion, rotation, stakes...).
   Two targets are compared:
     - goals:  trained on the actual goals scored (noisy: a 0.4 xG chance is either 0 or 1 goal)
     - xG:     trained on the match xG (smoother), then rescaled so the mean equals the mean goals in training
     - blend:  w * goals model + (1 - w) * xG model, w chosen on 2024
2. Scorelines: independent Poisson goals with the Dixon-Coles correction for 0-0, 1-0, 0-1 and 1-1
   (parameter rho fitted on 2024). Grid up to 10 goals each.
3. Markets from the grid: P(home/draw/away), P(over 0.5..4.5 goals), P(both teams score), clean sheets,
   most likely scores.
4. Evaluation on the 2025 test season (models refitted on 2017-2024): log loss of the exact score, 1X2,
   over/under 2.5 and both-teams-to-score; calibration; and against bookmaker closing odds for 1X2 and
   over/under 2.5 (European main leagues only have over/under odds).
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import poisson

from panna.download import PROCESSED
from panna.matches import TEST, TRAIN_MAX, VAL

G = 11                                            # goals 0..10
MAIN_KEY = "all features"                         # best 1X2 classifier from panna.match_features


# ---------------------------------------------------------------- data
def load() -> tuple[pd.DataFrame, list[str], dict]:
    P = pickle.load(open(os.path.join(PROCESSED, "match_results_plus.pkl"), "rb"))
    base = pickle.load(open(os.path.join(PROCESSED, "match_results.pkl"), "rb"))["matches"]
    F = P["matches"].merge(base[["match_id", "home_xg", "away_xg"]], on="match_id", how="left")
    F.index = P["matches"].index
    F = F.join(league_rates(F))
    return F, P["outcome"]["features"] + LEAGUE_RATE_FEATURES, P["outcome"]


LEAGUE_RATE_FEATURES = ["lg_goals_365", "lg_xg_365", "lg_ratio_365"]


def league_rates(F: pd.DataFrame) -> pd.DataFrame:
    """The league's goals and xG per match over the previous 365 days (strictly before the match day), and the
    goals-to-xG ratio. Our xG per match drifts upwards over the seasons (Opta tagging changes) while goals don't,
    so a fixed xG-to-goals conversion goes stale; this ratio tracks the current level without looking ahead."""
    d = F.assign(tot=F.hg + F.ag, txg=F.home_xg + F.away_xg, has=F.home_xg.notna() & F.away_xg.notna())
    d["tot_x"] = np.where(d.has, d.tot, 0.0)
    d["txg"] = d.txg.fillna(0.0)
    day = d.groupby(["competition", "date"]).agg(goals=("tot", "sum"), n=("tot", "size"), goals_x=("tot_x", "sum"),
                                                xg=("txg", "sum"), nx=("has", "sum")).reset_index()
    out = []
    for comp, g in day.groupby("competition"):
        r = g.set_index("date")[["goals", "n", "goals_x", "xg", "nx"]].rolling("365D", closed="left").sum()
        r["competition"] = comp
        out.append(r.reset_index())
    R = pd.concat(out)
    R["lg_goals_365"] = np.where(R.n >= 50, R.goals / R.n, np.nan)
    R["lg_xg_365"] = np.where(R.nx >= 50, R.xg / R.nx.clip(lower=1), np.nan)
    R["lg_ratio_365"] = np.where(R.nx >= 50, R.goals_x / R.xg.where(R.xg > 0), np.nan)
    m = F[["competition", "date"]].merge(R[["competition", "date"] + LEAGUE_RATE_FEATURES], on=["competition", "date"],
                                         how="left")
    m.index = F.index
    return m[LEAGUE_RATE_FEATURES]


def splits(F: pd.DataFrame):
    tr = F.season_start.between(2017, TRAIN_MAX).values & F.home_r_xf.notna().values
    va = (F.season_start == VAL).values
    te = (F.season_start == TEST).values
    return tr, va, te


def _reg():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                         l2_regularization=1.0, min_samples_leaf=100, random_state=0)


def expected_goals(F: pd.DataFrame, feats: list[str], fit_mask: np.ndarray, pred_mask: np.ndarray) -> dict:
    """Returns {'goals': (lh, la), 'xg': (lh, la)} for the rows in pred_mask, fitted on fit_mask."""
    X = F[feats].astype(float)
    out = {}
    for target, (h, a) in {"goals": ("hg", "ag"), "xg": ("home_xg", "away_xg")}.items():
        lam = []
        for col in (h, a):
            m = fit_mask & F[col].notna().values
            reg = _reg().fit(X[m], F.loc[m, col].astype(float))
            pred = reg.predict(X[pred_mask])
            if target == "xg":
                # xG -> goals with the league's recent goals-to-xG ratio (pre-match), not one fixed number,
                # because our xG level drifts over the seasons; then a small global correction from training
                ratio = F.lg_ratio_365.values
                fallback = F.loc[m, "hg" if col == h else "ag"].sum() / F.loc[m, col].sum()
                r_fit = np.nan_to_num(ratio[m], nan=fallback)
                goal_col = "hg" if col == h else "ag"
                adj = F.loc[m, goal_col].sum() / (reg.predict(X[m]) * r_fit).sum()
                pred = pred * np.nan_to_num(ratio[pred_mask], nan=fallback) * adj
            lam.append(np.clip(pred, 0.05, 6))
        out[target] = tuple(lam)
    return out


# ---------------------------------------------------------------- scorelines
def score_grid(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> np.ndarray:
    """(n, G, G) probabilities of home i goals, away j goals; Dixon-Coles low-score correction."""
    k = np.arange(G)
    ph = poisson.pmf(k[None, :], lh[:, None])
    pa = poisson.pmf(k[None, :], la[:, None])
    M = ph[:, :, None] * pa[:, None, :]
    if rho:
        M[:, 0, 0] *= 1 - lh * la * rho
        M[:, 0, 1] *= 1 + lh * rho
        M[:, 1, 0] *= 1 + la * rho
        M[:, 1, 1] *= 1 - rho
    M = np.clip(M, 0, None)
    return M / M.sum(axis=(1, 2), keepdims=True)


def markets(M: np.ndarray) -> pd.DataFrame:
    i, j = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    tot = i + j
    out = {"p_home": (M * (i > j)).sum((1, 2)), "p_draw": (M * (i == j)).sum((1, 2)),
           "p_away": (M * (i < j)).sum((1, 2))}
    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        out[f"p_over_{line}"] = (M * (tot > line)).sum((1, 2))
    out["p_btts"] = (M * ((i > 0) & (j > 0))).sum((1, 2))
    out["p_home_clean_sheet"] = M[:, :, 0].sum(1)
    out["p_away_clean_sheet"] = M[:, 0, :].sum(1)
    out["exp_home_goals"] = (M * i).sum((1, 2))
    out["exp_away_goals"] = (M * j).sum((1, 2))
    flat = M.reshape(len(M), -1)
    top = np.argsort(-flat, axis=1)[:, :3]
    out["top_scores"] = [", ".join(f"{t // G}-{t % G} ({flat[r, t]:.0%})" for t in row) for r, row in enumerate(top)]
    return pd.DataFrame(out)


# ---------------------------------------------------------------- scoring
def _ll(p: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(p, 1e-12, 1))


def evaluate(M: np.ndarray, hg: np.ndarray, ag: np.ndarray) -> dict:
    hg, ag = np.minimum(hg.astype(int), G - 1), np.minimum(ag.astype(int), G - 1)
    n = np.arange(len(hg))
    mk = markets(M)
    y = np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
    P3 = mk[["p_home", "p_draw", "p_away"]].values
    over = (hg + ag) > 2.5
    btts = (hg > 0) & (ag > 0)
    po, pb = mk["p_over_2.5"].values, mk.p_btts.values
    cum = np.cumsum(P3, 1)[:, :2]
    obs = np.cumsum(np.eye(3)[y], 1)[:, :2]
    return {"score log loss": _ll(M[n, hg, ag]).mean(),
            "1X2 log loss": _ll(P3[n, y]).mean(), "1X2 rps": (((cum - obs) ** 2).sum(1) / 2).mean(),
            "1X2 accuracy": (P3.argmax(1) == y).mean(),
            "over 2.5 log loss": _ll(np.where(over, po, 1 - po)).mean(), "over 2.5 brier": ((po - over) ** 2).mean(),
            "btts log loss": _ll(np.where(btts, pb, 1 - pb)).mean(),
            "mean goals predicted": (mk.exp_home_goals + mk.exp_away_goals).mean(), "mean goals actual": (hg + ag).mean(),
            "n": len(hg)}


def _boot(d: np.ndarray, B: int = 2000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))


# ---------------------------------------------------------------- run
def run() -> dict:
    F, feats, outcome = load()
    tr, va, te = splits(F)
    trva = tr | va
    hv, av = F.hg.values[va], F.ag.values[va]

    # league-average baseline (home and away goal means of each league over training seasons)
    lg = F[tr].groupby("competition")[["hg", "ag"]].mean()
    lg_f = F[trva].groupby("competition")[["hg", "ag"]].mean()

    # --- validation: choose blend weight w and Dixon-Coles rho on 2024
    V = expected_goals(F, feats, tr, va)
    grid_w, grid_rho = [0, 0.25, 0.5, 0.75, 1.0], [-0.15, -0.1, -0.05, 0.0, 0.05]
    val_rows, best = [], (np.inf, None, None)
    for w in grid_w:
        lh = w * V["goals"][0] + (1 - w) * V["xg"][0]
        la = w * V["goals"][1] + (1 - w) * V["xg"][1]
        for rho in grid_rho:
            e = evaluate(score_grid(lh, la, rho), hv, av)
            val_rows.append({"w_goals": w, "rho": rho, **e})
            if e["score log loss"] < best[0]:
                best = (e["score log loss"], w, rho)
    _, W, RHO = best
    print(f"  chosen on 2024: weight on goals model {W}, rho {RHO}", flush=True)

    # --- test: refit on 2017-2024
    T = expected_goals(F, feats, trva, te)
    ht, at = F.hg.values[te], F.ag.values[te]
    variants = {
        "league average": (F.competition[te].map(lg_f.hg).values, F.competition[te].map(lg_f.ag).values, 0.0),
        "goals target": (*T["goals"], RHO),
        "xG target": (*T["xg"], RHO),
        "blend (chosen on 2024)": (W * T["goals"][0] + (1 - W) * T["xg"][0],
                                   W * T["goals"][1] + (1 - W) * T["xg"][1], RHO),
    }
    table, grids = {}, {}
    for name, (lh, la, rho) in variants.items():
        Mx = score_grid(np.nan_to_num(lh, nan=1.4), np.nan_to_num(la, nan=1.1), rho)
        grids[name] = Mx
        table[name] = evaluate(Mx, ht, at)
        print(f"  {name:25s} score {table[name]['score log loss']:.4f}  1X2 {table[name]['1X2 log loss']:.4f}  "
              f"o2.5 {table[name]['over 2.5 log loss']:.4f}", flush=True)
    table = pd.DataFrame(table).T
    best_name = "blend (chosen on 2024)"
    Mb = grids[best_name]
    mk = markets(Mb)
    n = np.arange(te.sum())
    y = np.where(ht > at, 0, np.where(ht == at, 1, 2))
    clf = np.asarray(outcome["test_preds"][MAIN_KEY])
    paired = {
        "goals model 1X2 − classifier 1X2": _boot(_ll(mk[["p_home", "p_draw", "p_away"]].values[n, y]) - _ll(clf[n, y])),
        "xG target − goals target (score)": _boot(
            _ll(grids["xG target"][n, np.minimum(ht, 10).astype(int), np.minimum(at, 10).astype(int)])
            - _ll(grids["goals target"][n, np.minimum(ht, 10).astype(int), np.minimum(at, 10).astype(int)])),
        "xG target − goals target (over 2.5)": _boot(
            _ll(np.where(ht + at > 2.5, markets(grids["xG target"])["p_over_2.5"], 1 - markets(grids["xG target"])["p_over_2.5"]))
            - _ll(np.where(ht + at > 2.5, markets(grids["goals target"])["p_over_2.5"], 1 - markets(grids["goals target"])["p_over_2.5"]))),
    }

    # calibration of over 2.5 and BTTS (deciles of predicted probability)
    tot = ht + at
    cal = pd.DataFrame({"p_over": mk["p_over_2.5"].values, "over": (tot > 2.5).astype(float),
                        "p_btts": mk.p_btts.values, "btts": ((ht > 0) & (at > 0)).astype(float)})
    cal_over = cal.groupby(pd.qcut(cal.p_over, 10, labels=False)).agg(predicted=("p_over", "mean"), observed=("over", "mean"))
    cal_btts = cal.groupby(pd.qcut(cal.p_btts, 10, labels=False)).agg(predicted=("p_btts", "mean"), observed=("btts", "mean"))
    # scoreline frequencies: predicted vs observed for the common scores
    flat_pred = Mb.mean(0)
    obs = np.zeros((G, G))
    np.add.at(obs, (np.minimum(ht, 10).astype(int), np.minimum(at, 10).astype(int)), 1)
    obs /= len(ht)
    scorelines = pd.DataFrame([{"score": f"{i}-{j}", "predicted": flat_pred[i, j], "observed": obs[i, j]}
                               for i in range(5) for j in range(5)]).sort_values("observed", ascending=False)

    # predicted vs actual xG (does the model forecast chance creation?)
    lam_xg = T["xg"]
    ax = F[te][["home_xg", "away_xg"]].values
    ok = ~np.isnan(ax).any(1)
    xg_fit = {"corr home": float(np.corrcoef(lam_xg[0][ok], ax[ok, 0])[0, 1]),
              "corr away": float(np.corrcoef(lam_xg[1][ok], ax[ok, 1])[0, 1]),
              "corr xG difference": float(np.corrcoef(lam_xg[0][ok] - lam_xg[1][ok], ax[ok, 0] - ax[ok, 1])[0, 1])}

    # --- against the market
    from panna import odds
    Tm = F[te][["match_id", "competition", "date", "home_team", "away_team", "hg", "ag"]].copy()
    Tm["pos"] = np.arange(len(Tm))
    Lk = odds.match_odds(Tm, odds.read_odds())
    D = Tm.join(Lk, how="inner")
    pos, yd = D.pos.values, y[D.pos.values]
    book = D[["pH", "pD", "pA"]].values
    g3 = mk[["p_home", "p_draw", "p_away"]].values[pos]
    market = {"1X2": {"n": len(D), "market": _ll(book[np.arange(len(yd)), yd]).mean(),
                      "goals model": _ll(g3[np.arange(len(yd)), yd]).mean(),
                      "classifier (all features)": _ll(clf[pos][np.arange(len(yd)), yd]).mean()}}
    market["1X2"]["goals model − market"] = _boot(_ll(g3[np.arange(len(yd)), yd]) - _ll(book[np.arange(len(yd)), yd]))
    Do = D[D.pO.notna()]
    po_ = Do.pos.values
    ov = (ht[po_] + at[po_]) > 2.5
    pm = mk["p_over_2.5"].values[po_]
    pk = Do.pO.values
    l_m, l_k = _ll(np.where(ov, pm, 1 - pm)), _ll(np.where(ov, pk, 1 - pk))
    market["over/under 2.5"] = {"n": len(Do), "market": l_k.mean(), "goals model": l_m.mean(),
                                "goals model − market": _boot(l_m - l_k), "base rate over": ov.mean(),
                                "corr(model, market)": float(np.corrcoef(pm, pk)[0, 1])}
    # beyond the odds for over/under: logistic stack of logit(market) [+ logit(model)], CV by week
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    lg_ = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    Xk, Xkm = lg_(pk)[:, None], np.c_[lg_(pk), lg_(pm)]
    grp = (Do.date - Do.date.min()).dt.days.values // 7
    oof_k, oof_km = np.zeros(len(Do)), np.zeros(len(Do))
    for a, b in GroupKFold(10).split(Xk, ov, grp):
        oof_k[b] = LogisticRegression().fit(Xk[a], ov[a]).predict_proba(Xk[b])[:, 1]
        oof_km[b] = LogisticRegression().fit(Xkm[a], ov[a]).predict_proba(Xkm[b])[:, 1]
    market["over/under 2.5"]["beyond the odds (market+model − market)"] = _boot(
        _ll(np.where(ov, oof_km, 1 - oof_km)) - _ll(np.where(ov, oof_k, 1 - oof_k)))
    # flat-stake check on over/under: bet the side with the larger expected value when it exceeds a threshold
    bets = []
    rng = np.random.default_rng(0)
    ev_o, ev_u = pm * Do.oO.values - 1, (1 - pm) * Do.oU.values - 1
    side_over = ev_o >= ev_u
    ev = np.where(side_over, ev_o, ev_u)
    prof = np.where(side_over, np.where(ov, Do.oO.values - 1, -1), np.where(~ov, Do.oU.values - 1, -1))
    for t in (0.0, 0.05, 0.10):
        s = ev > t
        if s.sum():
            bs = prof[s][rng.integers(0, s.sum(), (2000, s.sum()))].mean(1)
            bets.append({"edge threshold": t, "bets": int(s.sum()), "ROI": prof[s].mean(),
                         "ROI 2.5%": np.quantile(bs, .025), "ROI 97.5%": np.quantile(bs, .975)})
    per_league_ou = (pd.DataFrame({"competition": Do.competition.values, "model": l_m, "market": l_k})
                     .groupby("competition").agg(n=("model", "size"), model=("model", "mean"), market=("market", "mean")))
    per_league_ou["model − market"] = per_league_ou.model - per_league_ou.market

    # --- per-match prediction card for 2025
    card = F[te][["match_id", "date", "competition", "home_team", "away_team", "hg", "ag"]].reset_index(drop=True)
    card = pd.concat([card, mk.round(4)], axis=1)
    card["pred_home_xg"], card["pred_away_xg"] = np.round(T["xg"][0], 3), np.round(T["xg"][1], 3)
    card.to_csv(os.path.join(PROCESSED, "goals_predictions_2025.csv"), index=False)

    drift = F.assign(goals=F.hg + F.ag, xg=F.home_xg + F.away_xg).groupby("season_start")[["goals", "xg"]].mean()
    res = {"drift": drift, "validation_grid": pd.DataFrame(val_rows), "w_goals": W, "rho": RHO, "table": table, "paired": paired,
           "cal_over": cal_over, "cal_btts": cal_btts, "scorelines": scorelines, "xg_fit": xg_fit,
           "market": market, "ou_betting": pd.DataFrame(bets), "per_league_ou": per_league_ou, "card": card}
    pickle.dump(res, open(os.path.join(PROCESSED, "goals_results.pkl"), "wb"))
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    r = run()
    print(r["table"].round(4))
    print({k: tuple(round(x, 4) for x in v) for k, v in r["paired"].items()})
    print(r["xg_fit"])
    for k, v in r["market"].items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else (tuple(round(x, 4) for x in b) if isinstance(b, tuple) else b)) for a, b in v.items()})
    print(r["ou_betting"].round(3))
    print(r["cal_over"].round(3).T)
    print(r["scorelines"].head(10).round(3))
    print(r["per_league_ou"].round(4))
