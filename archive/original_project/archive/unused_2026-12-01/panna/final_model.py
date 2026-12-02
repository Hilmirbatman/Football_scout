"""Final 1X2 model: combines what held up in the five improvement experiments (experiments/*.md).

    OMP_NUM_THREADS=2 python -m panna.final_model     # ~10 min -> PROCESSED/final_results.pkl (+ odds comparison)

Candidates (chosen on 2024 only; the stacker's 2024 score is out-of-fold by week):
  V0  ensemble from experiments/models.md: tuned LightGBM on drift-normalised xG features, multinomial logistic
      regression, Poisson scoreline 1X2, combined by a logistic stacker fitted on 2024
  V1  V0 + monthly player ratings with a market-value prior (experiments/players.md) in LightGBM and the LR
  V2  V1 with the improved scoreline model (experiments/goals.md) as the third member
  V3  V2 + pi-ratings on xG (experiments/ratings.md) in LightGBM and the LR
The chosen candidate is refitted on 2017-2024 and evaluated once on 2025, then against bookmaker closing odds.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from panna.download import PROCESSED
from panna.exp_eval import boot, gb, log_loss_vec, masks
from panna import exp_models as X

EXP = os.path.join(PROCESSED, "exp")
PLAYER_COLS = ["rapm_xg_diff", "rapm_xg_total", "rp_net_diff", "home_rp_off", "home_rp_def", "away_rp_off", "away_rp_def"]
PI_COLS = ["pi_x_home", "pi_x_away", "pi_x_exp_gd"]


def data():
    F, feats = X.data()
    pl = pd.read_parquet(os.path.join(EXP, "players_features.parquet"))[PLAYER_COLS]
    pi = pd.read_parquet(os.path.join(EXP, "ratings_features.parquet"))[PI_COLS]
    F = F.join(pl, on="match_id").join(pi, on="match_id")
    g = pd.read_parquet(os.path.join(EXP, "goals_preds.parquet")).set_index("match_id")[["p_home", "p_draw", "p_away"]]
    return F, feats, g


def run() -> dict:
    X.NJ = int(os.environ.get("OMP_NUM_THREADS", "2"))
    F, feats, G = data()
    tr, va, te = masks(F)
    trva = tr | va
    y = F.y.values
    S = X.feature_sets(feats)
    pL = pickle.load(open(os.path.join(X.CACHE, "tuned.pkl"), "rb"))["lgbm base"][0]
    _, Pcache = pickle.load(open(os.path.join(X.CACHE, "val.pkl"), "rb"))
    new_pois_v = G.reindex(F.match_id[va]).values
    new_pois_t = G.reindex(F.match_id[te]).values
    assert not np.isnan(new_pois_v).any() and not np.isnan(new_pois_t).any()

    def cols(v):
        gb_cols, lr_cols = S["norm+lg"], S["base"]
        if v in ("V1", "V2", "V3"):
            gb_cols, lr_cols = gb_cols + PLAYER_COLS, lr_cols + PLAYER_COLS
        if v == "V3":
            gb_cols, lr_cols = gb_cols + PI_COLS, lr_cols + PI_COLS
        return gb_cols, lr_cols

    members_v, val_rows = {}, []
    for v in ("V0", "V1", "V2", "V3"):
        gc, lc = cols(v)
        if v == "V0":
            Pg, Pl, Pp = Pcache["LGBM tuned [norm+lg]"], Pcache["multinomial LR [all base]"], Pcache["Poisson-DC scoreline 1X2"]
        else:
            Pg = members_v.get(("gbm", tuple(gc))) if ("gbm", tuple(gc)) in members_v else \
                X.fit_pred(lambda s: X.lgbm(pL, s), F, gc, tr, va)
            Pl = members_v.get(("lr", tuple(lc))) if ("lr", tuple(lc)) in members_v else X.multinomial_lr(F, lc, tr, va)
            members_v[("gbm", tuple(gc))], members_v[("lr", tuple(lc))] = Pg, Pl
            Pp = Pcache["Poisson-DC scoreline 1X2"] if v == "V1" else new_pois_v
        Pv = [Pg, Pl, Pp]
        oof = X.cv_on_val(F, va, lambda a, ya: X.stacker_fit([p[a] for p in Pv], ya, C=0.1),
                          lambda m, b: X.stacker_pred(m, [p[b] for p in Pv]))
        row = {"candidate": v, "stack (OOF 2024)": float(log_loss_vec(oof, y[va]).mean()),
               "lgbm": float(log_loss_vec(Pg, y[va]).mean()), "lr": float(log_loss_vec(Pl, y[va]).mean()),
               "scoreline": float(log_loss_vec(Pp, y[va]).mean())}
        val_rows.append(row)
        print({k: (round(x, 5) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
        members_v[v] = Pv
    V = pd.DataFrame(val_rows).set_index("candidate")
    best = V["stack (OOF 2024)"].idxmin()
    print("chosen on 2024:", best, flush=True)

    # ---- final: refit members of the chosen candidate on 2017-2024, stacker fitted on 2024 members
    gc, lc = cols(best)
    Pt_g = X.fit_pred(lambda s: X.lgbm(pL, s), F, gc, trva, te)
    Pt_l = X.multinomial_lr(F, lc, trva, te)
    Pt_p = new_pois_t if best in ("V2", "V3") else X.poisson_1x2(F, feats, trva, te)
    st = X.stacker_fit(members_v[best], y[va], C=0.1)
    Pt = X.stacker_pred(st, [Pt_g, Pt_l, Pt_p])
    Pt_ref = X.fit_pred(lambda s: gb(), F, S["base"], trva, te)
    ll, ll_ref = log_loss_vec(Pt, y[te]), log_loss_vec(Pt_ref, y[te])
    prev = pd.read_parquet(os.path.join(EXP, "models_preds.parquet"))
    prev = prev[prev.season_start == 2025].set_index("match_id").reindex(F.match_id[te])[["pH", "pD", "pA"]].values
    test = {"chosen": best, "test log loss": float(ll.mean()), "reference (gb, 85 features)": float(ll_ref.mean()),
            "chosen − reference": boot(ll - ll_ref),
            "chosen − V0 ensemble (models agent)": boot(ll - log_loss_vec(prev, y[te])),
            "members test": {"lgbm": float(log_loss_vec(Pt_g, y[te]).mean()), "lr": float(log_loss_vec(Pt_l, y[te]).mean()),
                             "scoreline": float(log_loss_vec(Pt_p, y[te]).mean())},
            "stack coef": np.round(st.coef_, 3).tolist()}
    print(test, flush=True)

    # ---- in the format panna.odds expects
    M = F[["match_id", "competition", "season", "season_start", "date", "home_team", "away_team", "hg", "ag", "result"]]
    old = pickle.load(open(os.path.join(PROCESSED, "match_results_plus.pkl"), "rb"))["outcome"]
    preds = {"Elo (logistic)": old["test_preds"]["Elo (logistic)"],
             "previous best (all features)": old["test_preds"]["all features"],
             "final ensemble": Pt, "member: LightGBM": Pt_g, "member: logistic regression": Pt_l,
             "member: scoreline model": Pt_p}
    res = {"matches": M, "outcome": {"test_preds": preds, "y_test": y[te], "test_index": np.where(te)[0]},
           "validation": V, "test": test}
    pickle.dump(res, open(os.path.join(PROCESSED, "final_results.pkl"), "wb"))
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    r = run()
    print(r["validation"].round(5))
    from panna import odds
    k = odds.run(results_file="final_results.pkl", out_name="odds_results_final", model_key="final ensemble")
    print(k["table"].round(4))
    print({m: tuple(round(float(x), 4) for x in v) for m, v in k["vs_market"].items()})
    print(k["stack"])
    print(k["disagreement_bins"].round(3))
    print(k["betting"].round(3))
    print(k["per_league"].sort_values("model − market").round(4))
