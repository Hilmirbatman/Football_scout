"""Chemistry: do some COMBINATIONS of player types do better than the sum of their ratings? (course topics: clustering
+ frequent itemsets). Feeds the signing question: if combinations matter, a candidate is worth more to a club whose XI
he completes; if not, the club should rank candidates on (calibrated) quality per euro alone.

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/chemistry.py      -> results/chemistry.pkl, chemistry_itemsets.csv

1. Player types: k-means per position group with k = 2 (chosen by silhouette and Davies-Bouldin, analysis/k_selection.py)
   on the 24 within-league standardised style features, fitted on 2016-2023 spells. Each group splits into a
   "tech" type (more passing / carrying / higher up) and a "phys" type (more aerials / clearances / long balls).
   A starter's type is taken from his PREVIOUS season (known before the match, as for a signing).
2. Baskets: every starting XI (team x match, 2017/18 on) is a basket of items "CB-tech#1", "CB-tech#2", "ST-phys#1" ...
   (#n = the n-th player of that type, so "two ball-playing centre-backs" is an item set). Goalkeepers excluded;
   baskets need >= 8 typed outfielders.
3. Target: the side's xG difference in that match MINUS what the additive model predicts from the summed
   pre-season ratings of both XIs (panna.exp_players ratings, frozen at each player's first start of the season,
   centred within competition x month) and home advantage. Positive residual = the XI did better than its parts.
4. A-Priori (own implementation): frequent item sets of size 1-3 with support >= MIN_SUPPORT on TRAIN (2017-2022).
5. Synergy of an item set of size >= 2 = mean residual where present, after removing the main effect of every item
   (OLS of the residual on item dummies, train only). Then the SAME numbers on TEST (2023-2025): do train synergies
   replicate? Plus association rules {items} -> "beats the model" with confidence and lift, train vs test, and an
   out-of-sample check: does adding the top train item sets to the additive model improve test R^2?
   Version B removes each team-season's mean residual first (only line-up changes within a club count).
"""
import os
import sys
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

from panna.methods import kmeans, assign
from panna.recruit import load, STYLE, GROUPS, FIT_YEARS
from panna.exp_players import prep, EXP

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
MIN_SUPPORT = 0.02
TRAIN_MAX = 2022
TECH = ["passes_p90", "progressive_passes_p90", "carries_p90", "progressive_carries_p90", "avg_x"]
PHYS = ["aerials_p90", "clearances_p90", "long_balls_p90", "avg_pass_length_m"]

# ---------------------------------------------------------------- 1. player types, k = 2 per group
S = load()
g = S.groupby(["competition", "season", "group"])
Z = ((S[STYLE] - g[STYLE].transform("mean")) / g[STYLE].transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4)
S["ptype"] = ""
for grp in GROUPS:
    m = (S.group == grp).values
    fit = m & S.season_start.isin(FIT_YEARS).values
    _, C, _ = kmeans(Z.values[fit], 2, n_init=20, seed=0)
    Cd = pd.DataFrame(C, columns=STYLE)
    techness = Cd[TECH].mean(1) - Cd[PHYS].mean(1)
    names = {int(techness.idxmax()): f"{grp}-tech", int(techness.idxmin()): f"{grp}-phys"}
    S.loc[m, "ptype"] = [names[j] for j in assign(Z.values[m], C)]
T = (S.sort_values("event_minutes").drop_duplicates(["player_id", "season_start"], keep="last")
     .set_index(["player_id", "season_start"]).ptype)
print("player types:", S.ptype.value_counts().to_dict())

# ---------------------------------------------------------------- 3. additive prediction from frozen ratings
F, L, _ = prep()
L = L.sort_values(["date", "match_id"]).reset_index(drop=True)
R = pd.read_parquet(os.path.join(EXP, "_players_rapm.parquet"))
L = L.loc[R.index].join(R[["off", "def"]])
L = L[L.is_starter.astype(bool)].copy()
L["month"] = pd.to_datetime(L.date).dt.to_period("M")
L[["off", "def"]] = L[["off", "def"]] - L.groupby(["competition", "month"])[["off", "def"]].transform("mean")
L[["off", "def"]] = L.groupby(["player_id", "season_start"])[["off", "def"]].transform("first")
L["ptype"] = T.reindex(list(zip(L.player_id, L.season_start - 1))).values
L.loc[L.position == "Goalkeeper", "ptype"] = np.nan

side = L.groupby(["match_id", "team_id"]).agg(s_off=("off", "sum"), s_def=("def", "sum"),
                                              n_typed=("ptype", "count")).reset_index()
M = F[["match_id", "home_team_id", "home_xgn", "away_xgn", "season_start", "competition"]].dropna()
side = side.merge(M, on="match_id")
side["home"] = (side.team_id == side.home_team_id).astype(float)
side["xgd"] = np.where(side.home == 1, side.home_xgn - side.away_xgn, side.away_xgn - side.home_xgn)
opp = side[["match_id", "team_id", "s_off", "s_def"]].rename(columns={"team_id": "opp", "s_off": "o_off", "s_def": "o_def"})
side = side.merge(opp, on="match_id")
side = side[(side.team_id != side.opp) & (side.season_start >= 2017)].reset_index(drop=True)
train = (side.season_start <= TRAIN_MAX).values
Xa = np.column_stack([np.ones(len(side)), side.home, side.s_off, side.s_def, side.o_off, side.o_def])
beta = np.linalg.lstsq(Xa[train], side.xgd.values[train], rcond=None)[0]
side["pred"] = Xa @ beta
side["resid"] = side.xgd - side.pred
side["resid_w"] = side.resid - side.groupby(["team_id", "season_start"]).resid.transform("mean")
print(f"additive model: coefs {np.round(beta, 3)}; R2 train "
      f"{1 - side.resid[train].var() / side.xgd[train].var():.3f}, test {1 - side.resid[~train].var() / side.xgd[~train].var():.3f}")

# ---------------------------------------------------------------- 2. baskets
typed = L.dropna(subset=["ptype"]).sort_values(["match_id", "team_id", "ptype"])
typed["k"] = typed.groupby(["match_id", "team_id", "ptype"]).cumcount() + 1
typed["item"] = typed.ptype + "#" + typed.k.astype(str)
B = typed.groupby(["match_id", "team_id"]).item.agg(frozenset)
side = side.join(B.rename("basket"), on=["match_id", "team_id"])
side = side[side.n_typed >= 8].dropna(subset=["basket"]).reset_index(drop=True)
train = (side.season_start <= TRAIN_MAX).values
print(f"baskets: {len(side)} (train {train.sum()}, test {(~train).sum()}), mean items {side.basket.map(len).mean():.1f}")


# ---------------------------------------------------------------- 4. A-Priori
def apriori(baskets, min_support, max_size=3):
    n = len(baskets)
    cnt = {}
    for b in baskets:
        for i in b:
            cnt[i] = cnt.get(i, 0) + 1
    freq = {frozenset([i]): c for i, c in cnt.items() if c >= min_support * n}
    out = dict(freq)
    for size in range(2, max_size + 1):
        items = sorted({i for s in freq for i in s})
        prev = set(freq)
        # candidates: every (size-1)-subset frequent (monotonicity)
        cands = [frozenset(c) for c in combinations(items, size)
                 if all(frozenset(sub) in prev for sub in combinations(c, size - 1))]
        cnt = dict.fromkeys(cands, 0)
        for b in baskets:
            for c in cands:
                if c <= b:
                    cnt[c] += 1
        freq = {c: k for c, k in cnt.items() if k >= min_support * n}
        out.update(freq)
        print(f"  A-Priori size {size}: {len(cands)} candidates -> {len(freq)} frequent", flush=True)
        if not freq:
            break
    return out


FS = apriori(list(side.basket[train]), MIN_SUPPORT)
items = sorted({i for s in FS for i in s if len(s) == 1})
print(f"frequent single items: {len(items)}, item sets total: {len(FS)}")

# ---------------------------------------------------------------- 5. synergy beyond main effects, train vs test
D = np.array([[i in b for i in items] for b in side.basket], dtype=float)
res = {}
for col in ["resid", "resid_w"]:
    y = side[col].values
    Xm = np.column_stack([np.ones(len(side)), D])
    bm = np.linalg.lstsq(Xm[train], y[train], rcond=None)[0]
    e = y - Xm @ bm                                     # residual after item main effects (fitted on train)
    rows = []
    for s, c in FS.items():
        if len(s) < 2:
            continue
        pres = np.array([s <= b for b in side.basket])
        tr, te = pres & train, pres & ~train
        good = y > 0
        rows.append({"itemset": " + ".join(sorted(s)), "size": len(s), "support_train": c / train.sum(),
                     "synergy_train": e[tr].mean(), "synergy_test": e[te].mean() if te.sum() >= 50 else np.nan,
                     "n_test": int(te.sum()),
                     "conf_train": good[tr].mean(), "lift_train": good[tr].mean() / good[train].mean(),
                     "lift_test": good[te].mean() / good[~train].mean() if te.sum() >= 50 else np.nan})
    I = pd.DataFrame(rows)
    r = I[["synergy_train", "synergy_test"]].corr().iloc[0, 1]
    # out-of-sample: add the 20 strongest train item sets as dummies
    top = I.reindex(I.synergy_train.abs().sort_values(ascending=False).index).head(20).itemset
    Dt = np.column_stack([[frozenset(t.split(" + ")) <= b for b in side.basket] for t in top]).astype(float)
    X2 = np.column_stack([Xm, Dt])
    b2 = np.linalg.lstsq(X2[train], y[train], rcond=None)[0]
    base_mse = ((y[~train] - Xm[~train] @ bm) ** 2).mean()
    mse2 = ((y[~train] - X2[~train] @ b2) ** 2).mean()
    zero_mse = ((y[~train] - y[train].mean()) ** 2).mean()
    res[col] = {"itemsets": I, "train_test_corr": r, "test_mse_main": base_mse, "test_mse_top20": mse2,
                "test_mse_none": zero_mse, "sd_resid": y.std()}
    print(f"\n[{col}] {len(I)} item sets (size>=2). train-vs-test synergy correlation: {r:.3f}")
    print(f"  test MSE: no items {zero_mse:.4f} | + item main effects {base_mse:.4f} | + top-20 item sets {mse2:.4f}")
    sh = I.sort_values("synergy_train", ascending=False)
    pd.set_option("display.width", 220)
    print("  strongest positive (train) and their test value:\n",
          sh.head(8)[["itemset", "support_train", "synergy_train", "synergy_test", "lift_train", "lift_test", "n_test"]].round(3).to_string(index=False))
    print("  strongest negative:\n",
          sh.tail(5)[["itemset", "support_train", "synergy_train", "synergy_test", "lift_train", "lift_test", "n_test"]].round(3).to_string(index=False))
# main effects of single types (train), for reference
y = side.resid.values
mains = pd.Series(np.linalg.lstsq(np.column_stack([np.ones(len(side)), D])[train], y[train], rcond=None)[0][1:], index=items)
print("\nitem main effects on the residual (xG diff per match, train):\n", mains.sort_values().round(3).to_string())

res["resid"]["itemsets"].to_csv(os.path.join(HERE, "chemistry_itemsets.csv"), index=False)
pd.to_pickle({"res": res, "mains": mains, "beta": beta, "n_baskets": len(side)}, os.path.join(HERE, "chemistry.pkl"))
