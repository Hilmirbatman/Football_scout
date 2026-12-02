"""Does adding the StatsBomb pressing estimates improve our models?

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 report/pressing_gain.py

A. Market-value model (notebook 11): out-of-fold R^2 of log Transfermarkt value, folds by player,
   context + team + LSH neighbours  vs  + pressing (per position group).
B. Match-outcome model (notebook 09 harness, panna.exp_eval): starting-XI pressing per side, from each starter's
   PREVIOUS season estimate (pre-match safe). Validation 2024, then the 2025 test once.
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd

from panna.download import PROCESSED
from panna.style import ols_cv

PR = ["padj90_est", "att_share_est", "regain_rate_est", "resist_est"]
V = pd.read_parquet(os.path.join(PROCESSED, "lsh_values.parquet"))
P = pd.read_parquet(os.path.join(PROCESSED, "pressing.parquet"))
assert (V.player_id.values == P.player_id.values).all()
D = V.join(P[PR])
D["log_value"] = np.log(D.value)
D["age2"] = D.age ** 2
D["log_minutes"] = np.log(D.lineup_minutes)
base = ["context", "age", "age2", "log_minutes", "team", "nb_value"]
D = D[D.log_value.notna() & D[base + PR].notna().all(1)].copy()
# pressing per position group (a pressing forward and a pressing centre-back are priced differently)
pos = D.listed_position.fillna("?")
inter = []
for g in sorted(pos.unique()):
    if (pos == g).sum() < 500:
        continue
    for c in PR:
        D[f"{c}*{g}"] = D[c] * (pos == g)
        inter.append(f"{c}*{g}")
    D[f"pos_{g}"] = (pos == g).astype(float)
    inter.append(f"pos_{g}")
posd = [c for c in inter if c.startswith("pos_")]
rows = []
for name, cols in [("context + team + LSH (notebook 11)", base),
                   ("+ position", base + posd),
                   ("+ position + pressing", base + inter)]:
    rows.append({"value model": name, "OOF R2": round(ols_cv(D, cols)[0], 4)})
# same, without the LSH neighbours (does pressing carry style information LSH already has?)
for name, cols in [("context + team + position", ["context", "age", "age2", "log_minutes", "team"] + posd),
                   ("  + pressing", ["context", "age", "age2", "log_minutes", "team"] + inter)]:
    rows.append({"value model": name, "OOF R2": round(ols_cv(D, cols)[0], 4)})
A = pd.DataFrame(rows)
A["n"] = len(D)
print(A.to_string(index=False))

# ---------------------------------------------------------------- B: match outcomes
from panna.exp_eval import load_base, score_features
from panna.matches import STAGE1

F, _ = load_base()
L = pickle.load(open(STAGE1, "rb"))[2]
L = L[L.is_starter.astype(bool) & L.match_id.isin(set(F.match_id))]
S = P.assign(_m=P.lineup_minutes).sort_values("_m").drop_duplicates(["player_id", "season_start"], keep="last")
S = S.set_index(["player_id", "season_start"])[PR]
side = F.set_index("match_id")[["season_start", "home_team_id", "away_team_id"]] if "home_team_id" in F else None
L = L.merge(F[["match_id", "season_start"]], on="match_id")
L["prev"] = L.season_start - 1
L = L.join(S, on=["player_id", "prev"])
G = L.groupby(["match_id", "team_id"]).agg(**{c: (c, "mean") for c in PR}, n_known=("padj90_est", "count"))
# map team_id -> home/away
cols = F.columns
hcol = next(c for c in ["home_team_id", "home_id", "home_team"] if c in cols)
acol = hcol.replace("home", "away")
H = F[["match_id", hcol]].rename(columns={hcol: "team_id"}).join(G, on=["match_id", "team_id"]).set_index("match_id").drop(columns="team_id")
Aw = F[["match_id", acol]].rename(columns={acol: "team_id"}).join(G, on=["match_id", "team_id"]).set_index("match_id").drop(columns="team_id")
X = H.add_prefix("h_").join(Aw.add_prefix("a_"))
for c in PR:
    X[f"d_{c}"] = X[f"h_{c}"] - X[f"a_{c}"]
X.loc[X.h_n_known < 6, [c for c in X if c.startswith("h_") or c.startswith("d_")]] = np.nan
X.loc[X.a_n_known < 6, [c for c in X if c.startswith("a_") or c.startswith("d_")]] = np.nan
print("matches with XI pressing (both sides):", round(float(X.d_padj90_est.notna().mean()), 3))
B = {} if os.environ.get("SKIP_B") else score_features(X.drop(columns=["h_n_known", "a_n_known"]), final=True)
print(B)
pickle.dump({"value": A, "match": B}, open(os.path.join(os.path.dirname(__file__), "pressing_gain.pkl"), "wb"))

# CI for the value-model gain: paired bootstrap over players of the squared-error difference
_, p0 = ols_cv(D, base + posd)
_, p1 = ols_cv(D, base + inter)
e = pd.DataFrame({"pid": D.player_id.values, "d": (D.log_value.values - p1) ** 2 - (D.log_value.values - p0) ** 2,
                  "ss": (D.log_value.values - D.log_value.mean()) ** 2}).groupby("pid").sum()
rng = np.random.default_rng(0)
bs = [(-e.d.values[i].sum() / e.ss.values[i].sum()) for i in (rng.integers(0, len(e), len(e)) for _ in range(1000))]
print("value R2 gain from pressing:", round(-e.d.sum() / e.ss.sum(), 4), "95% CI", np.round(np.quantile(bs, [.025, .975]), 4))
