"""Replaceability: what does buying the cheap copy instead of the star cost in points?

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 report/replaceability.py

Decision in summer 2024 using ONLY 2023/24 information (calendar-year leagues: 2023):
  targets     outfield players with a Transfermarkt value >= EUR 30m in 2023/24
  candidates  same listed position, value <= 20% of the target's, age <= 30, any of the 37 leagues
  hybrid      among the 10 LSH copies, the one with the best 2023/24 plus-minus (style from x, quality from y)
  copy        the LSH neighbour (notebook 11 index, 64 bands x 12 rows) with the highest cosine among candidates
  baselines   random candidate (mean over all), the candidate the market rates highest (most expensive),
              the candidate with the best 2023/24 plus-minus rating (a stats-only scout)
Outcome, 2024/25 (out of sample): every player's offensive/defensive plus-minus (xG per 90, refitted monthly on
the previous 4 years with a market-value prior, panna.exp_players), averaged over his 2024/25 starts.
Points: for each of the target's own 2024/25 starts, the scoreline model's expected goals (lambda) for his team
and the opponent are shifted by the rating difference (copy - target) and expected points are recomputed with
independent Poisson goals. Reported per 38 matches.
Only candidates who started >= 10 league matches in 2024/25 can be scored (the same filter for every strategy).
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
from scipy.stats import poisson

from panna.download import PROCESSED, CACHE
from panna.lsh import LSHIndex, spells

HERE = os.path.dirname(os.path.abspath(__file__))
DEC, OUTC = 2023, 2024
MIN_VALUE, SHARE, MAX_AGE, MIN_STARTS = 30e6, 0.20, 30, 10

# ---------------------------------------------------------------- profiles, values, LSH
P, Z = spells()
V = pd.read_parquet(os.path.join(PROCESSED, "lsh_values.parquet"))
assert len(V) == len(P) and (V.player_id.values == P.player_id.values).all()
P = P[["player_id", "team_id", "season_start"]].join(V[["player_name", "team_name", "competition", "listed_position", "age",
                                                        "value", "value_best", "lineup_minutes"]])
idx = LSHIndex(Z)
del Z

# ---------------------------------------------------------------- plus-minus ratings per player-season
from panna.exp_players import prep, EXP
F, L, _ = prep()
L = L.sort_values(["date", "match_id"]).reset_index(drop=True)
R = pd.read_parquet(os.path.join(EXP, "_players_rapm.parquet"))
L = L.loc[R.index].join(R[["off", "def"]])
L = L[L.is_starter.astype(bool)]
w = L.minutes.clip(lower=1)
L["w_off"], L["w_def"], L["w"] = L.off * w, L["def"] * w, w
RS = L.groupby(["player_id", "season_start"]).agg(w_off=("w_off", "sum"), w_def=("w_def", "sum"), w=("w", "sum"),
                                                  starts=("match_id", "size"))
RS["off"], RS["def"] = RS.w_off / RS.w, RS.w_def / RS.w
RS["net"] = RS.off - RS["def"]
dec = RS.xs(DEC, level=1)[["off", "def", "net", "starts"]]
out = RS.xs(OUTC, level=1)[["off", "def", "net", "starts"]]

# ---------------------------------------------------------------- scoreline lambdas for 2024/25 matches
G = pd.read_parquet(os.path.join(EXP, "goals_preds.parquet"))
G = G[G.split == f"val_{OUTC}"].merge(F[["match_id", "home_team_id", "away_team_id"]], on="match_id")
G = G.set_index("match_id")
K = np.arange(11)


def xpts(lf, la):
    pf, pa = poisson.pmf(K[:, None], lf[None, :]), poisson.pmf(K[:, None], la[None, :])   # (goals, matches)
    cf = np.cumsum(pa, 0)                                                                   # P(against <= k)
    win = (pf[1:] * cf[:-1]).sum(0)
    draw = (pf * pa).sum(0)
    return 3 * win + draw


def points_delta(pid, d_off, d_def):
    """Per-match change in expected points for the player's team, over his 2024/25 starts."""
    s = L[(L.player_id == pid) & (L.season_start == OUTC)][["match_id", "team_id"]]
    s = s[s.match_id.isin(G.index)]
    if len(s) == 0:
        return np.nan, 0
    g = G.loc[s.match_id.values]
    home = (g.home_team_id.values == s.team_id.values)
    lf = np.where(home, g.lambda_home, g.lambda_away)
    la = np.where(home, g.lambda_away, g.lambda_home)
    base = xpts(lf, la)
    new = xpts(np.clip(lf + d_off, 0.05, None), np.clip(la + d_def, 0.05, None))
    return float((new - base).mean()), len(s)


# ---------------------------------------------------------------- targets and candidates
D = P[P.season_start == DEC].copy()
D = D.join(dec.add_suffix("_23"), on="player_id").join(out.add_suffix("_24"), on="player_id")
D = D.sort_values("lineup_minutes").drop_duplicates("player_id", keep="last")      # one main spell per player
targets = D[(D.value >= MIN_VALUE) & (D.starts_24 >= MIN_STARTS)]
pool = D[(D.starts_24 >= MIN_STARTS) & D.value_best.notna() & (D.age <= MAX_AGE)]
U = idx.U
rows = []
rng = np.random.default_rng(0)
for i, t in targets.iterrows():
    c = pool[(pool.listed_position == t.listed_position) & (pool.value_best <= SHARE * t.value) & (pool.player_id != t.player_id)]
    if len(c) < 5:
        continue
    cand_lsh = np.intersect1d(idx.candidates(i), c.index.values)
    cos_all = U[c.index.values] @ U[i]
    c = c.assign(cos=cos_all)
    pick = {"random (mean of all)": None,
            "LSH copy": c.loc[cand_lsh].cos.idxmax() if len(cand_lsh) else c.cos.idxmax(),
            "most expensive under budget": c.value_best.idxmax(),
            "best 2023/24 plus-minus": c.net_23.idxmax() if c.net_23.notna().any() else None}
    top = c.loc[cand_lsh].sort_values("cos", ascending=False).head(10) if len(cand_lsh) else c.nlargest(10, "cos")
    pick["LSH top-10, best plus-minus"] = top.net_23.idxmax() if top.net_23.notna().any() else None
    for strat, j in pick.items():
        if strat == "random (mean of all)":
            d_off, d_def = (c.off_24 - t.off_24).mean(), (c.def_24 - t.def_24).mean()
            name, val, cos = "", c.value_best.mean(), c.cos.mean()
        elif j is None:
            continue
        else:
            s = c.loc[j]
            d_off, d_def, name, val, cos = s.off_24 - t.off_24, s.def_24 - t.def_24, f"{s.player_name} ({s.team_name})", s.value_best, s.cos
        dp, n = points_delta(t.player_id, d_off, d_def)
        rows.append({"target": t.player_name, "team": t.team_name, "comp": t.competition, "position": t.listed_position,
                     "target value €m": t.value / 1e6, "strategy": strat, "replacement": name, "repl value €m": val / 1e6,
                     "cosine": cos, "d_net xG/90": d_off - d_def, "points per 38": 38 * dp, "matches": n,
                     "n candidates": len(c), "in LSH buckets": len(cand_lsh)})
T = pd.DataFrame(rows)
T["saved €m"] = T["target value €m"] - T["repl value €m"]

S = T.groupby("strategy").agg(targets=("target", "size"), points_lost_per_38=("points per 38", "mean"),
                              median=("points per 38", "median"), cosine=("cosine", "mean"),
                              repl_value=("repl value €m", "mean"), saved=("saved €m", "mean"))
# paired bootstrap of LSH copy vs each baseline (per target)
W = T.pivot_table(index="target", columns="strategy", values="points per 38")
ci = {}
for b in [c for c in W.columns if c != "LSH copy"]:
    d = (W["LSH copy"] - W[b]).dropna().values
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    ci[b] = (round(d.mean(), 2), round(np.quantile(bs, .025), 2), round(np.quantile(bs, .975), 2), len(d))
pd.set_option("display.width", 220)
print(S.round(2))
print("LSH copy minus baseline, points per 38 [mean, lo, hi, n]:", ci)
lsh = T[T.strategy == "LSH copy"].sort_values("points per 38")
print("\nhardest to replace:\n", lsh.head(12)[["target", "team", "target value €m", "replacement", "repl value €m", "cosine", "points per 38"]].round(2).to_string(index=False))
print("\neasiest to replace:\n", lsh.tail(12)[["target", "team", "target value €m", "replacement", "repl value €m", "cosine", "points per 38"]].round(2).to_string(index=False))
T.to_csv(os.path.join(HERE, "replaceability.csv"), index=False)
pickle.dump({"table": T, "summary": S, "ci": ci}, open(os.path.join(HERE, "replaceability.pkl"), "wb"))
