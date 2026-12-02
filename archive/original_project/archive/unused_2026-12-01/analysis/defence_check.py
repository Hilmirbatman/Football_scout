"""Can the defensive plus-minus rating judge defenders fairly?

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/defence_check.py      -> results/defence_check.pkl

The rating (panna.exp_players.rapm_monthly): xG a side creates = its starters' offence + the opponents' defence, ridge
regression refitted every month on the previous 4 years, with a market-value prior (rating = gamma * log value z +
ridge deviation). def > 0 means MORE xG conceded (bad). Every rating attached to a match comes from a fit made
before that match, so all tests below are out of sample.

1. Spread: how much the ratings differ between players, by position (season averages over starts, >= 15 starts).
2. Price tag vs data: per month, def (and off) regressed on the log-value z; the fitted part is "what the price says",
   the residual is "what the match data adds".
3. Validity (the key test): within a team-season (so club strength is held fixed and only the line-up changes), does
   the starting XI's summed defence rating predict the xG the side actually concedes in that match? Slope 1 =
   calibrated, 0 = no information. Same for offence and xG created. Then split the XI's defence sum by position
   (defenders vs midfielders vs attackers) and into its value part and its data part.
4. Stability: correlation of a player's season-average rating with the next season's (same club and after a move).
   Caveat: consecutive ratings share 3 of 4 years of data, so this is an upper bound.
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import statsmodels.api as sm

from panna.exp_players import prep, value_z, EXP

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
F, L, _ = prep()
L = L.sort_values(["date", "match_id"]).reset_index(drop=True)   # row order the saved ratings use
z = value_z(L)
L["z"] = z
R = pd.read_parquet(os.path.join(EXP, "_players_rapm.parquet"))
L = L.loc[R.index].join(R[["off", "def"]])
L = L[L.is_starter.astype(bool)].copy()
POS = {"Defender": "DEF", "Wing Back": "DEF", "Defensive Midfielder": "MID", "Midfielder": "MID",
       "Attacking Midfielder": "ATT", "Striker": "ATT", "Goalkeeper": "GK"}
L["pg"] = L.position.map(POS).fillna("?")
# modal position per player (fills blanks)
mode = L[L.pg != "?"].groupby("player_id").pg.agg(lambda s: s.value_counts().index[0])
L.loc[L.pg == "?", "pg"] = L.loc[L.pg == "?", "player_id"].map(mode)
L["pg"] = L.pg.fillna("?")
L["month"] = pd.to_datetime(L.date).dt.to_period("M")

# ---------------------------------------------------------------- 2. value part vs data part (per month)
for c in ["off", "def"]:
    L[f"{c}_val"] = np.nan
for mth, g in L[L.z.notna()].groupby("month"):
    for c in ["off", "def"]:
        b = np.polyfit(g.z, g[c], 1)
        L.loc[g.index, f"{c}_val"] = np.polyval(b, g.z)
for c in ["off", "def"]:
    L[f"{c}_val"] = L[f"{c}_val"].fillna(L.groupby("month")[c].transform("mean"))
    L[f"{c}_data"] = L[c] - L[f"{c}_val"]

# ---------------------------------------------------------------- 1. spread
w = L.minutes.clip(lower=1)
agg = {}
for c in ["off", "def", "off_data", "def_data"]:
    L[f"w_{c}"] = L[c] * w
S = L.assign(w=w).groupby(["player_id", "season_start", "team_id"]).agg(
    **{c: (f"w_{c}", "sum") for c in ["off", "def", "off_data", "def_data"]}, w=("w", "sum"), n=("match_id", "size"),
    pg=("pg", lambda s: s.value_counts().index[0]), z=("z", "mean"))
for c in ["off", "def", "off_data", "def_data"]:
    S[c] = S[c] / S.w
S = S[S.n >= 15].reset_index()
spread = S[S.pg != "?"].groupby("pg")[["off", "def", "off_data", "def_data"]].std().round(4)
spread["n"] = S.groupby("pg").size()
val_r2 = {pg: {c: round(float(np.corrcoef(g.dropna(subset=["z"]).z, g.dropna(subset=["z"])[c])[0, 1] ** 2), 3)
               for c in ["off", "def"]} for pg, g in S[S.pg != "?"].groupby("pg")}
print("1. spread of season ratings (SD, xG/90) by position:\n", spread)
print("   share of the rating explained by market value (R^2):", val_r2)

# ---------------------------------------------------------------- 3. validity, within team-season
# each monthly refit moves the whole rating scale (absorbed by the league intercept), so ratings are centred within
# competition x month before they are compared across matches
RC = ["off", "def", "def_val", "def_data", "off_val", "off_data"]
L[RC] = L[RC] - L.groupby(["competition", "month"])[RC].transform("mean")
# freeze every player's rating at his first start of the season: in-season refits learn from the same matches the
# test is scored on (a bad run worsens the ratings just as the team regresses back), which biases a within-season
# comparison. Frozen ratings carry only information from before the season (for nearly all players).
L = L.sort_values(["date", "match_id"])
L[RC] = L.groupby(["player_id", "season_start"])[RC].transform("first")
# minutes depend on the game state (starters are taken off when leading); WEIGHT=1 uses the XI as named pre-match
L["m90"] = 1.0 if os.environ.get("UNWEIGHTED") else L.minutes / 90
for c in RC:
    L[f"s_{c}"] = L[c] * L.m90
for pg in ["DEF", "MID", "ATT", "GK"]:
    L[f"s_def_{pg}"] = np.where(L.pg == pg, L["def"] * L.m90, 0.0)
cols = [c for c in L.columns if c.startswith("s_")]
X = L.groupby(["match_id", "team_id"])[cols].sum().reset_index()
M = F[["match_id", "home_team_id", "away_team_id", "home_xgn", "away_xgn", "season_start", "competition"]].dropna()
X = X.merge(M, on="match_id")
X["home"] = X.team_id == X.home_team_id
X["xg_for"] = np.where(X.home, X.home_xgn, X.away_xgn)
X["xg_against"] = np.where(X.home, X.away_xgn, X.home_xgn)
opp = X[["match_id", "team_id"] + cols].rename(columns={c: "opp_" + c for c in cols} | {"team_id": "opp_id"})
X = X.merge(opp, on="match_id")
X = X[X.team_id != X.opp_id]
X = X[X.season_start >= 2018]                      # at least one year of history behind every rating
grp = X.team_id.astype(str) + "_" + X.season_start.astype(str)


def within(df, y, xs):
    D = df[[y] + xs].astype(float)
    D = D - D.groupby(grp.loc[df.index]).transform("mean")
    m = sm.OLS(D[y], sm.add_constant(D[xs])).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(grp.loc[df.index])[0]})
    return {x: (round(m.params[x], 3), round(m.bse[x], 3), round(m.tvalues[x], 1)) for x in xs} | {"n": int(m.nobs)}


val = {
    "xG against ~ own XI def + opp XI off": within(X, "xg_against", ["s_def", "opp_s_off"]),
    "xG for ~ own XI off + opp XI def": within(X, "xg_for", ["s_off", "opp_s_def"]),
    "xG against ~ own def by position": within(X, "xg_against", ["s_def_DEF", "s_def_MID", "s_def_ATT", "s_def_GK", "opp_s_off"]),
    "xG against ~ own def value part + data part": within(X, "xg_against", ["s_def_val", "s_def_data", "opp_s_off"]),
    "xG for ~ own off value part + data part": within(X, "xg_for", ["s_off_val", "s_off_data", "opp_s_def"]),
}
print("\n3. validity within team-season [slope, se, t] (slope 1 = calibrated, 0 = no information):")
for k, v in val.items():
    print("  ", k, v)

# ---------------------------------------------------------------- 4. stability
S1 = S.copy()
S1["next"] = S1.season_start + 1
J = S1.merge(S1, left_on=["player_id", "next"], right_on=["player_id", "season_start"], suffixes=("", "_n"))
stab = {}
for label, D in [("same club", J[J.team_id == J.team_id_n]), ("after a move", J[J.team_id != J.team_id_n])]:
    for pg in ["DEF", "MID", "ATT"]:
        d = D[D.pg == pg]
        stab[(label, pg)] = {c: round(float(d[c].corr(d[c + "_n"])), 3) for c in ["off", "def", "off_data", "def_data"]} | {"n": len(d)}
print("\n4. season-to-season correlation (upper bound, overlapping fits):\n", pd.DataFrame(stab).T)

pickle.dump({"spread": spread, "value_r2": val_r2, "validity": val, "stability": pd.DataFrame(stab).T},
            open(os.path.join(HERE, "defence_check.pkl"), "wb"))
