"""Does style fit matter when a club signs a player?

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/style_fit.py      -> results/style_fit.pkl, style_fit_moves.csv

1. Team style (course topic: clustering). Every team-season in the 37 leagues gets a style vector built from its
   outfield players' event profiles (minutes-weighted): pass volume, accuracy, length, long-ball share, crosses,
   through balls, progressive passes/carries, dribbles, shots, shot distance, defensive actions, aerials, clearances,
   fouls, average action height. Standardised WITHIN competition x season (style relative to the league, so a
   Superliga possession side and a Premier League possession side look alike), then our own k-means++
   (panna.methods), k chosen by Davies-Bouldin on 2016-2023 team-seasons (silhouette agrees: k = 2,
   analysis/k_selection.py), frozen, and applied to every season.
2. Moves. A player's main club changes between two consecutive main-club spells (gap < 270 days). Source spell
   reliable (outfield, >= 900 event minutes). Destination: any main-club spell (so players who flop and barely play
   are kept). Both teams' style must be known from data the buyer has: the source team in the source season, the
   destination team in ITS previous season (before the player arrived, so his own stats never define the fit).
3. Fit. same_style = source and destination team in the same style cluster; style_dist = Euclidean distance between
   the two teams' standardised style vectors.
4. Outcomes (does the signing hold up?):
   minutes_share  his share of the destination team's league minutes (the club's own verdict, no model)
   stayed         still his main club the following season (only moves whose next season is in the data)
   d_net          change in plus-minus (xG/90 net, panna.exp_players ratings averaged over his starts) source -> dest.
                  Caveat: ratings are refitted on a rolling 4-year window, so the change is muted.
5. Controls (OLS, HC1 errors clustered by player): the same outcome before the move, age, age^2, position group,
   same-league move, league-strength change, source and destination team value rank in their league, season.
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from panna.download import PROCESSED
from panna.methods import kmeans, davies_bouldin, assign
from panna.recruit import group_of

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
FIT_YEARS = range(2016, 2024)
K_RANGE = range(2, 9)          # k by Davies-Bouldin; silhouette agrees (analysis/k_selection.py)
P90 = ["passes_p90", "progressive_passes_p90", "crosses_p90", "through_balls_p90", "long_balls_p90", "dribbles_p90",
       "progressive_carries_p90", "shots_p90", "tackles_p90", "interceptions_p90", "recoveries_p90", "aerials_p90",
       "clearances_p90", "fouls_p90"]
RAT = ["pass_accuracy", "avg_pass_length_m", "avg_shot_distance_m", "avg_x"]
META = ["player_id", "player_name", "dob", "team_id", "team_name", "competition", "season", "season_start",
        "calendar_year", "window", "first_date", "last_date", "lineup_minutes", "event_minutes", "starts",
        "main_club", "listed_position", "listed_side", "is_gk", "reliable"]

P = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"), columns=META + P90 + RAT)
P = P[(P.window == "main") & ~P.is_gk.astype(bool)].copy()
P["first_date"], P["last_date"] = pd.to_datetime(P.first_date), pd.to_datetime(P.last_date)
TS_KEY = ["team_id", "competition", "season_start"]

# ---------------------------------------------------------------- 1. team style
E = P[P.event_minutes > 0]
w = E.event_minutes.values[:, None]
num = pd.DataFrame(E[P90 + RAT].fillna(0).values * w, columns=P90 + RAT, index=E.index)
num[TS_KEY] = E[TS_KEY]
num["w"] = E.event_minutes
for c in RAT:                                     # ratios averaged only over players who have them
    num[c + "_w"] = E[c].notna() * E.event_minutes
T = num.groupby(TS_KEY).sum()
T = T[T.w >= 10 * 90 * 10]                        # at least ~10 matches of events
out = pd.DataFrame(index=T.index)
for c in P90:
    out[c] = T[c] / T.w * 10                      # team per 90 (10 outfielders)
for c in RAT:
    out[c] = T[c] / T[c + "_w"]
out["long_share"] = out.long_balls_p90 / out.passes_p90
out["def_actions_p90"] = out.tackles_p90 + out.interceptions_p90 + out.recoveries_p90
STYLE = ["passes_p90", "pass_accuracy", "avg_pass_length_m", "long_share", "progressive_passes_p90", "crosses_p90",
         "through_balls_p90", "dribbles_p90", "progressive_carries_p90", "shots_p90", "avg_shot_distance_m",
         "def_actions_p90", "aerials_p90", "clearances_p90", "fouls_p90", "avg_x"]
TSt = out[STYLE].reset_index()
g = TSt.groupby(["competition", "season_start"])[STYLE]
Zt = ((TSt[STYLE] - g.transform("mean")) / g.transform("std")).clip(-4, 4).fillna(0)
fit = TSt.season_start.isin(FIT_YEARS).values
scan = {}
for k in K_RANGE:
    lab, C, _ = kmeans(Zt.values[fit], k, n_init=20, seed=0)
    scan[k] = davies_bouldin(Zt.values[fit], lab)
K = min(scan, key=scan.get)
_, C, _ = kmeans(Zt.values[fit], K, n_init=20, seed=0)
TSt["cluster"] = assign(Zt.values, C)
Cdf = pd.DataFrame(C, columns=STYLE)
del C                                             # patsy uses C() for categoricals
NICE = {"passes_p90": "possession", "pass_accuracy": "accurate passing", "avg_pass_length_m": "long passing",
        "long_share": "long balls", "progressive_passes_p90": "progressive passing", "crosses_p90": "crossing",
        "through_balls_p90": "through balls", "dribbles_p90": "dribbling", "progressive_carries_p90": "carrying",
        "shots_p90": "shot volume", "avg_shot_distance_m": "long shots", "def_actions_p90": "defensive actions",
        "aerials_p90": "aerial play", "clearances_p90": "clearances", "fouls_p90": "fouling", "avg_x": "high line"}
names = {}
for j, r in Cdf.iterrows():
    hi = r.sort_values(ascending=False).index[:2]
    lo = r.sort_values().index[:1]
    names[j] = f"{j}: +{NICE[hi[0]]}, +{NICE[hi[1]]}, -{NICE[lo[0]]}"
print("k by Davies-Bouldin:", {k: round(v, 3) for k, v in scan.items()}, "-> k =", K)
print(pd.Series(names).to_string())
print(TSt.cluster.value_counts().sort_index().to_string())
Zt.index = pd.MultiIndex.from_frame(TSt[TS_KEY])
style = TSt.set_index(TS_KEY).cluster

# team value rank in its league (squad strength) from Transfermarkt values on reliable spells
V = pd.read_parquet(os.path.join(PROCESSED, "lsh_values.parquet"), columns=["team_name", "competition",
                                                                             "season_start", "value_best"])
tv = V.groupby(["team_name", "competition", "season_start"]).value_best.sum()
tvr = tv.groupby(level=["competition", "season_start"]).rank(pct=True)
names_ts = P.drop_duplicates(TS_KEY).set_index(TS_KEY).team_name
tv_rank = pd.Series(tvr.reindex(list(zip(names_ts.values, names_ts.index.get_level_values(1),
                                         names_ts.index.get_level_values(2)))).values, index=names_ts.index)

# ---------------------------------------------------------------- 2. moves
M = P[P.main_club.astype(bool)].sort_values(["player_id", "first_date"]).copy()
team_min = P.groupby(TS_KEY).lineup_minutes.sum() / 11
M["minutes_share"] = (M.lineup_minutes / M.set_index(TS_KEY).index.map(team_min).values).clip(0, 1)
nxt = M.groupby("player_id").shift(-1)
nxt2 = M.groupby("player_id").shift(-2)
gap = (nxt.first_date - M.last_date).dt.days
mv = M[(nxt.team_id != M.team_id) & nxt.team_id.notna() & (gap < 270) & M.reliable.astype(bool)].copy()
for c in ["team_id", "team_name", "competition", "season_start", "first_date", "minutes_share", "lineup_minutes"]:
    mv["d_" + c] = nxt.loc[mv.index, c]
mv["d_team_id"] = mv.d_team_id.astype(M.team_id.dtype)
mv["d_season_start"] = mv.d_season_start.astype(int)
# stayed: next main-club spell after the destination is at the same club (unknown if the destination is the last spell
# and the destination season is the latest in the data)
n2 = nxt2.loc[mv.index]
mv["stayed"] = np.where(n2.team_id.notna(), (n2.team_id == mv.d_team_id).astype(float), np.nan)
latest = P.groupby("competition").season_start.max()
mv.loc[n2.team_id.isna() & (mv.d_season_start < mv.d_competition.map(latest)), "stayed"] = 0.0

# destination team's style in ITS previous season (before he arrived); source team's in the source season
def prev_key(df):
    """Latest team-season of the destination club that started before the destination season."""
    ts = TSt[TS_KEY].copy()
    ts = ts.sort_values("season_start")
    res = []
    by_team = {t: g for t, g in ts.groupby("team_id")}
    for t, s in zip(df.d_team_id.values, df.d_season_start.values):
        g = by_team.get(t)
        if g is None:
            res.append((np.nan, None, np.nan)); continue
        g = g[g.season_start < s]
        if len(g) == 0 or s - g.season_start.iloc[-1] > 1:
            res.append((np.nan, None, np.nan)); continue
        r = g.iloc[-1]
        res.append((r.team_id, r.competition, r.season_start))
    return res


src_key = list(zip(mv.team_id, mv.competition, mv.season_start))
dst_key = prev_key(mv)
ok_src = np.array([k in style.index for k in src_key])
ok_dst = np.array([k[1] is not None for k in dst_key])
mv = mv[ok_src & ok_dst].copy()
src_key = [k for k, o in zip(src_key, ok_src & ok_dst) if o]
dst_key = [k for k, o in zip(dst_key, ok_src & ok_dst) if o]
mv["src_style"] = style.loc[src_key].values
mv["dst_style"] = style.loc[dst_key].values
mv["same_style"] = (mv.src_style == mv.dst_style).astype(int)
mv["style_dist"] = np.linalg.norm(Zt.loc[src_key].values - Zt.loc[dst_key].values, axis=1)
mv["src_rank"] = tv_rank.reindex(src_key).values
mv["dst_rank"] = tv_rank.reindex(dst_key).values
LC = pd.read_csv(os.path.join(PROCESSED, "league_coefficients.csv"), index_col=0).strength
mv["d_strength"] = mv.d_competition.map(LC) - mv.competition.map(LC)
mv["same_league"] = (mv.competition == mv.d_competition).astype(int)
mid = pd.to_datetime(mv.first_date) + (pd.to_datetime(mv.last_date) - pd.to_datetime(mv.first_date)) / 2
mv["age"] = (mid - pd.to_datetime(mv.dob, errors="coerce")).dt.days / 365.25
mv["group"] = group_of(mv.listed_position, mv.listed_side).values
mv = mv[(mv.group != "") & mv.age.between(16, 40)]

# ---------------------------------------------------------------- plus-minus per player-season
from panna.exp_players import prep, EXP
F, L, _ = prep()
L = L.sort_values(["date", "match_id"]).reset_index(drop=True)
R = pd.read_parquet(os.path.join(EXP, "_players_rapm.parquet"))
L = L.loc[R.index].join(R[["off", "def"]])
L = L[L.is_starter.astype(bool)]
ww = L.minutes.clip(lower=1)
L["w_net"], L["w"] = (L.off - L["def"]) * ww, ww
RS = L.groupby(["player_id", "team_id", "season_start"]).agg(w_net=("w_net", "sum"), w=("w", "sum"), n=("match_id", "size"))
RS = RS[RS.n >= 5]
RS["net"] = RS.w_net / RS.w
mv["net_src"] = RS.net.reindex(list(zip(mv.player_id, mv.team_id, mv.season_start))).values
mv["net_dst"] = RS.net.reindex(list(zip(mv.player_id, mv.d_team_id, mv.d_season_start))).values
mv["d_net"] = mv.net_dst - mv.net_src

print(f"\nmoves: {len(mv)}  same style: {mv.same_style.mean():.2f}  with plus-minus both sides: {mv.d_net.notna().sum()}"
      f"  with 'stayed' known: {mv.stayed.notna().sum()}")
print("raw means by same_style:\n", mv.groupby("same_style")[["minutes_share", "stayed", "d_net", "style_dist",
                                                              "same_league", "d_strength", "dst_rank"]].mean().round(3))

# ---------------------------------------------------------------- 5. regressions
ctrl = "age + I(age**2) + C(group) + same_league + d_strength + src_rank + dst_rank + C(d_season_start)"
res = {}
for y, base in [("d_minutes_share", "minutes_share"), ("stayed", "minutes_share"), ("d_net", "net_src")]:
    for fitvar in ["same_style", "style_dist"]:
        D = mv.dropna(subset=[y, base, "d_strength", "src_rank", "dst_rank", "age"])
        f = f"{y} ~ {fitvar} + {base} + {ctrl}" if y != "d_net" else f"{y} ~ {fitvar} + {base} + {ctrl}"
        m = smf.ols(f, D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D.player_id)[0]})
        ci = m.conf_int().loc[fitvar]
        res[(y, fitvar)] = {"coef": m.params[fitvar], "lo": ci[0], "hi": ci[1], "p": m.pvalues[fitvar], "n": int(m.nobs),
                            "mean_y": D[y].mean()}
Rt = pd.DataFrame(res).T
print("\nfit effect (controls: prior level, age, position, league move, strength, team ranks, season):\n", Rt.round(4))

# by position group (minutes share, same_style)
byg = {}
for grp, D in mv.dropna(subset=["d_minutes_share", "d_strength", "src_rank", "dst_rank", "age"]).groupby("group"):
    m = smf.ols(f"d_minutes_share ~ same_style + minutes_share + age + I(age**2) + same_league + d_strength + src_rank"
                f" + dst_rank + C(d_season_start)", D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D.player_id)[0]})
    ci = m.conf_int().loc["same_style"]
    byg[grp] = (round(m.params["same_style"], 4), round(ci[0], 4), round(ci[1], 4), int(m.nobs))
print("\nsame_style on minutes share by group [coef, lo, hi, n]:", byg)

mv.to_csv(os.path.join(HERE, "style_fit_moves.csv"), index=False)
pickle.dump({"k_scan": scan, "k": K, "centroids": Cdf, "names": names, "team_styles": TSt, "results": Rt,
             "by_group": byg}, open(os.path.join(HERE, "style_fit.pkl"), "wb"))
