"""Moneyball test: does a cheap player who PLAYS LIKE the stars turn out better than his price says?

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/moneyball.py      -> results/moneyball.pkl, moneyball_players.csv

Target ("the next Kane", generalised): for every season and position group, the 10 most valuable players in all
37 leagues (Transfermarkt value on 1 July after the season). Their style profiles (standardised full profile, the
LSH input; unit length) are averaged into one target profile. A player's star-likeness = cosine similarity to his
group's target, z-scored within season x group. Placebo: similarity to the 10 players around the group's MEDIAN
value (is it star-likeness, or just looking typical?).

Sample: reliable outfield main-club spells 2016-2024 with a Transfermarkt value <= EUR 5m (a small club's budget),
the top 10 themselves excluded. Outcomes, next season (t+1):
    d_log_value   log value after t+1 minus log value after t (the market's later verdict)
    net_next      plus-minus (xG/90 net) over his starts in t+1, controlling for his plus-minus in t
    step_up       his next club's squad value is at least 1.5x his current club's (he gets bought by a bigger club)
Controls: log value, age, age^2, log event minutes, his team's value rank in its league (stars play for dominant
teams, so team quality must be held fixed), league, position group, season; errors clustered by player.
Check for 2023 -> 2024: the same with the shingle similarity (multiset Jaccard to the top 10's average counts per
900 minutes, analysis/minhash.py) next to the cosine one.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from panna.download import PROCESSED
from panna.lsh import spells
from panna.recruit import group_of
from panna.exp_players import prep, EXP

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
BUDGET = 5e6
TOP = 10

P, Z = spells()
V = pd.read_parquet(os.path.join(PROCESSED, "lsh_values.parquet"))
assert len(V) == len(P) and (V.player_id.values == P.player_id.values).all()
P["value"], P["value_best"] = V.value.values, V.value_best.values
P["age"] = V.age.values
P["group"] = group_of(P.listed_position, P.listed_side).values
U = Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-9)
P = P[P.group != ""]
U = U[P.index.values]
P = P.reset_index(drop=True)

# ---------------------------------------------------------------- targets and similarity
P["sim_star"], P["sim_median"], P["is_top"] = np.nan, np.nan, False
targets = {}
for (s, g), d in P.groupby(["season_start", "group"]):
    dv = d.dropna(subset=["value"])
    if len(dv) < 50:
        continue
    top = dv.nlargest(TOP, "value")
    med = dv.iloc[(dv.value - dv.value.median()).abs().argsort()[:TOP]]
    t_star = U[top.index].mean(0); t_star /= np.linalg.norm(t_star)
    t_med = U[med.index].mean(0); t_med /= np.linalg.norm(t_med)
    P.loc[d.index, "sim_star"] = U[d.index] @ t_star
    P.loc[d.index, "sim_median"] = U[d.index] @ t_med
    P.loc[top.index, "is_top"] = True
    targets[(s, g)] = top[["player_name", "team_name", "value"]]
for c in ["sim_star", "sim_median"]:
    P[c + "_z"] = P.groupby(["season_start", "group"])[c].transform(lambda x: (x - x.mean()) / x.std())
print("example target, strikers 2023/24:\n", targets[(2023, "ST")].to_string(index=False))

# team value rank in its league
tv = P.groupby(["team_id", "competition", "season_start"]).value_best.sum()
P["team_rank"] = P.set_index(["team_id", "competition", "season_start"]).index.map(
    tv.groupby(level=["competition", "season_start"]).rank(pct=True)).values
P["team_value"] = P.set_index(["team_id", "competition", "season_start"]).index.map(tv).values

# ---------------------------------------------------------------- next season
nxt = (P.sort_values("event_minutes").drop_duplicates(["player_id", "season_start"], keep="last")
       .set_index(["player_id", "season_start"]))
k1 = list(zip(P.player_id, P.season_start + 1))
P["value_next_profile"] = nxt.value.reindex(k1).values
# Follow players even if they leave the reliable event-profile sample.
from panna.valuation_history import followup
vnext = followup(P, pd.read_csv(os.path.join(PROCESSED, "tm_link.csv"), dtype=str))
P["value_next"] = vnext.observed_value
P["value_next_date"] = vnext.observed_date
P["team_value_next"] = nxt.team_value.reindex(k1).values
P["d_log_value"] = np.log(P.value_next) - np.log(P.value)
P["step_up"] = np.where(P.team_value_next.notna(), (P.team_value_next >= 1.5 * P.team_value).astype(float), np.nan)

F, L, _ = prep()
L = L.sort_values(["date", "match_id"]).reset_index(drop=True)
R = pd.read_parquet(os.path.join(EXP, "_players_rapm.parquet"))
L = L.loc[R.index].join(R[["off", "def"]])
L = L[L.is_starter.astype(bool)]
w = L.minutes.clip(lower=1)
RS = (L.assign(wn=(L.off - L["def"]) * w, w=w).groupby(["player_id", "season_start"])
      .agg(wn=("wn", "sum"), w=("w", "sum"), n=("match_id", "size")))
RS = RS[RS.n >= 10]
RS["net"] = RS.wn / RS.w
P["net"] = RS.net.reindex(list(zip(P.player_id, P.season_start))).values
P["net_next"] = RS.net.reindex(k1).values

# ---------------------------------------------------------------- regressions
S = P[(P.value <= BUDGET) & ~P.is_top & P.season_start.between(2016, 2024)].copy()
S["log_value"] = np.log(S.value)
S["log_min"] = np.log(S.event_minutes)
ctrl = "log_value + age + I(age**2) + log_min + team_rank + C(competition) + C(group) + C(season_start)"
rows = []
for y, extra in [("d_log_value", ""), ("net_next", " + net"), ("step_up", "")]:
    for spec in ["sim_star_z", "sim_star_z + sim_median_z"]:
        D = S.dropna(subset=[y, "sim_star_z", "sim_median_z", "log_value", "age", "team_rank"] + (["net"] if extra else []))
        m = smf.ols(f"{y} ~ {spec} + {ctrl}{extra}", D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D.player_id)[0]})
        lo, hi = m.conf_int().loc["sim_star_z"]
        r = {"outcome": y, "spec": spec, "coef_star": m.params["sim_star_z"], "lo": lo, "hi": hi,
             "p": m.pvalues["sim_star_z"], "n": int(m.nobs), "mean_y": D[y].mean()}
        if "median" in spec:
            r["coef_median"] = m.params["sim_median_z"]
        rows.append(r)
Rm = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print("\nstar-likeness (+1 SD) -> next season, players <= EUR 5m:\n", Rm.round(4).to_string(index=False))
# translate: value growth in %, plus-minus in points per 38 (calibrated x0.4, 24.75 points per xG/90)
dv = Rm[(Rm.outcome == "d_log_value") & (Rm.spec == "sim_star_z + sim_median_z")].iloc[0]
dn = Rm[(Rm.outcome == "net_next") & (Rm.spec == "sim_star_z + sim_median_z")].iloc[0]
print(f"  => +1 SD star-likeness: value growth {100 * (np.exp(dv.coef_star) - 1):+.1f}% "
      f"[{100 * (np.exp(dv.lo) - 1):+.1f}, {100 * (np.exp(dv.hi) - 1):+.1f}], "
      f"plus-minus {dn.coef_star * 0.4 * 24.75:+.2f} points per 38 [{dn.lo * 0.4 * 24.75:+.2f}, {dn.hi * 0.4 * 24.75:+.2f}]")

# by position group (value growth)
byg = {}
for g, D in S.dropna(subset=["d_log_value", "sim_star_z", "sim_median_z", "age", "team_rank"]).groupby("group"):
    m = smf.ols("d_log_value ~ sim_star_z + sim_median_z + log_value + age + I(age**2) + log_min + team_rank"
                " + C(competition) + C(season_start)", D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D.player_id)[0]})
    lo, hi = m.conf_int().loc["sim_star_z"]
    byg[g] = (round(m.params["sim_star_z"], 4), round(lo, 4), round(hi, 4), int(m.nobs))
print("\nvalue growth per +1 SD star-likeness by group [coef, lo, hi, n]:", byg)

# ---------------------------------------------------------------- 2023 check with the shingle similarity
tok = pd.read_parquet(os.path.join(os.environ.get("TMPDIR", "/tmp"), "minhash_tokens_2023.parquet"))
tok = tok.groupby(["player_id", "team_id", "competition", "tok"]).n.sum().reset_index()
S23 = P[P.season_start == 2023].copy()
S23["key"] = S23.player_id.astype(str) + "|" + S23.team_id.astype(str) + "|" + S23.competition.astype(str)
tok["key"] = tok.player_id.astype(str) + "|" + tok.team_id.astype(str) + "|" + tok.competition.astype(str)
tok = tok[tok.key.isin(S23.key)]
tok = tok.merge(S23[["key", "event_minutes", "group", "value", "is_top"]], on="key")
tok["c"] = (tok.n * 900 / tok.event_minutes).clip(upper=50)
S23["sim_shingle"] = np.nan
for g, d in tok.groupby("group"):
    tgt = d[d.is_top].groupby("tok").c.sum() / d[d.is_top].key.nunique()       # average counts of the top 10
    x = d.assign(t=d.tok.map(tgt).fillna(0))
    mn = np.minimum(x.c, x.t).groupby(x.key).sum()
    sx = x.groupby("key").c.sum()
    J = mn / (sx + tgt.sum() - mn)                                              # weighted Jaccard sum(min)/sum(max)
    S23.loc[S23.key.isin(J.index), "sim_shingle"] = S23.loc[S23.key.isin(J.index), "key"].map(J).values
S23["sim_shingle_z"] = S23.groupby("group").sim_shingle.transform(lambda v: (v - v.mean()) / v.std())
C23 = S23[(S23.value <= BUDGET) & ~S23.is_top].copy()
C23["log_value"], C23["log_min"] = np.log(C23.value), np.log(C23.event_minutes)
print(f"\n2023 -> 2024 check (n with shingle similarity: {C23.sim_shingle_z.notna().sum()}), "
      f"corr(cosine, shingle) = {C23[['sim_star_z', 'sim_shingle_z']].corr().iloc[0, 1]:.2f}")
chk = {}
for y, extra in [("d_log_value", ""), ("net_next", " + net")]:
    D = C23.dropna(subset=[y, "sim_star_z", "sim_shingle_z", "sim_median_z", "age", "team_rank"] + (["net"] if extra else []))
    m = smf.ols(f"{y} ~ sim_star_z + sim_shingle_z + sim_median_z + log_value + age + I(age**2) + log_min + team_rank"
                f" + C(competition) + C(group){extra}", D).fit(cov_type="HC1")
    chk[y] = {v: (round(m.params[v], 4), round(m.conf_int().loc[v, 0], 4), round(m.conf_int().loc[v, 1], 4))
              for v in ["sim_star_z", "sim_shingle_z"]} | {"n": int(m.nobs)}
    print(" ", y, chk[y])

# today's list: the most star-like cheap players in the latest season (for the case study)
last = P[(P.season_start == 2024) & (P.value <= BUDGET) & ~P.is_top].copy()
cols = ["player_name", "team_name", "competition", "group", "age", "value", "sim_star_z", "net"]
print("\nmost star-like strikers <= EUR 5m, 2024/25:\n",
      last[last.group == "ST"].nlargest(10, "sim_star_z")[cols].round(2).to_string(index=False))
S.to_csv(os.path.join(HERE, "moneyball_players.csv"), index=False)
P.to_parquet(os.path.join(PROCESSED, "moneyball_all.parquet"))          # all spells incl. the top 10 (backtest.py)
pd.to_pickle({"results": Rm, "by_group": byg, "check_2023": chk, "targets": targets}, os.path.join(HERE, "moneyball.pkl"))
