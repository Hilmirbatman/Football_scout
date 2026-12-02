"""Player-to-team fit: does a player whose own style matches how his new club's players in his position play do better?

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/style_fit_player.py   (after analysis/style_fit.py)

Player style: the 24 recruit.STYLE features of his source spell, standardised within competition x season x position
group (how he plays relative to players in his position in his own league).
Destination profile: the minutes-weighted mean of the same standardised vectors over the destination club's players
in his position group, in the club's season BEFORE he arrived (what the buyer could see).
fit_cos = cosine(player, destination profile). +1: he plays like the club's existing players in his position; -1: the
opposite. The same for his source club (leave-one-out) gives how typical he was where he came from.
Example test (the possession-team-signs-a-counter-striker question): strikers only, the player's pass volume (z
within league and position) x the destination team's possession (team passes per 90, z within league).
Outcomes and controls as in analysis/style_fit.py.
"""
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from panna.recruit import load, STYLE

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
S = load()
S["team_id"] = S.team_id.astype(str)
g = S.groupby(["competition", "season", "group"])[STYLE]
Z = ((S[STYLE] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0).clip(-4, 4)
ZC = [f"z_{c}" for c in STYLE]
S[ZC] = Z.values
w = S.event_minutes.values[:, None]
S[[f"w_{c}" for c in STYLE]] = Z.values * w
WC = [f"w_{c}" for c in STYLE]
TG = S.groupby(["team_id", "season_start", "group"]).agg(**{c: (c, "sum") for c in WC}, wsum=("event_minutes", "sum"),
                                                         n=("player_id", "size"))

mv = pd.read_csv(os.path.join(HERE, "style_fit_moves.csv"), dtype={"team_id": str, "d_team_id": str, "player_id": str})
S["player_id"] = S.player_id.astype(str)
pz = S.drop_duplicates(["player_id", "team_id", "season_start"]).set_index(["player_id", "team_id", "season_start"])
key = list(zip(mv.player_id, mv.team_id, mv.season_start))
ok = np.array([k in pz.index for k in key])
mv = mv[ok].reset_index(drop=True)
key = [k for k, o in zip(key, ok) if o]
Xp = pz.loc[key, ZC].values
own_w = pz.loc[key, WC].values
own_m = pz.loc[key, "event_minutes"].values


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


# destination: the club's previous season (1 season back at most), same position group, >= 2 players
dst = np.full((len(mv), len(STYLE)), np.nan)
for i, (t, s, grp) in enumerate(zip(mv.d_team_id, mv.d_season_start, mv.group)):
    for back in (1, 0) if False else (1,):
        k = (t, s - back, grp)
        if k in TG.index and TG.loc[k, "n"] >= 2:
            r = TG.loc[k]
            dst[i] = r[WC].values.astype(float) / r.wsum
# source: leave-one-out (his teammates in his position)
src = np.full_like(dst, np.nan)
for i, (t, s, grp) in enumerate(zip(mv.team_id, mv.season_start, mv.group)):
    k = (t, s, grp)
    if k in TG.index and TG.loc[k, "n"] >= 2:
        r = TG.loc[k]
        src[i] = (r[WC].values.astype(float) - own_w[i]) / (r.wsum - own_m[i])
mv["fit_cos"] = (unit(Xp) * unit(dst)).sum(1)
mv["src_cos"] = (unit(Xp) * unit(src)).sum(1)
mv.loc[np.isnan(dst).any(1), "fit_cos"] = np.nan
mv.loc[np.isnan(src).any(1), "src_cos"] = np.nan
mv["player_pass_z"] = pz.loc[key, "z_passes_p90"].values

# destination team possession (team passes per 90, z within league) in its previous season
TS = pickle.load(open(os.path.join(HERE, "style_fit.pkl"), "rb"))["team_styles"]
TS["team_id"] = TS.team_id.astype(str)
TS["poss_z"] = TS.groupby(["competition", "season_start"]).passes_p90.transform(lambda x: (x - x.mean()) / x.std())
pos = TS.drop_duplicates(["team_id", "season_start"]).set_index(["team_id", "season_start"]).poss_z
mv["dst_poss_z"] = pos.reindex(list(zip(mv.d_team_id, mv.d_season_start - 1))).values

D0 = mv.dropna(subset=["fit_cos"])
print(f"moves with player fit: {len(D0)} of {len(mv)}")
print("fit_cos quantiles:", D0.fit_cos.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
D0 = D0.assign(fit_q=pd.qcut(D0.fit_cos, 5, labels=["1 worst", "2", "3", "4", "5 best"]))
print("raw outcomes by fit quintile:\n", D0.groupby("fit_q", observed=True)[["d_minutes_share", "stayed", "d_net",
                                                                            "minutes_share", "dst_rank"]].mean().round(3))

ctrl = "age + I(age**2) + C(group) + same_league + d_strength + src_rank + dst_rank + C(d_season_start)"
res = {}
for y, base in [("d_minutes_share", "minutes_share"), ("stayed", "minutes_share"), ("d_net", "net_src")]:
    for spec, extra in [("fit_cos", ""), ("fit_cos + team dist + src typicality", " + style_dist + src_cos")]:
        D = mv.dropna(subset=[y, base, "fit_cos", "src_cos", "d_strength", "src_rank", "dst_rank", "age"])
        sd = D.fit_cos.std()
        m = smf.ols(f"{y} ~ fit_cos + {base} + {ctrl}{extra}", D).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(D.player_id)[0]})
        lo, hi = m.conf_int().loc["fit_cos"]
        res[(y, spec)] = {"per_1sd": m.params["fit_cos"] * sd, "lo": lo * sd, "hi": hi * sd, "p": m.pvalues["fit_cos"],
                          "n": int(m.nobs), "mean_y": D[y].mean()}
R = pd.DataFrame(res).T
print("\nplayer-to-team fit, effect of +1 SD fit_cos:\n", R.round(4))

byg = {}
for grp, D in mv.dropna(subset=["d_minutes_share", "fit_cos", "d_strength", "src_rank", "dst_rank", "age"]).groupby("group"):
    m = smf.ols("d_minutes_share ~ fit_cos + minutes_share + age + I(age**2) + same_league + d_strength + src_rank"
                " + dst_rank + C(d_season_start)", D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D.player_id)[0]})
    lo, hi = m.conf_int().loc["fit_cos"]
    sd = D.fit_cos.std()
    byg[grp] = tuple(round(v, 4) for v in (m.params["fit_cos"] * sd, lo * sd, hi * sd)) + (int(m.nobs),)
print("\nminutes share, +1 SD fit by group [eff, lo, hi, n]:", byg)

# the example: strikers, own pass volume x destination possession
ex = {}
ST = mv[(mv.group == "ST")].dropna(subset=["dst_poss_z", "d_strength", "src_rank", "dst_rank", "age"])
for y, base in [("d_minutes_share", "minutes_share"), ("stayed", "minutes_share"), ("d_net", "net_src")]:
    D = ST.dropna(subset=[y, base])
    m = smf.ols(f"{y} ~ player_pass_z * dst_poss_z + {base} + age + I(age**2) + same_league + d_strength + src_rank"
                " + dst_rank + C(d_season_start)", D).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(D.player_id)[0]})
    t = "player_pass_z:dst_poss_z"
    lo, hi = m.conf_int().loc[t]
    ex[y] = (round(m.params[t], 4), round(lo, 4), round(hi, 4), round(m.pvalues[t], 3), int(m.nobs))
print("\nstrikers: pass volume x destination possession interaction [coef, lo, hi, p, n]:", ex)
cell = ST.assign(low_pass=ST.player_pass_z < -0.5, poss_team=ST.dst_poss_z > 0.5)
print(cell.groupby(["low_pass", "poss_team"])[["d_minutes_share", "stayed", "d_net"]].agg(["mean", "size"]).round(3))

mv.to_csv(os.path.join(HERE, "style_fit_player_moves.csv"), index=False)
pickle.dump({"results": R, "by_group": byg, "striker_example": ex}, open(os.path.join(HERE, "style_fit_player.pkl"), "wb"))
