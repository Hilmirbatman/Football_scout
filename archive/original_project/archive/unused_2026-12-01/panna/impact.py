"""How much does a team lose when its best player does not start? Measured directly from matches.

    /opt/anaconda3/bin/python3 -m panna.impact      # ~1 min -> PROCESSED/star_absence.csv
(used by notebook 09 section 4; replaces the earlier model-based swap test, which understated the effect)

For every team-season 2017-2025 (37 leagues) the star = the player with the highest Transfermarkt value (value_best,
notebook 11) among the team's players with >= 1,500 league minutes that season. In each league match between the
star's first and last start for the team that season, star_out = 1 if he is not in the starting XI.
Within-team-season regression (team-season fixed effects, so team quality cancels):
    outcome ~ star_out + pre-match Elo difference (team's view) + home
Outcomes: points, goal difference, xG difference. Standard errors clustered by team-season.
Caveat: absences are not random (injury, suspension, rotation in easy or dead games); the Elo control and the
fixed effects remove opponent strength and team level, not the reason for the absence.
"""
import os
import pickle

import numpy as np
import pandas as pd

from panna.download import PROCESSED
from panna.exp_eval import load_base
from panna.matches import STAGE1

def fe_ols(D, y, x=("star_out", "elo", "home")):
    """Team-season fixed effects (within transformation), cluster-robust SE by team-season."""
    D = D[D[y].notna()]
    Z = D[[y, *x]].astype(float)
    Zd = Z - Z.groupby(D.ts.values).transform("mean")
    X, Y = Zd[list(x)].values, Zd[y].values
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ Y
    e = Y - X @ b
    meat = np.zeros((len(x), len(x)))
    for g, idx in pd.Series(np.arange(len(D))).groupby(D.ts.values):
        s = X[idx.values].T @ e[idx.values]
        meat += np.outer(s, s)
    se = np.sqrt(np.diag(XtX @ meat @ XtX))
    return b[0], se[0]



def star_matches() -> pd.DataFrame:
    """One row per team-match with the team's star, star_out, points, goal and xG difference, Elo (team's view)."""
    F, _ = load_base()
    F = F[F.season_start.between(2017, 2025)]
    L = pickle.load(open(STAGE1, "rb"))[2]
    L = L[L.match_id.isin(set(F.match_id))]
    V = pd.read_parquet(os.path.join(PROCESSED, "lsh_values.parquet"))

    # team-side rows
    cols = ["match_id", "date", "season_start", "competition", "hg", "ag", "home_xg", "away_xg", "elo_diff"]
    H = F[cols + ["home_team_id"]].rename(columns={"home_team_id": "team_id"}).assign(home=1)
    A = F[cols + ["away_team_id"]].rename(columns={"away_team_id": "team_id"}).assign(home=0)
    for d, s in ((H, 1), (A, -1)):
        gf, ga = (d.hg, d.ag) if s == 1 else (d.ag, d.hg)
        xf, xa = (d.home_xg, d.away_xg) if s == 1 else (d.away_xg, d.home_xg)
        d["gd"], d["xgd"], d["elo"] = gf - ga, xf - xa, s * d.elo_diff
        d["pts"] = np.select([gf > ga, gf == ga], [3, 1], 0)
    T = pd.concat([H, A])[["match_id", "date", "season_start", "competition", "team_id", "home", "pts", "gd", "xgd", "elo"]]
    T["date"] = pd.to_datetime(T.date)

    # star per team-season: map spells to team_id via lineups
    st = L[L.is_starter.astype(bool)].merge(T[["match_id", "team_id", "season_start", "date"]], on=["match_id", "team_id"])
    ts = V[V.lineup_minutes >= 1500][["player_id", "team_name", "season_start", "value_best", "player_name"]]
    tid = st.groupby(["player_id", "season_start"]).team_id.agg(lambda x: x.value_counts().index[0]).rename("team_id")
    ts = ts.join(tid, on=["player_id", "season_start"]).dropna(subset=["team_id", "value_best"])
    star = ts.sort_values("value_best").drop_duplicates(["team_id", "season_start"], keep="last")
    span = st.groupby(["player_id", "team_id", "season_start"]).date.agg(["min", "max"])
    star = star.join(span, on=["player_id", "team_id", "season_start"])
    starts = set(zip(st.match_id, st.player_id))

    D = T.merge(star[["team_id", "season_start", "player_id", "player_name", "value_best", "min", "max"]], on=["team_id", "season_start"])
    D = D[(D.date >= D["min"]) & (D.date <= D["max"])].copy()
    D["star_out"] = [int((m, p) not in starts) for m, p in zip(D.match_id, D.player_id)]
    D["ts"] = D.team_id.astype(str) + "_" + D.season_start.astype(str)
    D = D.dropna(subset=["elo"])
    return D


def star_absence(D: pd.DataFrame | None = None) -> pd.DataFrame:
    D = star_matches() if D is None else D
    rows = []
    for name, sub in [("all stars", D),
                      ("star worth >= €30m", D[D.value_best >= 30e6]),
                      ("star worth >= €60m", D[D.value_best >= 60e6]),
                      ("star worth < €5m", D[D.value_best < 5e6])]:
        r = {"group": name, "team-seasons": sub.ts.nunique(), "matches": len(sub), "share star out": sub.star_out.mean()}
        for y in ["pts", "gd", "xgd"]:
            b, se = fe_ols(sub, y)
            r[f"{y} effect"], r[f"{y} 95% CI"] = round(b, 3), f"[{b - 1.96 * se:.3f}, {b + 1.96 * se:.3f}]"
        r["pts per 38 if out all season"] = round(38 * r["pts effect"], 1)
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    R = star_absence()
    print(R.to_string(index=False))
    R.to_csv(os.path.join(PROCESSED, "star_absence.csv"), index=False)
