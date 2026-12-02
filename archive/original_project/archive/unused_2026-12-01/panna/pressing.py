"""Pressing from StatsBomb, attached to pannadata player-seasons, and predicted for every player with LSH neighbours.

    python3 -m panna.statsbomb          # extract per player-match tables (streams ~9 GB of event files)
    python3 -c "from panna.statsbomb import link; link()"
    python3 -m panna.pressing           # -> PROCESSED/pressing.parquet, pressing_results.pkl

Pressure measures, per player-season (minutes-weighted over all StatsBomb matches of that spell):
    press90      pressures per 90 minutes
    padj90       possession-adjusted: each match's pressures x 0.5 / (1 - own possession share), so a player of a
                 team that has the ball 70% of the time is not penalised for having few chances to press
    att_share    share of pressures in the attacking third
    regain_rate  share of pressures after which the team wins the ball within 5 s
    resist       pass completion when under pressure (press resistance)
A StatsBomb match is attached to the pannadata main-club spell that covers its date (tournament matches: the
spell that ended at most 100 days before). Club and international matches are kept apart.

Prediction: for each player-season with enough StatsBomb minutes, its pressing is predicted (course topic: similar
items) from the k most similar *other players'* measured seasons, found with the LSH index of notebook 11 on the
171-feature pannadata profile. Compared, out of fold (folds by player), with a position baseline and a ridge
regression on the same profile. Ridge wins (and a blend does not help), so the final estimates (*_est) are ridge;
the neighbour averages are kept as *_nb. The neighbour model is then applied to all 71,580 player-seasons of
notebook 11. Reference rows include 2015/16 (StatsBomb's full big-five season), so the index covers 2015/16-2025/26.
"""
from __future__ import annotations

import os
import pickle
import time

import numpy as np
import pandas as pd

from panna.download import PROCESSED, export

INTL = {"FIFA World Cup", "UEFA Euro", "Copa America", "African Cup of Nations"}
TARGETS = ["press90", "padj90", "att_share", "regain_rate", "resist"]


def spells_ext():
    """Like lsh.spells() but from 2015/16, so StatsBomb's full 2015/16 big-five seasons can serve as reference
    players (profiles are standardised within season, so the 2016+ rows are identical to notebook 11's)."""
    from panna import style as ST
    P = ST.profiles(None)
    P = P[P.season_start.between(2015, 2025) & P.main_club & ~P.is_gk].copy()
    cols = ST.groups(P)["full (summary + tokens + network + xT)"]
    Z = pd.concat([ST.prep(g[cols]) for _, g in P.groupby("season_start")]).loc[P.index]
    P = P.reset_index(drop=True)
    P.attrs["cols"] = list(cols)
    return P, Z.values.astype(np.float32)


def player_matches() -> pd.DataFrame:
    PM = pd.read_parquet(os.path.join(PROCESSED, "sb_player_match.parquet"))
    M = pd.read_parquet(os.path.join(PROCESSED, "sb_matches.parquet"))
    TM = pd.read_parquet(os.path.join(PROCESSED, "sb_team_match.parquet"))
    L = pd.read_csv(os.path.join(PROCESSED, "sb_link.csv"))
    PM = (PM.merge(M[["match_id", "competition", "season", "date"]], on="match_id")
            .merge(TM[["match_id", "team", "possession"]], on=["match_id", "team"], how="left")
            .merge(L[["sb_player_id", "player_id"]].rename(columns={"player_id": "pid"}),
                   left_on="player_id", right_on="sb_player_id", how="left"))
    PM["date"] = pd.to_datetime(PM.date)
    PM["intl"] = PM.competition.isin(INTL)
    PM["press_adj"] = PM.Pressure * 0.5 / (1 - PM.possession.clip(0.2, 0.8))
    return PM


def attach(PM: pd.DataFrame, V: pd.DataFrame) -> pd.DataFrame:
    """Row of V (the notebook-11 spell table) for each linked StatsBomb player-match, or -1."""
    D = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"),
                        columns=["player_id", "team_name", "season_start", "first_date", "last_date"])
    S = V[["player_id", "team_name", "season_start"]].reset_index().rename(columns={"index": "row"}).merge(
        D.drop_duplicates(["player_id", "team_name", "season_start"]), on=["player_id", "team_name", "season_start"])
    S["first_date"], S["last_date"] = pd.to_datetime(S.first_date), pd.to_datetime(S.last_date)
    j = PM[PM.pid.notna()].reset_index()[["index", "pid", "date", "intl"]].merge(S, left_on="pid", right_on="player_id")
    j = j[(j.date >= j.first_date - pd.Timedelta(days=45)) & (j.date <= j.last_date + pd.Timedelta(days=100))]
    # club match inside the spell first; otherwise (tournaments) the spell that ended most recently before the date
    j["inside"] = (j.date >= j.first_date) & (j.date <= j.last_date)
    j["gap"] = (j.date - j.last_date).dt.days.clip(lower=0)
    j = j.sort_values(["index", "inside", "gap"], ascending=[True, False, True]).drop_duplicates("index")
    row = pd.Series(-1, index=PM.index)
    row[j["index"].values] = j.row.values
    return row


def aggregate(PM: pd.DataFrame, min_minutes: float) -> pd.DataFrame:
    g = PM[PM.row >= 0].groupby(["row", "intl"])
    A = g.agg(minutes=("minutes", "sum"), matches=("match_id", "nunique"), Pressure=("Pressure", "sum"),
              press_adj=("press_adj", "sum"), press_att=("press_att", "sum"), regain=("regain", "sum"),
              counterpress=("counterpress", "sum"), pass_up=("pass_up", "sum"), pass_up_cmp=("pass_up_cmp", "sum"),
              competitions=("competition", lambda x: ", ".join(sorted(set(x))))).reset_index()
    A = A[A.minutes >= min_minutes]
    A["press90"] = A.Pressure / A.minutes * 90
    A["padj90"] = A.press_adj / A.minutes * 90
    A["att_share"] = A.press_att / A.Pressure
    A["regain_rate"] = A.regain / A.Pressure
    A["resist"] = np.where(A.pass_up >= 20, A.pass_up_cmp / A.pass_up.clip(lower=1), np.nan)
    return A


def split_half(PM: pd.DataFrame, min_minutes: float) -> dict:
    """Reliability of each measure: correlation between odd and even matches of the same spell."""
    out = {}
    PM = PM[PM.row >= 0].sort_values("date")
    PM["half"] = PM.groupby(["row", "intl"]).cumcount() % 2
    halves = [aggregate(PM[PM.half == h], min_minutes / 2).set_index(["row", "intl"]) for h in (0, 1)]
    a, b = halves[0].join(halves[1], lsuffix="_a", rsuffix="_b", how="inner"), None
    for t in TARGETS:
        x = a[[f"{t}_a", f"{t}_b"]].dropna()
        out[t] = (x.corr().iat[0, 1], len(x))
    return out


def oof_predict(A: pd.DataFrame, Z: np.ndarray, V: pd.DataFrame, idx, k: int = 10, folds: int = 5, seed: int = 0) -> pd.DataFrame:
    """Out-of-fold predictions (folds by player) of every target: baseline, ridge, LSH neighbours."""
    from sklearn.linear_model import RidgeCV
    rows = A.row.values
    pid = V.player_id.values[rows]
    u = np.unique(pid)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(u, rng.integers(0, folds, len(u))))
    f = np.array([fold_of[p] for p in pid])
    pos = V.listed_position.fillna("?").values[rows]
    labelled = np.zeros(len(V), bool)
    out = A[["row", "intl"]].copy()
    for t in TARGETS:
        y = A[t].values
        ok = ~np.isnan(y)
        base, ridge, nb = np.full(len(A), np.nan), np.full(len(A), np.nan), np.full(len(A), np.nan)
        for k_ in range(folds):
            tr, te = ok & (f != k_), ok & (f == k_)
            s = pd.Series(y[tr]).groupby(pos[tr]).mean()
            base[te] = pd.Series(pos[te]).map(s).fillna(y[tr].mean()).values
            m = RidgeCV(alphas=np.logspace(0, 4, 9)).fit(Z[rows[tr]], y[tr])
            ridge[te] = m.predict(Z[rows[te]])
            # neighbours: only training-fold measured spells may be returned
            labelled[:] = False
            labelled[rows[tr]] = True
            yv = pd.Series(y[tr], index=rows[tr]).groupby(level=0).mean()
            for i in np.flatnonzero(te):
                nbr, sim, _ = idx.query(rows[i], k, exclude=~labelled)
                if len(nbr):
                    w = np.clip(sim, 0, None) + 1e-6
                    nb[i] = np.average(yv.loc[nbr].values, weights=w)
        out[f"{t}_base"], out[f"{t}_ridge"], out[f"{t}_lsh"] = base, ridge, nb
    return out


def r2(y, p):
    m = ~np.isnan(y) & ~np.isnan(p)
    return 1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)


def run(min_minutes: float = 270, k: int = 10) -> dict:
    from panna import lsh
    t0 = time.time()
    V0 = pd.read_parquet(os.path.join(PROCESSED, "lsh_values.parquet"))
    V, Z = spells_ext()                     # 2015/16-2025/26; the 2016+ rows are notebook 11's spells
    PM = player_matches()
    PM["row"] = attach(PM, V).values
    res = {"matches": PM.match_id.nunique(), "players_sb": PM.player_id.nunique(),
           "players_linked": PM.pid.nunique(), "pm_attached": float((PM.row >= 0).mean()),
           "by_comp": PM.assign(att=PM.row >= 0, lnk=PM.pid.notna()).groupby(["competition", "season"])
                        .agg(matches=("match_id", "nunique"), linked=("lnk", "mean"), attached=("att", "mean")).reset_index()}
    A = aggregate(PM, min_minutes)
    A = A.join(V[["player_name", "team_name", "competition", "season", "season_start", "listed_position"]].add_prefix("p_"), on="row")
    res["reliability"] = split_half(PM, 2 * min_minutes)
    print(f"{len(A):,} measured player-seasons (club {(~A.intl).sum():,}, international {A.intl.sum():,}); "
          f"{time.time() - t0:.0f} s", flush=True)
    idx = lsh.LSHIndex(Z)
    R2 = {}
    preds = {}
    for intl, g in A.groupby("intl"):
        g = g.reset_index(drop=True)
        o = oof_predict(g, Z, V, idx, k)
        preds[intl] = g.merge(o, on=["row", "intl"])
        R2["international" if intl else "club"] = {
            t: {m: r2(g[t].values, o[f"{t}_{m}"].values) for m in ("base", "ridge", "lsh")} for t in TARGETS}
    res["r2"], res["oof"] = R2, preds
    # club vs international pressing of the same player-season
    both = A[~A.intl].merge(A[A.intl], on="row", suffixes=("_club", "_intl"))
    res["club_vs_intl"] = {t: (both[f"{t}_club"].corr(both[f"{t}_intl"]), len(both)) for t in TARGETS}
    # predict for everyone from club-measured spells (club pressing is the quantity a recruiter wants)
    C = A[~A.intl]
    labelled = np.zeros(len(V), bool); labelled[C.row.values] = True
    yv = C.set_index("row")[TARGETS]
    est = np.full((len(V), len(TARGETS)), np.nan); nsim = np.full(len(V), np.nan)
    same = V.player_id.values
    for i in range(len(V)):
        ex = ~labelled
        nbr, sim, _ = idx.query(i, k, exclude=ex)
        nbr, sim = nbr[same[nbr] != same[i]], sim[same[nbr] != same[i]]
        if len(nbr):
            w = np.clip(sim, 0, None) + 1e-6
            Y = yv.loc[nbr].values
            ok = ~np.isnan(Y)
            est[i] = np.where(ok.any(0), np.nansum(Y * w[:, None], 0) / np.maximum((ok * w[:, None]).sum(0), 1e-9), np.nan)
            nsim[i] = sim.mean()
    out = V[["player_id", "player_name", "team_name", "competition", "season", "season_start", "listed_position"]].copy()
    # final estimate: ridge on the profile (best out of fold); the LSH neighbour average is kept as *_nb
    from sklearn.linear_model import RidgeCV
    coefs = {}
    for j, t in enumerate(TARGETS):
        ok = C[t].notna().values
        m = RidgeCV(alphas=np.logspace(0, 4, 9)).fit(Z[C.row.values[ok]], C[t].values[ok])
        out[f"{t}_est"] = m.predict(Z)
        out[f"{t}_nb"] = est[:, j]
        coefs[t] = pd.Series(m.coef_, index=V.attrs["cols"]).sort_values()
    res["coefs"] = coefs
    out["nb_sim"] = nsim
    for t in TARGETS + ["minutes"]:
        out[f"{t}_sb"] = out.index.map(C.set_index("row")[t])
    key = ["player_id", "team_name", "season_start"]
    out = V0[key + ["age", "lineup_minutes", "value_best"]].merge(out.drop_duplicates(key), on=key, how="left")
    out.to_parquet(os.path.join(PROCESSED, "pressing.parquet"))     # same rows and order as lsh_values.parquet
    res["coverage_est"] = int(out.padj90_est.notna().sum())
    res["measured"] = A
    pickle.dump(res, open(os.path.join(PROCESSED, "pressing_results.pkl"), "wb"))
    export(os.path.join(PROCESSED, "pressing.parquet"))
    print(pd.DataFrame({k_: {t: round(v[t]["lsh"], 3) for t in TARGETS} for k_, v in R2.items()}))
    print(f"done in {time.time() - t0:.0f} s")
    return res


if __name__ == "__main__":
    run()
