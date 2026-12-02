"""Experiment: better pre-match player / starting-XI features for the 1X2 outcome model.

    OMP_NUM_THREADS=2 python3 -m panna.exp_players build     # all feature groups -> EXP/players_all.parquet
    OMP_NUM_THREADS=2 python3 -m panna.exp_players score     # validation (2024) score of each group + combos
    OMP_NUM_THREADS=2 python3 -m panna.exp_players final     # chosen set: 2025 test once, writes players_features.parquet

Every quantity attached to a match uses only data from strictly earlier dates (plus the starting XI itself).

Groups
  rapm   offensive / defensive adjusted plus-minus (Hvattum 2020 style, two rows per match: the xG a side creates
         = its attackers' offence + the opponents' defence), refitted every calendar month on the previous 4 years
         (time-decayed weights, half-life 1 year), with a market-value prior: the rating of a player is
         gamma * log(value) + ridge-shrunk deviation, gamma estimated (effectively unpenalised) inside the same fit,
         so new players get a value-based rating instead of 0. Target = xG scaled by the league's goals/xG over the
         previous 365 days (removes the upward xG drift). Features: XI offence/defence sums and the implied
         expected xG of each side.
  prod   per-player non-penalty xG per 90 (drift-normalised, exponentially decayed, shrunk to a prior), summed over
         the XI; goalkeeper shot-stopping (goals conceded - expected goals on target faced, shrunk).
  absent strength of the team's usual starters (top-11 by decayed minutes over the previous 10 matches) who do not
         start today: number, their share of usual minutes, sum of their (rapm) ratings and log values; and the XI's
         rating vs the usual XI's rating under the same up-to-date ratings. Also "usual goalkeeper missing".
  exp    XI age (mean, from date of birth), league appearances before the match (career, log), appearances for the
         current club, minutes in the last 30 days (fatigue load).
"""
from __future__ import annotations

import os
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from panna.download import CACHE, PROCESSED

EXP = os.path.join(CACHE, "processed", "exp")
SHOTS_XG = os.path.join(EXP, "shots_xg.parquet")
ALL = os.path.join(EXP, "players_all.parquet")
OUT = os.path.join(EXP, "players_features.parquet")
LN2 = np.log(2)


# ---------------------------------------------------------------- data
def shots_xg() -> pd.DataFrame:
    """Every shot with the project's gradient-boosting xG (fitted on seasons <= 2023, as panna.matches)."""
    if os.path.exists(SHOTS_XG):
        S = pd.read_parquet(SHOTS_XG)
        if "blocked" in S:
            return S
    from panna.matches import SHOTS, xg_model
    S = pd.read_parquet(SHOTS)
    r = xg_model(S)
    cols = ["match_id", "player_id", "team_id", "type_id", "penalty", "goal", "own_goal", "blocked"]
    X = r["shots"][cols + ["xg"]]
    og = S[S.own_goal][cols].assign(xg=np.nan)
    X = pd.concat([X, og])
    os.makedirs(EXP, exist_ok=True)
    X.to_parquet(SHOTS_XG)
    return X


def prep():
    """F (base match table, date-sorted), L (player-match rows with date/side/codes), league goals/xG ratio."""
    from panna.exp_eval import load_base
    from panna.matches import STAGE1
    F, _ = load_base()
    F["date"] = pd.to_datetime(F.date)
    F = F.sort_values(["date", "match_id"]).reset_index(drop=True)
    L = pickle.load(open(STAGE1, "rb"))[2]
    L = L[L.match_id.isin(set(F.match_id))].copy()
    # league goals / xG over the previous 365 days (drift normalisation)
    g = F.dropna(subset=["home_xg"]).set_index("date").sort_index()
    parts = []
    for comp, G in g.groupby("competition"):
        gs = (G.hg + G.ag).rolling("365D", closed="left").sum()
        xs = (G.home_xg + G.away_xg).rolling("365D", closed="left").sum()
        n = G.hg.rolling("365D", closed="left").count()
        parts.append(pd.DataFrame({"match_id": G.match_id.values, "ratio": np.where(n >= 50, gs / xs, np.nan)}))
    R = pd.concat(parts).set_index("match_id").ratio
    glob = (F.hg + F.ag).sum() / (F.home_xg + F.away_xg).sum()
    F["ratio"] = F.match_id.map(R).fillna(glob).clip(0.6, 1.6)
    F["home_xgn"], F["away_xgn"] = F.home_xg * F.ratio, F.away_xg * F.ratio
    L = L.merge(F[["match_id", "date", "home_team_id", "competition", "season_start"]], on="match_id")
    L["home"] = L.team_id == L.home_team_id
    L["pid"], players = pd.factorize(L.player_id)
    L = L.drop(columns=["home_team_id"])
    return F, L, players


def value_z(L: pd.DataFrame) -> np.ndarray:
    """log Transfermarkt value (latest valuation before the match, <= 400 days old) minus 14 (~1.2m EUR); NaN unknown."""
    from panna.matches import value_lookup_factory
    return value_lookup_factory()(L) - 14.0


def decayed_prev(L: pd.DataFrame, cols: list[str], half_life: float, key: str = "pid") -> pd.DataFrame:
    """For each row, sum over the same key's EARLIER dates of col * 0.5**(days ago / half_life). L sorted by date."""
    lam = LN2 / half_life
    d = (L.date - pd.Timestamp("2016-01-01")).dt.days.values.astype(float)
    out = {}
    for c in cols:
        x = L[c].values * np.exp(lam * d)
        tmp = pd.DataFrame({"k": L[key].values, "d": d, "x": x})
        # cumulative sum per key up to and including the date, minus everything on the same date
        cs = tmp.groupby("k").x.cumsum().values
        prev = cs - tmp.groupby(["k", "d"]).x.cumsum().values      # = sum over earlier days only
        out[c] = prev * np.exp(-lam * d)
    return pd.DataFrame(out, index=L.index)


# ---------------------------------------------------------------- rapm with value prior, refit monthly
def rapm_monthly(F, L, z, alpha=30.0, years=4, half_life=365.0, scale=30.0, verbose=True):
    """Returns per player-match rows (starters only) with off/def ratings from the latest monthly fit before the
    match date, plus the fit-level intercepts per match."""
    from scipy import sparse
    from sklearn.linear_model import Ridge
    M = F.dropna(subset=["home_xg"])
    comps = pd.Index(sorted(F.competition.unique()))
    Lx = L[L.match_id.isin(set(M.match_id))]
    zz = np.nan_to_num(z.loc[Lx.index].values)
    miss = np.isnan(z.loc[Lx.index].values).astype(float)
    months = pd.date_range("2017-01-01", F.date.max() + pd.offsets.MonthBegin(1), freq="MS")
    st = L[L.is_starter]
    res = []
    n_pl = int(L.pid.max()) + 1
    for cut in months:
        lo = cut - pd.DateOffset(years=years)
        Mm = M[(M.date >= lo) & (M.date < cut)]
        tgt = st[(st.date >= cut) & (st.date < cut + pd.offsets.MonthBegin(1))]
        if len(tgt) == 0 or len(Mm) < 500:
            continue
        mi = pd.Series(np.arange(len(Mm)), index=Mm.match_id.values)
        sel = Lx.match_id.isin(mi.index).values
        l = Lx[sel]
        r = mi.reindex(l.match_id).values
        w90 = l.minutes.values / 90
        h = l.home.values
        # row 2r = home attacking (target home xG), 2r+1 = away attacking
        att_row = np.where(h, 2 * r, 2 * r + 1)
        def_row = np.where(h, 2 * r + 1, 2 * r)
        used, pl = np.unique(l.pid.values, return_inverse=True)
        npu = len(used)
        nrow = 2 * len(Mm)
        rows = np.concatenate([att_row, def_row])
        colsx = np.concatenate([pl, npu + pl])
        vals = np.concatenate([w90, w90])
        X = sparse.csr_matrix((vals, (rows, colsx)), shape=(nrow, 2 * npu))
        # dense-ish extra columns (scaled up so the ridge penalty on them is negligible):
        # home, off-prior (value), def-prior (value), off-missing-value, def-missing-value, competition dummies
        e = np.zeros((nrow, 5))
        e[0::2, 0] = 1.0
        np.add.at(e[:, 1], att_row, w90 * zz[sel])
        np.add.at(e[:, 2], def_row, w90 * zz[sel])
        np.add.at(e[:, 3], att_row, w90 * miss[sel])
        np.add.at(e[:, 4], def_row, w90 * miss[sel])
        ci = comps.get_indexer(Mm.competition)
        C = sparse.csr_matrix((np.ones(nrow), (np.arange(nrow), np.repeat(ci, 2))), shape=(nrow, len(comps)))
        Xa = sparse.hstack([X, sparse.csr_matrix(e * scale), C * scale]).tocsr()
        y = np.empty(nrow)
        y[0::2], y[1::2] = Mm.home_xgn.values, Mm.away_xgn.values
        age = (cut - Mm.date).dt.days.values
        sw = np.repeat(0.5 ** (age / half_life), 2)
        m = Ridge(alpha=alpha, solver="sparse_cg", fit_intercept=True, max_iter=300, tol=1e-4).fit(Xa, y, sample_weight=sw)
        cf = m.coef_
        u_off = np.zeros(n_pl); u_def = np.zeros(n_pl); seen = np.zeros(n_pl, bool)
        u_off[used], u_def[used], seen[used] = cf[:npu], cf[npu:2 * npu], True
        ge = cf[2 * npu:2 * npu + 5] * scale
        gc = cf[2 * npu + 5:] * scale
        zt = z.loc[tgt.index].values
        mt = np.isnan(zt)
        prior_off = np.where(mt, ge[3], ge[1] * np.nan_to_num(zt))
        prior_def = np.where(mt, ge[4], ge[2] * np.nan_to_num(zt))
        res.append(pd.DataFrame({"off": prior_off + u_off[tgt.pid.values], "def": prior_def + u_def[tgt.pid.values],
                                 "seen": seen[tgt.pid.values], "comp_c": m.intercept_ + gc[comps.get_indexer(tgt.competition)],
                                 "home_c": ge[0]}, index=tgt.index))
        if verbose and cut.month == 1:
            print(f"  rapm {cut.date()}: {len(Mm)} matches, {npu} players, gamma_off {ge[1]:.3f} gamma_def {ge[2]:.3f} home {ge[0]:.3f}", flush=True)
    return pd.concat(res)


# ---------------------------------------------------------------- per-team aggregation helpers
def to_match(F, T: pd.DataFrame, diff: list[str] = ()) -> pd.DataFrame:
    """T indexed by (match_id, home bool) -> one row per match with home_/away_ columns (+ diffs)."""
    out = pd.DataFrame(index=F.match_id.values)
    for side, flag in (("home", True), ("away", False)):
        x = T.xs(flag, level=1).reindex(F.match_id.values)
        for c in T.columns:
            out[f"{side}_{c}"] = x[c].values
    for c in diff:
        out[f"{c}_diff"] = out[f"home_{c}"] - out[f"away_{c}"]
    out.index.name = "match_id"
    return out


def build(verbose=True) -> pd.DataFrame:
    t0 = time.time()
    F, L, players = prep()
    L = L.sort_values(["date", "match_id"]).reset_index(drop=True)
    print(f"prep {time.time() - t0:.0f}s, {len(L):,} rows", flush=True)
    z = pd.Series(value_z(L), index=L.index)
    L["z"] = z.values
    st_mask = L.is_starter.values

    # ---- rapm (monthly, value prior)
    rp = os.path.join(EXP, "_players_rapm.parquet")
    if os.path.exists(rp):
        R = pd.read_parquet(rp)
    else:
        R = rapm_monthly(F, L, z, verbose=verbose)
        R.to_parquet(rp)
    print(f"rapm done {time.time() - t0:.0f}s", flush=True)
    L["off"], L["def"] = R.off.reindex(L.index), R["def"].reindex(L.index)
    L["net"] = L.off - L["def"]
    st = L[st_mask]
    g = st.groupby(["match_id", "home"])
    T = g.agg(xi_off=("off", "sum"), xi_def=("def", "sum"), xi_net=("net", "sum"), xi_net_max=("net", "max"),
              xi_n=("off", "size"))
    T = T.drop(columns="xi_n")
    T["xi_unseen"] = (~R.seen.reindex(st.index).fillna(False).astype(bool)).groupby([st.match_id, st.home]).sum()
    cc = R[["comp_c", "home_c"]].groupby(st.match_id.reindex(R.index)).first()
    A = to_match(F, T, diff=["xi_net"])
    A["rapm_xg_home"] = cc.comp_c.reindex(A.index) + cc.home_c.reindex(A.index) + A.home_xi_off + A.away_xi_def
    A["rapm_xg_away"] = cc.comp_c.reindex(A.index) + A.away_xi_off + A.home_xi_def
    A["rapm_xg_diff"] = A.rapm_xg_home - A.rapm_xg_away
    A["rapm_xg_total"] = A.rapm_xg_home + A.rapm_xg_away
    A.columns = [c if c.startswith("rapm") else c.replace("xi_", "rp_") for c in A.columns]
    groups = {"rapm": list(A.columns)}

    # ---- production: npxG per 90 and GK shot stopping
    S = shots_xg()
    S = S[S.match_id.isin(set(F.match_id))]
    ratio = F.set_index("match_id").ratio
    npx = S[~S.own_goal & ~S.penalty].assign(xg=lambda d: d.xg * d.match_id.map(ratio))
    pm = npx.groupby(["match_id", "player_id"]).xg.sum()
    has_shots = set(F.match_id[F.home_xg.notna()])
    L["npxg"] = pm.reindex(pd.MultiIndex.from_arrays([L.match_id, L.player_id])).fillna(0).values
    L["obs"] = L.match_id.isin(has_shots).astype(float)
    L["m90"] = L.minutes / 90 * L.obs
    L["npxg"] *= L.obs
    D = decayed_prev(L, ["npxg", "m90"], half_life=365.0)
    k = 5.0                                                     # prior worth 5 full matches
    prior = (L.npxg.sum() / L.m90.sum())
    # positional prior: mean npxG/90 by position
    pos_rate = (L.groupby("position").npxg.sum() / L.groupby("position").m90.sum()).fillna(prior)
    pr = L.position.map(pos_rate).fillna(prior).values
    L["npxg90"] = (D.npxg.values + k * pr) / (D.m90.values + k)
    L["exp90"] = D.m90.values
    # goalkeeper: goals - expected goals from on-target shots faced (on-target conversion model fitted <= 2023)
    on = S[~S.own_goal & S.type_id.isin([15, 16]) & ~S.blocked.fillna(False).astype(bool)].copy()
    seas = F.set_index("match_id").season_start
    on["season_start"] = on.match_id.map(seas)
    from sklearn.linear_model import LogisticRegression
    lx = np.log(np.clip(on.xg.values, 1e-3, 0.999) / (1 - np.clip(on.xg.values, 1e-3, 0.999)))
    Xo = np.c_[lx, on.penalty.values.astype(float)]
    trm = (on.season_start <= 2023).values
    lr = LogisticRegression().fit(Xo[trm], on.goal.values[trm])
    on["psxg"] = lr.predict_proba(Xo)[:, 1]
    fac = on.groupby(["match_id", "team_id"]).agg(psxg=("psxg", "sum"), goals=("goal", "sum"))
    # attribute to the defending team: find opponent
    opp = pd.concat([F[["match_id", "home_team_id", "away_team_id"]].rename(columns={"home_team_id": "t", "away_team_id": "o"}),
                     F[["match_id", "away_team_id", "home_team_id"]].rename(columns={"away_team_id": "t", "home_team_id": "o"})])
    fac = fac.reset_index().merge(opp, left_on=["match_id", "team_id"], right_on=["match_id", "t"])
    fac = fac.groupby(["match_id", "o"])[["psxg", "goals"]].sum()
    gk = L.is_starter & (L.position == "Goalkeeper") & (L.minutes >= 85)
    L["gk_obs"] = (gk & (L.obs > 0)).astype(float)
    key = pd.MultiIndex.from_arrays([L.match_id, L.team_id])
    L["gk_ps"] = fac.psxg.reindex(key).fillna(0).values * L.gk_obs
    L["gk_ga"] = fac.goals.reindex(key).fillna(0).values * L.gk_obs
    D2 = decayed_prev(L, ["gk_ps", "gk_ga", "gk_obs"], half_life=730.0)
    kg = 30.0                                                   # shrink: ~30 on-target-xG of prior evidence
    L["gk_prev"] = (D2.gk_ps.values - D2.gk_ga.values) / (D2.gk_ps.values + kg)      # goals prevented per xG on target
    L["gk_games"] = D2.gk_obs.values
    st = L[st_mask]
    isgk = st.position == "Goalkeeper"
    T = st.groupby(["match_id", "home"]).agg(xi_npxg90=("npxg90", "sum"), xi_npxg90_max=("npxg90", "max"))
    T["gk_prevent"] = st[isgk].groupby(["match_id", "home"]).gk_prev.first()
    T["gk_games"] = np.log1p(st[isgk].groupby(["match_id", "home"]).gk_games.first())
    B = to_match(F, T, diff=["xi_npxg90", "gk_prevent"])
    groups["prod"] = list(B.columns)

    # ---- experience / age / load
    from panna.download import fetch
    P = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"), columns=["player_id", "dob"])
    dob = pd.to_datetime(P.dropna().drop_duplicates("player_id").set_index("player_id").dob, errors="coerce")
    L["age"] = (L.date - L.player_id.map(dob)).dt.days / 365.25
    L["one"] = 1.0
    L["min_raw"] = L.minutes.astype(float)
    Dexp = decayed_prev(L, ["one"], half_life=1e6)              # career league appearances (no decay)
    L["apps"] = Dexp.one.values
    L["pt"] = L.player_id + "|" + L.team_id
    Dclub = decayed_prev(L, ["one"], half_life=1e6, key="pt")
    L["club_apps"] = Dclub.one.values
    # minutes in the previous 30 days (league only) ~ decayed with half-life 10 days
    L["load"] = decayed_prev(L, ["min_raw"], half_life=10.0).min_raw.values / 90
    st = L[st_mask]
    T = st.groupby(["match_id", "home"]).agg(xi_age=("age", "mean"), xi_apps=("apps", lambda s: np.log1p(s).mean()),
                                            xi_club_apps=("club_apps", lambda s: np.log1p(s).mean()),
                                            xi_load=("load", "mean"))
    C = to_match(F, T, diff=["xi_age", "xi_apps", "xi_club_apps", "xi_load"])
    groups["exp"] = list(C.columns)

    # ---- absent regulars: usual starters = top 11 by decayed minutes over previous matches of this team
    L["tm"] = L.match_id + "|" + L.team_id
    order = L.drop_duplicates("tm")[["tm", "match_id", "team_id", "home", "date"]].sort_values(["team_id", "date"])
    mins = L.groupby("tm").apply(lambda d: list(zip(d.player_id, d.minutes, d.position)), include_groups=False)
    starters = L[st_mask].groupby("tm").player_id.agg(set)
    # latest rating / value / gk flag of each player known at each match: use the values attached to today's
    # rows for starters; for absent players use their latest row before (ratings from the most recent fit)
    last_net, last_z = {}, {}
    from collections import Counter, defaultdict
    hist = defaultdict(list)
    rows = []
    by_tm = {tm: d for tm, d in L[["tm", "player_id", "net", "z"]].groupby("tm")}
    for tm, m, t, h, d in zip(order.tm, order.match_id, order.team_id, order.home, order.date):
        q = hist[t][-10:]
        xi = starters.get(tm, set())
        if len(q) >= 3:
            c = Counter()
            gkc = Counter()
            for w, mm in enumerate(q):
                wt = 0.85 ** (len(q) - 1 - w)
                for p, mi, pos in mm:
                    c[p] += wt * mi
                    if pos == "Goalkeeper":
                        gkc[p] += wt * mi
            usual = [p for p, _ in c.most_common(11)]
            tot = sum(c[p] for p in usual)
            absent = [p for p in usual if p not in xi]
            ugk = gkc.most_common(1)[0][0] if gkc else None
            a_net = sum(last_net.get(p, 0.0) for p in absent)
            a_z = sum(np.nan_to_num(last_z.get(p, np.nan)) for p in absent)
            u_net = sum(last_net.get(p, 0.0) for p in usual)
            rows.append((m, h, len(absent), sum(c[p] for p in absent) / max(tot, 1e-9), a_net, a_z, u_net,
                         float(ugk is not None and ugk not in xi)))
        else:
            rows.append((m, h, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan))
        dd = by_tm[tm]
        for p, nt, zv in zip(dd.player_id, dd.net, dd.z):
            if not np.isnan(nt):
                last_net[p] = nt
            if not np.isnan(zv):
                last_z[p] = zv
        hist[t].append(mins[tm])
        if len(hist[t]) > 12:
            hist[t] = hist[t][-10:]
    T = pd.DataFrame(rows, columns=["match_id", "home", "abs_n", "abs_share", "abs_net", "abs_value", "usual_net",
                                    "gk_change"]).set_index(["match_id", "home"])
    D = to_match(F, T, diff=["abs_net", "abs_share"])
    D["home_net_vs_usual"] = A.home_rp_net.reindex(D.index) - D.home_usual_net
    D["away_net_vs_usual"] = A.away_rp_net.reindex(D.index) - D.away_usual_net
    D["net_vs_usual_diff"] = D.home_net_vs_usual - D.away_net_vs_usual
    groups["absent"] = list(D.columns)

    X = pd.concat([A, B, C, D], axis=1)
    X.index.name = "match_id"
    X = X.astype(float)
    os.makedirs(EXP, exist_ok=True)
    X.to_parquet(ALL)
    pickle.dump(groups, open(os.path.join(EXP, "players_groups.pkl"), "wb"))
    print(f"build done {time.time() - t0:.0f}s, {X.shape}", flush=True)
    return X


def load():
    return pd.read_parquet(ALL), pickle.load(open(os.path.join(EXP, "players_groups.pkl"), "rb"))


CORE = ["rapm_xg_diff", "rapm_xg_total", "rp_net_diff", "home_rp_off", "home_rp_def", "away_rp_off", "away_rp_def"]
BEST = CORE


def core_from_ratings(F, L, R) -> pd.DataFrame:
    st = L[L.is_starter].join(R[["off", "def", "comp_c", "home_c"]], how="inner")
    st["net"] = st.off - st["def"]
    T = st.groupby(["match_id", "home"]).agg(rp_off=("off", "sum"), rp_def=("def", "sum"), rp_net=("net", "sum"))
    A = to_match(F, T, diff=["rp_net"])
    cc = st.groupby("match_id")[["comp_c", "home_c"]].first()
    A["rapm_xg_home"] = cc.comp_c.reindex(A.index) + cc.home_c.reindex(A.index) + A.home_rp_off + A.away_rp_def
    A["rapm_xg_away"] = cc.comp_c.reindex(A.index) + A.away_rp_off + A.home_rp_def
    A["rapm_xg_diff"] = A.rapm_xg_home - A.rapm_xg_away
    A["rapm_xg_total"] = A.rapm_xg_home + A.rapm_xg_away
    return A[CORE]


def ablation():
    """RAPM core features without the market-value prior (all values treated as unknown -> plain ridge to a
    common constant) and with a shorter / longer memory; scored on validation only."""
    from panna.exp_eval import score_features
    F, L, _ = prep()
    L = L.sort_values(["date", "match_id"]).reset_index(drop=True)
    z = pd.Series(value_z(L), index=L.index)
    variants = {"no value prior": dict(z=pd.Series(np.nan, index=L.index)),
                "half-life 2y, alpha 60": dict(z=z, half_life=730.0, alpha=60.0)}
    for name, kw in variants.items():
        zz = kw.pop("z")
        R = rapm_monthly(F, L, zz, verbose=False, **kw)
        print(name, score_features(core_from_ratings(F, L, R)), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build()
    elif cmd == "score":
        from panna.exp_eval import score_features
        X, groups = load()
        for name, cols in groups.items():
            print(name, score_features(X, cols=cols), flush=True)
    elif cmd == "ablation":
        ablation()
    elif cmd == "final":
        from panna.exp_eval import score_features
        X, _ = load()
        X[BEST].to_parquet(OUT)
        print(OUT, BEST)
        print(score_features(X, cols=BEST, final=True), flush=True)
