"""Recruitment study: archetypes, ageing, market value, team needs and fit.

    from panna.recruit import load, archetypes, ageing
    S = load()                         # reliable outfield main-club spells 2016-2025 with age, group, Transfermarkt id
    A = archetypes(S)                  # k-means archetypes within each position group (fitted on 2016-2023 only)
    G = ageing(A["S"])                 # delta-method ageing curves per archetype

Position groups (from the listed starting position + side):
    CB  centre-back       Defender Centre / Left-Centre / Centre-Right
    FB  full-/wing-back   Defender Left / Right, Wing Back
    CM  central midfield  Defensive Midfielder *, Midfielder Centre / Left-Centre / Centre-Right
    W   wide              Midfielder Left / Right, Attacking Midfielder Left / Right
    AM  attacking mid     Attacking Midfielder Centre / Left-Centre / Centre-Right
    ST  striker           Striker *
Archetypes: style features standardised within competition x season x group (how a player plays relative to the
players he is compared with in his own league), then k-means (own implementation, k by Davies-Bouldin, 3-6),
fitted on seasons starting 2016-2023 and frozen. Pace is NOT in the data; "athletic / ball-carrying" archetypes are
identified from dribbles, carries and progressive carries.
Ageing (delta method): consecutive reliable seasons of the same player in the SAME competition (removes league
strength); the change in each metric is averaged by age, weighted by the harmonic mean of the two seasons' minutes,
and cumulated into a curve. Players who leave the reliable data are reported separately (exit rate) because the
delta method only sees survivors.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from panna.methods import assign, davies_bouldin, kmeans
from panna.download import PROCESSED

FIT_YEARS = range(2016, 2024)
STYLE = ["passes_p90", "pass_accuracy", "progressive_passes_p90", "long_balls_p90", "through_balls_p90",
         "key_passes_p90", "crosses_p90", "avg_pass_length_m", "dribbles_p90", "dribbles_won_share", "carries_p90",
         "progressive_carries_p90", "avg_carry_length_m", "shots_p90", "avg_shot_distance_m", "aerials_p90",
         "aerials_won_share", "tackles_p90", "interceptions_p90", "recoveries_p90", "clearances_p90", "fouls_p90",
         "dispossessed_p90", "avg_x"]
NICE = {"passes_p90": "pass volume", "pass_accuracy": "pass accuracy", "progressive_passes_p90": "progressive passes",
        "long_balls_p90": "long balls", "through_balls_p90": "through balls", "key_passes_p90": "key passes",
        "crosses_p90": "crosses", "avg_pass_length_m": "long passing", "dribbles_p90": "dribbles",
        "dribbles_won_share": "dribble success", "carries_p90": "carries", "progressive_carries_p90": "progressive carries",
        "avg_carry_length_m": "long carries", "shots_p90": "shots", "avg_shot_distance_m": "long-range shots",
        "aerials_p90": "aerials", "aerials_won_share": "aerial success", "tackles_p90": "tackles",
        "interceptions_p90": "interceptions", "recoveries_p90": "recoveries", "clearances_p90": "clearances",
        "fouls_p90": "fouls", "dispossessed_p90": "dispossessed", "avg_x": "high position"}
GROUPS = ["CB", "FB", "CM", "W", "AM", "ST"]


def group_of(pos: pd.Series, side: pd.Series) -> pd.Series:
    centre = side.isin(["Centre", "Left/Centre", "Centre/Right"])
    g = np.select([(pos == "Defender") & centre, (pos == "Defender") | (pos == "Wing Back"),
                   (pos == "Defensive Midfielder") | ((pos == "Midfielder") & centre),
                   pos.isin(["Midfielder", "Attacking Midfielder"]) & ~centre,
                   (pos == "Attacking Midfielder") & centre, pos == "Striker"],
                  ["CB", "FB", "CM", "W", "AM", "ST"], "")
    return pd.Series(g, index=pos.index)


def load() -> pd.DataFrame:
    cols = None
    P = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"))
    S = P[P.reliable & P.main_club & P.season_start.between(2016, 2025)].copy()
    S["group"] = group_of(S.listed_position, S.listed_side)
    S = S[S.group != ""]
    mid = np.where(S.calendar_year, pd.to_datetime(S.season_start.astype(str) + "-07-01"),
                   pd.to_datetime((S.season_start + 1).astype(str) + "-01-01"))
    S["season_mid"] = mid
    S["age"] = (S.season_mid - pd.to_datetime(S.dob, errors="coerce")).dt.days / 365.25
    S["xt_p90"] = S.xt_pass_p90 + S.xt_carry_p90
    S["def_actions_p90"] = S.tackles_p90 + S.interceptions_p90 + S.recoveries_p90
    L = pd.read_csv(os.path.join(PROCESSED, "tm_link.csv"))
    S = S.merge(L[["player_id", "tm_id"]], on="player_id", how="left")
    keep = [c for c in S.columns if not c.startswith("tok:")]
    return S[keep].reset_index(drop=True)


def archetypes(S: pd.DataFrame, ks=range(3, 7), seed: int = 0) -> dict:
    """k-means per position group on within-league standardised style; fitted on FIT_YEARS, applied to all."""
    S = S.copy()
    X = S[STYLE].astype(float)
    g = S.groupby(["competition", "season", "group"])
    Z = (X - g[STYLE].transform("mean")) / g[STYLE].transform("std").replace(0, np.nan)
    Z = Z.fillna(0).clip(-4, 4)
    S["archetype"], S["archetype_id"] = "", -1
    info, scans = {}, {}
    for grp in GROUPS:
        m = (S.group == grp).values
        fit = m & S.season_start.isin(FIT_YEARS).values
        Xf = Z.values[fit]
        scan = []
        for k in ks:
            lab, C, _ = kmeans(Xf, k, n_init=10, seed=seed)
            scan.append({"k": k, "davies_bouldin": davies_bouldin(Xf, lab)})
        scan = pd.DataFrame(scan).set_index("k")
        k = int(scan.davies_bouldin.idxmin())
        lab, C, _ = kmeans(Xf, k, n_init=20, seed=seed)
        lab_all = assign(Z.values[m], C)
        names = {}
        for j in range(k):
            top = pd.Series(C[j], index=STYLE).sort_values(ascending=False)
            names[j] = f"{grp}: " + ", ".join(NICE[c] for c in top.index[:3])
        S.loc[m, "archetype_id"] = lab_all
        S.loc[m, "archetype"] = [names[j] for j in lab_all]
        info[grp] = {"k": k, "centroids": pd.DataFrame(C, columns=STYLE), "names": names, "n_fit": int(fit.sum())}
        scans[grp] = scan
    return {"S": S, "Z": Z, "info": info, "scans": scans}


def pairs(S: pd.DataFrame, same_competition: bool = True) -> pd.DataFrame:
    """Consecutive reliable main-club seasons of the same player (about one year apart)."""
    d = S.dropna(subset=["age"]).sort_values(["player_id", "season_mid"])
    nx = d.groupby("player_id").shift(-1)
    gap = (nx.season_mid - d.season_mid).dt.days / 365.25
    ok = gap.between(0.5, 1.5)
    if same_competition:
        ok &= nx.competition == d.competition
    a, b = d[ok], nx[ok]
    return a.assign(**{f"next_{c}": b[c].values for c in
                       ["xt_p90", "def_actions_p90", "progressive_carries_p90", "dribbles_p90", "passes_p90",
                        "pass_accuracy", "lineup_minutes", "event_minutes", "key_passes_p90", "shots_p90",
                        "aerials_p90", "archetype", "team_id"]})


AGE_METRICS = ["lineup_minutes", "xt_p90", "progressive_carries_p90", "dribbles_p90", "def_actions_p90",
               "passes_p90", "key_passes_p90", "aerials_p90"]


def delta_curve(D: pd.DataFrame, metric: str, ages=range(18, 36)) -> pd.Series:
    w = 2 / (1 / D.event_minutes + 1 / D.next_event_minutes)
    d = D[f"next_{metric}"] - D[metric]
    a = np.floor(D.age).astype(int)
    m = pd.DataFrame({"a": a, "d": d * w, "w": w}).groupby("a").sum()
    step = (m.d / m.w).reindex(list(ages))
    return step


def ageing(S: pd.DataFrame, by: str = "group", metrics=AGE_METRICS, n_boot: int = 200, seed: int = 0,
           min_pairs: int = 30) -> dict:
    """Delta-method curves per `by` (group or archetype). Returns per-age steps, cumulative curves (0 at age 24),
    peak age with a bootstrap interval, and the late-career change (mean step from age 29 on)."""
    D = pairs(S)
    rng = np.random.default_rng(seed)
    out = {}
    for key, g in D.groupby(by):
        if len(g) < 200:
            continue
        res = {"n_pairs": len(g), "players": g.player_id.nunique()}
        for met in metrics:
            st = delta_curve(g, met)
            cnt = np.floor(g.age).astype(int).value_counts().reindex(st.index).fillna(0)
            st = st.where(cnt >= min_pairs)
            cur = st.fillna(0).cumsum()
            cur = cur - cur.get(24, 0)
            players = g.player_id.unique()
            peaks, late = [], []
            for _ in range(n_boot):
                pick = rng.choice(players, len(players))
                gb = g.set_index("player_id").loc[pick].reset_index()
                sb = delta_curve(gb, met).where(cnt >= min_pairs)
                cb = sb.fillna(0).cumsum()
                peaks.append(cb.loc[20:33].idxmax())
                late.append(sb.loc[29:].mean())
            res[met] = {"step": st, "curve": cur, "peak": float(cur.loc[20:33].idxmax()),
                        "peak_ci": (float(np.percentile(peaks, 5)), float(np.percentile(peaks, 95))),
                        "late_step": float(st.loc[29:].mean()),
                        "late_ci": (float(np.nanpercentile(late, 2.5)), float(np.nanpercentile(late, 97.5)))}
        out[key] = res
    # exit rate: share of reliable spells with no reliable spell about a year later (any competition)
    d = S.dropna(subset=["age"]).sort_values(["player_id", "season_mid"])
    nx = d.groupby("player_id").shift(-1)
    gap = (nx.season_mid - d.season_mid).dt.days / 365.25
    d = d[d.season_start <= 2024]
    d["exit"] = ~gap.reindex(d.index).between(0.5, 1.5)
    d["a"] = np.floor(d.age).astype(int)
    exits = d.groupby([by, "a"]).exit.agg(["mean", "size"])
    return {"curves": out, "exit": exits, "pairs": D}


# ---------------------------------------------------------------- market value
VALUE_FEATURES = ["age", "log_value", "lineup_minutes", "starts", "matches", "xt_p90", "def_actions_p90",
                  "key_passes_p90", "shots_p90", "goals_p90", "assists_p90", "progressive_carries_p90",
                  "progressive_passes_p90", "dribbles_p90", "aerials_p90", "pass_accuracy", "passes_p90"]
HORIZON_Y = 2


def value_panel(S: pd.DataFrame, anchors=range(2017, 2025)) -> pd.DataFrame:
    """One row per linked player x anchor date (1 July). Profile = his latest reliable main-club season that ended
    before the anchor (and not more than ~1.5 years earlier). value = latest Transfermarkt valuation in the year up
    to the anchor; target = latest valuation in the 180 days up to anchor + 2 years, as log ratio.
    Every target date is <= anchor + 2y, so a model trained on anchors <= 2022 never sees a value after 1 July 2024."""
    from panna.market import tm_values
    V = tm_values()[["tm_id", "date", "market_value_in_eur"]].dropna()
    V = V[V.market_value_in_eur > 0].sort_values("date")
    S = S.dropna(subset=["tm_id", "age"]).copy()
    S["tm_id"] = S.tm_id.astype(int)
    rows = []
    for yr in anchors:
        t0 = pd.Timestamp(f"{yr}-07-01")
        t2 = t0 + pd.DateOffset(years=HORIZON_Y)
        prof = S[(S.last_date < t0) & (S.season_mid > t0 - pd.Timedelta(days=550))]
        prof = prof.sort_values("season_mid").drop_duplicates("player_id", keep="last")
        v0 = V[(V.date <= t0) & (V.date > t0 - pd.Timedelta(days=365))].drop_duplicates("tm_id", keep="last")
        v2 = V[(V.date <= t2) & (V.date > t2 - pd.Timedelta(days=180))].drop_duplicates("tm_id", keep="last")
        d = prof.merge(v0[["tm_id", "market_value_in_eur"]].rename(columns={"market_value_in_eur": "value"}), on="tm_id")
        d = d.merge(v2[["tm_id", "market_value_in_eur"]].rename(columns={"market_value_in_eur": "value_2y"}), on="tm_id", how="left")
        d["anchor"] = yr
        d["age"] = (t0 - pd.to_datetime(d.dob)).dt.days / 365.25
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D["log_value"] = np.log(D.value)
    D["y"] = np.log(D.value_2y / D.value)
    return D


def value_design(D: pd.DataFrame, cats=("group", "archetype", "competition")) -> pd.DataFrame:
    X = D[VALUE_FEATURES].astype(float).copy()
    for c in cats:
        X = X.join(pd.get_dummies(D[c], prefix=c, dtype=float))
    return X


def value_model(D: pd.DataFrame, seed: int = 0) -> dict:
    """Backtest of 2-year value change. Validation: fit anchors 2017-2020, evaluate anchor 2021 (choose model).
    Final test: refit on anchors 2017-2022 (all targets dated <= 1 July 2024), evaluate anchor 2024 (target 2026)."""
    from scipy.stats import spearmanr
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    D = D.dropna(subset=["y"]).copy()
    X = value_design(D)
    age_bin = np.clip(np.floor(D.age), 17, 36)

    def fit_eval(tr, te):
        out, preds = {}, {}
        preds["no change"] = np.zeros(te.sum())
        by_age = D[tr].groupby(age_bin[tr]).y.mean()
        preds["age only"] = age_bin[te].map(by_age).fillna(D[tr].y.mean()).values
        r = Ridge(alpha=1.0).fit(X[tr], D.y[tr]); preds["ridge"] = r.predict(X[te])
        gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                           random_state=seed).fit(X[tr], D.y[tr])
        preds["gradient boosting"] = gb.predict(X[te])
        y = D.y[te].values
        for m, p in preds.items():
            top = p >= np.quantile(p, 0.9)
            out[m] = {"spearman": float(spearmanr(p, y).statistic) if np.std(p) > 0 else np.nan,
                      "mae": float(np.mean(np.abs(p - y))),
                      "top10_actual_growth": float(np.expm1(y[top].mean())) if np.std(p) > 0 else np.nan,
                      "n": int(te.sum())}
        return pd.DataFrame(out).T, preds, gb

    a = D.anchor
    val, _, _ = fit_eval((a <= 2020).values, (a == 2021).values)
    test, preds, gb = fit_eval((a <= 2022).values, (a == 2024).values)
    T = D[(a == 2024).values].assign(**{f"pred_{k}": v for k, v in preds.items()})
    return {"validation": val, "test": test, "test_rows": T, "model": gb, "columns": list(X.columns),
            "mean_change_test": float(np.expm1(D[a == 2024].y.mean()))}


# ---------------------------------------------------------------- team needs, fit and the two lenses
NEED_METRICS = {
    "CB": ["def_actions_p90", "aerials_won_share", "progressive_passes_p90", "pass_accuracy"],
    "FB": ["def_actions_p90", "crosses_p90", "progressive_carries_p90", "xt_p90"],
    "CM": ["def_actions_p90", "progressive_passes_p90", "passes_p90", "xt_p90"],
    "W": ["xt_p90", "key_passes_p90", "dribbles_p90", "goals_p90"],
    "AM": ["xt_p90", "key_passes_p90", "progressive_passes_p90", "goals_p90"],
    "ST": ["goals_p90", "shots_p90", "aerials_won_share", "key_passes_p90"],
}
QUICK_AGES, FUTURE_MAX_AGE = (25, 31), 23


def percentiles(S: pd.DataFrame) -> pd.DataFrame:
    """Percentile of every need metric within competition x season x position group."""
    S = S.copy()
    allm = sorted({m for v in NEED_METRICS.values() for m in v})
    g = S.groupby(["competition", "season", "group"])
    for m in allm:
        S[f"pct_{m}"] = g[m].rank(pct=True)
    return S


def season_at(S: pd.DataFrame, asof: int) -> pd.DataFrame:
    """Each player's latest reliable main-club season that ended before 1 July `asof` (within ~1.5 years)."""
    t0 = pd.Timestamp(f"{asof}-07-01")
    d = S[(S.last_date < t0) & (S.season_mid > t0 - pd.Timedelta(days=550))]
    return d.sort_values("season_mid").drop_duplicates("player_id", keep="last")


def team_needs(S: pd.DataFrame, asof: int) -> pd.DataFrame:
    """For every club: per position group, the minutes-weighted percentile of its players on each need metric
    (within its own league). need = 1 - that; the club's needs are its weakest groups / metrics."""
    t0 = pd.Timestamp(f"{asof}-07-01")
    d = S[(S.last_date < t0) & (S.season_mid > t0 - pd.Timedelta(days=550))]
    last = d.groupby("team_id").season_mid.transform("max")
    d = d[d.season_mid == last]                                   # the club's most recent completed season
    rows = []
    for (team, grp), g in d.groupby(["team_id", "group"]):
        w = g.event_minutes
        r = {"team_id": team, "team_name": g.team_name.iloc[0], "competition": g.competition.iloc[0],
             "season": g.season.iloc[0], "group": grp, "players": len(g)}
        for m in NEED_METRICS[grp]:
            r[m] = float(np.average(g[f"pct_{m}"].fillna(0.5), weights=w))
        r["group_score"] = float(np.mean([r[m] for m in NEED_METRICS[grp]]))
        r["weakest_metrics"] = ", ".join(sorted(NEED_METRICS[grp], key=lambda m: r[m])[:2])
        rows.append(r)
    N = pd.DataFrame(rows)
    N["need_rank"] = N.groupby("team_id").group_score.rank(method="first")
    return N


def league_strength(C: pd.DataFrame) -> pd.Series:
    """Median Transfermarkt value of a league's reliable players at the as-of date (a market proxy for strength).
    C must already carry the as-of `value` column."""
    return C.dropna(subset=["value"]).groupby("competition").value.median()


def values_asof(asof: int) -> pd.DataFrame:
    from panna.market import tm_values
    V = tm_values()[["tm_id", "date", "market_value_in_eur"]].dropna()
    t0 = pd.Timestamp(f"{asof}-07-01")
    V = V[(V.date <= t0) & (V.date > t0 - pd.Timedelta(days=365)) & (V.market_value_in_eur > 0)]
    return V.sort_values("date").drop_duplicates("tm_id", keep="last")[["tm_id", "market_value_in_eur"]].rename(
        columns={"market_value_in_eur": "value"})


def predicted_growth(panel: pd.DataFrame, asof: int, seed: int = 0) -> pd.Series:
    """Gradient-boosting 2-year value growth, fitted only on anchors whose targets are dated <= the as-of date."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    D = panel.copy()
    X = value_design(D)
    tr = (D.anchor <= asof - HORIZON_Y).values & D.y.notna().values
    gb = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                      random_state=seed).fit(X[tr], D.y[tr])
    te = (D.anchor == asof).values
    return pd.Series(np.expm1(gb.predict(X[te])), index=D.player_id[te].values, name="pred_growth_2y")


def candidates(S: pd.DataFrame, needs: pd.DataFrame, team_id, asof: int, panel: pd.DataFrame,
               budget_eur: float | None = None, min_strength_ratio: float = 0.4, n: int = 8,
               league_adjust: bool = True) -> dict:
    """For a club's two weakest position groups: quick-fix and future-value shortlists.
    fit    = mean percentile on the group's two weakest metrics for that club. With league_adjust (default) a
             candidate's per-90 numbers are first translated into the buyer's league with the league coefficients
             (panna.leagues) and ranked against the buyer league's players in that group; metrics without a
             coefficient (xT, crosses, aerial success, pass accuracy, carries) keep the own-league percentile.
    league = candidate leagues whose median player value is >= min_strength_ratio x the buyer league's
    quick fix    : age 25-30, ranked by fit
    future value : age <= 23 and fit >= 0.6, ranked by predicted 2-year value growth"""
    C = season_at(S, asof)
    V = values_asof(asof)
    C = C.merge(V, on="tm_id", how="left")
    strength = league_strength(C)
    N = needs[needs.team_id == team_id].sort_values("need_rank")
    buyer_league = N.competition.iloc[0]
    ok_leagues = strength[strength >= min_strength_ratio * strength[buyer_league]].index
    growth = predicted_growth(panel, asof)
    out = {}
    for _, need in N.head(2).iterrows():
        mets = need.weakest_metrics.split(", ")
        c = C[(C.group == need.group) & (C.team_id != team_id) & C.competition.isin(ok_leagues) & C.age.notna()].copy()
        if budget_eur is not None:
            c = c[c.value.notna() & (c.value <= budget_eur)]
        c["fit_own_league"] = c[[f"pct_{m}" for m in mets]].mean(axis=1)
        c["fit"] = league_adjusted_fit(c, C, mets, buyer_league, need.group) if league_adjust else c.fit_own_league
        c["pred_growth_2y"] = c.player_id.map(growth)
        cols = ["player_name", "team_name", "competition", "age", "archetype", "fit", "fit_own_league", "value",
                "pred_growth_2y"] + mets
        quick = c[c.age.between(*QUICK_AGES)].sort_values("fit", ascending=False).head(n)[cols]
        fut = c[(c.age <= FUTURE_MAX_AGE) & (c.fit >= 0.6)].dropna(subset=["pred_growth_2y"]).sort_values(
            "pred_growth_2y", ascending=False).head(n)[cols]
        out[f"{need.group} ({need.weakest_metrics})"] = {"quick fix": quick, "future value": fut,
                                                       "club percentile": need.group_score}
    return out


def league_adjusted_fit(c: pd.DataFrame, C: pd.DataFrame, mets: list[str], buyer_league: str, group: str) -> pd.Series:
    from panna.leagues import METRICS as LMET
    coef = pd.read_csv(os.path.join(PROCESSED, "league_coefficients.csv"), index_col=0)
    ref = C[(C.competition == buyer_league) & (C.group == group)]
    parts = []
    for m in mets:
        if m in LMET and m in coef.columns and buyer_league in coef.index:
            eps = LMET[m]
            shift = coef.loc[buyer_league, m] - c.competition.map(coef[m])
            t = np.exp(np.log(c[m] + eps) + shift) - eps
            dist = np.sort(ref[m].dropna().values)
            pct = pd.Series(np.searchsorted(dist, t.values, side="right") / max(len(dist), 1), index=c.index)
            parts.append(pct.where(shift.notna(), c[f"pct_{m}"]))
        else:
            parts.append(c[f"pct_{m}"])
    return pd.concat(parts, axis=1).mean(axis=1)


def needs_vs_signings(S: pd.DataFrame, needs: pd.DataFrame) -> dict:
    """Validation of the need detection with real recruitment: for each summer-2025 incoming signing (scraped
    announcements, matched to a player id) whose position group we know, was that group one of the club's two
    weakest groups in 2024/25? Under no relationship the expected share is 2 / (groups the club has)."""
    A = pd.read_csv(os.path.join(PROCESSED, "announcements_2025_summer_matched.csv"))
    A = A.dropna(subset=["player_id"])
    A["player_id"] = A.player_id.astype(str)
    grp = S.sort_values("season_mid").drop_duplicates("player_id", keep="last").set_index("player_id").group
    A["group"] = A.player_id.map(grp)
    A = A.dropna(subset=["group"])
    names = needs.drop_duplicates("team_id").set_index("team_name").team_id
    A["team_id"] = A.team.map(names)
    A = A.dropna(subset=["team_id"])
    N = needs.set_index(["team_id", "group"]).need_rank
    ng = needs.groupby("team_id").size()
    A["need_rank"] = [N.get((t, g), np.nan) for t, g in zip(A.team_id, A.group)]
    A = A.dropna(subset=["need_rank"])
    hit = (A.need_rank <= 2).mean()
    base = (2 / A.team_id.map(ng)).mean()
    from scipy.stats import binomtest
    k = int((A.need_rank <= 2).sum())
    p = binomtest(k, len(A), base, alternative="greater").pvalue
    return {"signings": len(A), "share_in_top2_needs": float(hit), "expected_by_chance": float(base), "p": float(p),
            "rows": A}


# ---------------------------------------------------------------- summaries and the full run
ATHLETIC = ["dribbles_p90", "progressive_carries_p90", "avg_carry_length_m", "carries_p90"]
TECHNICAL = ["passes_p90", "pass_accuracy", "progressive_passes_p90", "long_balls_p90"]


def kinds(A: dict) -> dict:
    """Per group: the archetype with the highest mean centroid z on ball-carrying features = 'athletic', the one
    highest on passing features = 'technical' (if different). Pace itself is not observed."""
    out = {}
    for g, i in A["info"].items():
        C = i["centroids"]
        a, t = int(C[ATHLETIC].mean(1).idxmax()), int(C[TECHNICAL].mean(1).idxmax())
        out[i["names"][a]] = "athletic"
        if t != a:
            out[i["names"][t]] = "technical"
    return out


def late_decline(D: pd.DataFrame, metric: str, lo: float = 29) -> float:
    """Minutes-weighted yearly change from age `lo` on, relative to the same players' type level at 24-27."""
    base = D[(D.age >= 24) & (D.age < 28)][metric].mean()
    h = D[D.age >= lo]
    w = 2 / (1 / h.event_minutes + 1 / h.next_event_minutes)
    return float(((h[f"next_{metric}"] - h[metric]) * w).sum() / w.sum() / base)


def athletic_vs_technical(S: pd.DataFrame, metrics=("xt_p90", "progressive_carries_p90", "def_actions_p90",
                                                      "lineup_minutes"), n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    D = pairs(S)
    rng = np.random.default_rng(seed)
    rows = []
    for grp in GROUPS + ["all"]:
        Dg = D if grp == "all" else D[D.group == grp]
        ga, gt = Dg[Dg.kind == "athletic"], Dg[Dg.kind == "technical"]
        if (ga.age >= 29).sum() < 50 or (gt.age >= 29).sum() < 50:
            continue
        for m in metrics:
            a, t = late_decline(ga, m), late_decline(gt, m)
            ia, it = ga.set_index("player_id"), gt.set_index("player_id")
            ua, ut = ga.player_id.unique(), gt.player_id.unique()
            diffs = [late_decline(ia.loc[rng.choice(ua, len(ua))].reset_index(), m)
                     - late_decline(it.loc[rng.choice(ut, len(ut))].reset_index(), m) for _ in range(n_boot)]
            lo, hi = np.nanpercentile(diffs, [2.5, 97.5])
            rows.append({"group": grp, "metric": m, "athletic": a, "technical": t, "difference": a - t,
                         "ci_low": lo, "ci_high": hi, "pairs_29plus_athletic": int((ga.age >= 29).sum()),
                         "pairs_29plus_technical": int((gt.age >= 29).sum())})
    return pd.DataFrame(rows)


def young_backtest(T: pd.DataFrame, max_age: float = FUTURE_MAX_AGE) -> pd.DataFrame:
    """Future-value lens on the untouched 2024 -> 2026 test: realised value change of the top 10% predicted
    among players <= max_age, by model; and within each age year (so age itself is not the signal)."""
    Y = T[T.age <= max_age].copy()
    rows = []
    for m in ["gradient boosting", "age only"]:
        p = Y[f"pred_{m}"]
        top = p >= p.quantile(0.9)
        rows.append({"ranking": m, "top 10% realised change": np.expm1(Y.y[top].mean()),
                     "other 90% realised change": np.expm1(Y.y[~top].mean()), "n_top": int(top.sum())})
    Y["ab"] = np.floor(Y.age)
    r = Y.groupby("ab")["pred_gradient boosting"].rank(pct=True)
    rows.append({"ranking": "gradient boosting, within each age year", "top 10% realised change": np.expm1(Y.y[r >= 0.9].mean()),
                 "other 90% realised change": np.expm1(Y.y[r < 0.9].mean()), "n_top": int((r >= 0.9).sum())})
    return pd.DataFrame(rows).set_index("ranking").assign(n_players=len(Y))


def run(case_clubs=("Brentford", "Sunderland"), asof: int = 2025, budget_eur: float = 25e6) -> dict:
    import pickle
    import time
    from scipy.stats import spearmanr
    t = time.time()
    S = load()
    A = archetypes(S)
    S = A["S"]
    kd = kinds(A)
    S["kind"] = S.archetype.map(kd).fillna("other")
    out = {"info": A["info"], "scans": A["scans"], "kinds": kd}
    out["ageing_group"] = ageing(S, by="group", n_boot=100)
    out["ageing_kind"] = ageing(S, by="kind", n_boot=100)
    out["athletic_vs_technical"] = athletic_vs_technical(S)
    panel = value_panel(S, anchors=range(2017, 2026))
    V = value_model(panel[panel.anchor <= 2024])
    T = V["test_rows"]
    rng = np.random.default_rng(0)
    y, gb, ag = T.y.values, T["pred_gradient boosting"].values, T["pred_age only"].values
    d = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        d.append(spearmanr(gb[i], y[i]).statistic - spearmanr(ag[i], y[i]).statistic)
    out["value"] = {k: v for k, v in V.items() if k != "model"}
    out["value"]["spearman_gain_vs_age"] = (float(spearmanr(gb, y).statistic - spearmanr(ag, y).statistic),
                                            tuple(np.percentile(d, [2.5, 97.5])))
    out["young_backtest"] = young_backtest(T)
    S = percentiles(S)
    N = team_needs(S, asof)
    out["needs"] = N
    sig = needs_vs_signings(S, N)
    out["needs_vs_signings"] = sig
    out["cases"] = {}
    for club in case_clubs:
        tid = N[N.team_name == club].team_id.iloc[0]
        out["cases"][club] = {"needs": N[N.team_id == tid].sort_values("need_rank"),
                              "shortlists": candidates(S, N, tid, asof, panel, budget_eur=budget_eur)}
    out["counts"] = {"spells": len(S), "players": S.player_id.nunique(), "with_age": int(S.age.notna().sum()),
                     "linked_tm": int(S.tm_id.notna().sum()), "panel_rows": len(panel),
                     "panel_with_target": int(panel.y.notna().sum()), "runtime_s": round(time.time() - t)}
    keep = ["player_id", "player_name", "team_name", "competition", "season", "season_start", "group", "archetype",
            "kind", "age", "tm_id", "event_minutes"]
    S[keep].to_parquet(os.path.join(PROCESSED, "archetypes.parquet"))
    pickle.dump(out, open(os.path.join(PROCESSED, "recruit_results.pkl"), "wb"))
    from panna.download import export
    export(os.path.join(PROCESSED, "archetypes.parquet"), os.path.join(PROCESSED, "recruit_results.pkl"),
           os.path.join(PROCESSED, "tm_link.csv"))
    return out


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 200)
    print(r["counts"])
    print(r["athletic_vs_technical"].round(3).to_string(index=False))
    print(r["value"]["test"].round(3)); print(r["value"]["spearman_gain_vs_age"])
    print(r["young_backtest"].round(3))
    print({k: v for k, v in r["needs_vs_signings"].items() if k != "rows"})
