"""Extra pre-match features for the outcome model: the things the betting market prices and our first model missed.

    python -m panna.match_features      # ~5-10 min -> PROCESSED/match_results_plus.pkl (+ odds comparison)

Feature groups (all known before kick-off; the starting XI is public about an hour before):
  schedule   fixture congestion from every club match in pannadata, cups and continental games included: rest
             days, days until the next match, whether the next/previous match is continental or a domestic cup,
             matches in the last 14 and 30 days, rest difference.
  rotation   strength of today's XI relative to the team's usual XI: number of regulars (top 11 by minutes over
             the previous 10 league matches) who start, XI market value and plus-minus rating minus the team's
             average over the previous 10 matches, starters who already played 60+ minutes in the last 4 days,
             formation counts (defenders, strikers).
  stakes     league table before the match: position, points per game, season progress, and the points gap to
             1st, to the European places and to the relegation line, each divided by the points still available
             (|gap| > 1 means mathematically settled). A "nothing to play for" flag.
  ratings    a second Elo that regresses 20% to the league mean between seasons and starts teams that are new to a
             league (promoted / relegated) at the average level of earlier entrants to that league instead of
             carrying the rating from another division; an xG-based Elo; new-entrant and came-from-above flags.
  form+      exponentially weighted xG (half-life 5 matches), 30-match xG, home-only / away-only form, each
             team's draw rate over its last 20 matches.
  league     the league's home-win and draw rates over earlier seasons.

Models: gradient boosting with the base features + one group at a time (ablation) and with everything, then
hyper-parameters chosen on 2024 and refitted on 2017-2024 for the 2025 test. The odds comparison
(panna.odds) is then re-run with these predictions.
"""
from __future__ import annotations

import os
import pickle
import time
from collections import Counter, defaultdict, deque

import numpy as np
import pandas as pd

from panna.download import PROCESSED, fetch
from panna.matches import FEATURES as BASE, STAGE1, TEST, TRAIN_MAX, VAL, leagues, scores

CONTINENTAL = {"UCL", "UEL", "Conference_League", "CONMEBOL_Libertadores", "CONMEBOL_Sudamericana",
               "AFC_Champions_League_Elite", "CAF_CL", "CAF_Confederation_Cup", "Concacaf_Champions_Cup",
               "Leagues_Cup", "Club_World_Cup", "OFC_Champions_League", "Gulf_Champions_League", "UEFA_Super_Cup",
               "FIFA_Intercontinental_Cup"}
CUP_WORDS = ("Cup", "Pokal", "Copa_del_Rey", "Coupe", "Taca", "Beker", "Kupa", "Cupen", "Pokalen", "Coppa",
             "Cupa", "Supercopa", "Trophee", "Schweizer")
NATIONAL = ("AFCON", "World_Cup", "UEFA_Euro", "Nations_League", "WC_Qualifiers", "Intl_Friendlies", "Copa_America",
            "Gold_Cup", "Asian_Cup", "Gulf_Cup")
ENGLAND_TIER = {"EPL": 1, "Championship": 2, "League_One": 3, "League_Two": 4}


def _sides(F: pd.DataFrame, home: pd.DataFrame, away: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=F.index)
    for c in home.columns:
        out[f"home_{c}"] = home[c].values
        out[f"away_{c}"] = away[c].values
    return out


# ---------------------------------------------------------------- schedule / congestion
def schedule_features(F: pd.DataFrame) -> pd.DataFrame:
    X = pd.read_parquet(fetch("opta_fixtures.parquet", quiet=True))
    X = X[~X.competition.str.contains("|".join(NATIONAL)) & (X.match_status == "Played")].copy()
    X["date"] = pd.to_datetime(X.match_date.str[:10], errors="coerce")
    X = X.dropna(subset=["date"])
    lg = set(leagues())
    X["kind"] = np.where(X.competition.isin(CONTINENTAL), "continental",
                         np.where(X.competition.str.contains("|".join(CUP_WORDS)) & ~X.competition.isin(lg), "cup",
                                  "league"))
    long = pd.concat([X[["match_id", "date", "kind", "home_team_id"]].rename(columns={"home_team_id": "team"}),
                      X[["match_id", "date", "kind", "away_team_id"]].rename(columns={"away_team_id": "team"})])
    long = long.sort_values(["team", "date", "match_id"]).drop_duplicates(["team", "match_id"]).reset_index(drop=True)
    g = long.groupby("team")
    long["rest_days"] = (long.date - g.date.shift(1)).dt.days
    long["next_days"] = (g.date.shift(-1) - long.date).dt.days
    long["next_continental"] = (g.kind.shift(-1) == "continental").astype(float)
    long["next_cup"] = (g.kind.shift(-1) == "cup").astype(float)
    long["prev_continental"] = (g.kind.shift(1) == "continental").astype(float)
    one = pd.Series(1.0, index=long.index)
    for w in (14, 30):  # matches in the previous w days (this match excluded)
        long[f"n{w}"] = (long.assign(one=one).set_index("date").groupby("team").one
                         .rolling(f"{w}D", closed="left").sum().values)
    long["rest_days"] = long.rest_days.clip(upper=30)
    long["next_days"] = long.next_days.clip(upper=30)
    cols = ["rest_days", "next_days", "next_continental", "next_cup", "prev_continental", "n14", "n30"]
    key = long.set_index(["match_id", "team"])[cols]
    key = key[~key.index.duplicated()]
    home = key.reindex(pd.MultiIndex.from_arrays([F.match_id, F.home_team_id]))
    away = key.reindex(pd.MultiIndex.from_arrays([F.match_id, F.away_team_id]))
    out = _sides(F, home, away)
    out["rest_diff"] = out.home_rest_days - out.away_rest_days
    return out


# ---------------------------------------------------------------- rotation
def rotation_features(F: pd.DataFrame, L: pd.DataFrame, n_prev: int = 10) -> pd.DataFrame:
    L = L.merge(F[["match_id", "date"]], on="match_id")
    st = L[L.is_starter]
    xi = st.groupby(["match_id", "team_id"]).player_id.agg(frozenset)
    pos = st.assign(d=st.position.eq("Defender") | st.position.eq("Wing Back"), s=st.position.eq("Striker"))
    form = pos.groupby(["match_id", "team_id"])[["d", "s"]].sum()
    mins = L.groupby(["match_id", "team_id"]).apply(lambda d: dict(zip(d.player_id, d.minutes)), include_groups=False)
    order = (L.drop_duplicates(["match_id", "team_id"])[["match_id", "team_id", "date"]]
             .sort_values(["team_id", "date", "match_id"]))
    hist: dict = defaultdict(deque)
    tot: dict = defaultdict(Counter)
    last: dict = {}
    rows = []
    for m, t, d in zip(order.match_id, order.team_id, order.date):
        s = xi.get((m, t), frozenset())
        q, c = hist[t], tot[t]
        regulars = {p for p, _ in c.most_common(11)} if len(q) >= 3 else set()
        n_reg = len(s & regulars) if regulars else np.nan
        tired = np.nan
        if t in last:
            ld, lm = last[t]
            tired = sum(1 for p in s if lm.get(p, 0) >= 60) if (d - ld).days <= 4 else 0
        rows.append((m, t, n_reg, tired))
        mm = mins.get((m, t), {})
        q.append(mm)
        c.update(mm)
        if len(q) > n_prev:
            c.subtract(q.popleft())
        last[t] = (d, mm)
    R = pd.DataFrame(rows, columns=["match_id", "team_id", "regulars", "tired"]).set_index(["match_id", "team_id"])
    R = R.join(form.rename(columns={"d": "n_def", "s": "n_st"}))
    home = R.reindex(pd.MultiIndex.from_arrays([F.match_id, F.home_team_id]))
    away = R.reindex(pd.MultiIndex.from_arrays([F.match_id, F.away_team_id]))
    out = _sides(F, home, away)
    # XI strength relative to the team's previous 10 matches (rotation shows up as a drop)
    long = pd.concat([pd.DataFrame({"i": F.index, "date": F.date, "team": F.home_team_id, "v": F.home_xi_value,
                                    "r": F.home_xi_rating, "side": "home"}),
                      pd.DataFrame({"i": F.index, "date": F.date, "team": F.away_team_id, "v": F.away_xi_value,
                                    "r": F.away_xi_rating, "side": "away"})]).sort_values(["team", "date", "i"])
    g = long.groupby("team")
    for c in ("v", "r"):
        long[f"{c}_usual"] = g[c].transform(lambda s: s.shift(1).rolling(n_prev, min_periods=3).mean())
    long["value_vs_usual"] = long.v - long.v_usual
    long["rating_vs_usual"] = long.r - long.r_usual
    for side in ("home", "away"):
        x = long[long.side == side].set_index("i").reindex(F.index)
        out[f"{side}_value_vs_usual"] = x.value_vs_usual.values
        out[f"{side}_rating_vs_usual"] = x.rating_vs_usual.values
    out["value_vs_usual_diff"] = out.home_value_vs_usual - out.away_value_vs_usual
    return out


# ---------------------------------------------------------------- stakes (league table before the match)
def table_features(F: pd.DataFrame) -> pd.DataFrame:
    cols = ["pos_frac", "ppg", "progress", "gap_top", "gap_euro", "gap_drop", "dead"]
    res = {c: np.full((len(F), 2), np.nan) for c in cols}
    for (comp, season), G in F.groupby(["competition", "season"]):
        teams = pd.unique(pd.concat([G.home_team_id, G.away_team_id]))
        n = len(teams)
        games = pd.concat([G.home_team_id, G.away_team_id]).value_counts()
        season_len = float(games.median())
        drop_rank = n - 3 if n >= 18 else n - 2           # first relegation place (0-based), approx.
        euro_rank = min(3, n - 1)                         # 4th place
        pts = dict.fromkeys(teams, 0.0)
        gd = dict.fromkeys(teams, 0.0)
        gp = dict.fromkeys(teams, 0)
        for day, D in G.groupby("date", sort=True):
            table = sorted(teams, key=lambda t: (-pts[t], -gd[t]))
            rank = {t: i for i, t in enumerate(table)}
            p_sorted = [pts[t] for t in table]
            for i, h, a in zip(D.index, D.home_team_id, D.away_team_id):
                j = F.index.get_loc(i)
                for k, t in enumerate((h, a)):
                    rem = max(season_len - gp[t], 0)
                    avail = 3 * rem + 3
                    res["pos_frac"][j, k] = rank[t] / max(n - 1, 1)
                    res["ppg"][j, k] = pts[t] / gp[t] if gp[t] else np.nan
                    res["progress"][j, k] = gp[t] / season_len
                    gt = (p_sorted[0] - pts[t]) / avail
                    ge = (pts[t] - p_sorted[euro_rank]) / avail
                    gdr = (pts[t] - p_sorted[drop_rank]) / avail
                    res["gap_top"][j, k], res["gap_euro"][j, k], res["gap_drop"][j, k] = gt, ge, gdr
                    res["dead"][j, k] = float(gp[t] / season_len > 0.6 and gt > 1 and abs(ge) > 1 and gdr > 1)
            for h, a, hg, ag in zip(D.home_team_id, D.away_team_id, D.hg, D.ag):
                ph, pa = (3, 0) if hg > ag else ((1, 1) if hg == ag else (0, 3))
                pts[h] += ph; pts[a] += pa
                gd[h] += hg - ag; gd[a] += ag - hg
                gp[h] += 1; gp[a] += 1
    out = pd.DataFrame(index=F.index)
    for c in cols:
        out[f"home_{c}"], out[f"away_{c}"] = res[c][:, 0], res[c][:, 1]
    out["both_dead"] = out.home_dead * out.away_dead
    return out


# ---------------------------------------------------------------- ratings
def elo_v2(F: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0, regress: float = 0.2) -> pd.DataFrame:
    """Elo with (1) 20% regression to the league mean at each team's first match of a season and (2) teams new to
    a league starting at the mean end-of-season rating of earlier entrants to that league (split by 'came from a
    higher English tier' vs other). Also an xG Elo (result replaced by the xG share). One pass in date order."""
    R, Rx = {}, {}
    comp_of, season_of = {}, {}
    entrant_end = defaultdict(dict)          # (comp, season, from_above) -> {team: rating after latest match}
    he, ae, hx, ax = (np.empty(len(F)) for _ in range(4))
    new_h, new_a, above_h, above_a = (np.zeros(len(F)) for _ in range(4))
    comp_ratings = defaultdict(dict)         # comp -> {team: rating} (latest)
    entrant_key = {}                         # team -> its entrant_end key for the current comp-season
    first_season = F.groupby("competition").season_start.min().to_dict()

    def prior(comp, season, above):
        vals = [r for (c, s, a), d in entrant_end.items() if c == comp and s < season and a == above
                for r in d.values()]
        if len(vals) >= 3:
            return float(np.mean(vals))
        cur = list(comp_ratings[comp].values())
        return float(np.mean(cur)) - (0 if above else 50) if cur else 1500.0

    for i, (h, a, hg, ag, xh, xa, comp, season) in enumerate(zip(
            F.home_team_id.values, F.away_team_id.values, F.hg.values, F.ag.values, F.home_xg.values,
            F.away_xg.values, F.competition.values, F.season_start.values)):
        for j, t in enumerate((h, a)):
            if comp_of.get(t) != comp or season_of.get(t) != season:          # first match in this comp-season
                prev = comp_of.get(t)
                if prev is not None and prev == comp:                          # same league, new season
                    mean = np.mean(list(comp_ratings[comp].values()))
                    R[t] = R[t] + regress * (mean - R[t])
                    Rx[t] = Rx.get(t, 1500.0) + regress * (mean - Rx.get(t, 1500.0))
                elif season == first_season[comp]:                             # league's first season in data
                    R[t] = Rx[t] = 1500.0
                    entrant_key.pop(t, None)
                else:                                                          # new to this league
                    above = float(prev in ENGLAND_TIER and comp in ENGLAND_TIER
                                  and ENGLAND_TIER[prev] < ENGLAND_TIER[comp])
                    R[t] = Rx[t] = prior(comp, season, above)
                    (new_h if j == 0 else new_a)[i] = 1
                    (above_h if j == 0 else above_a)[i] = above
                    entrant_end[(comp, season, above)][t] = R[t]
                    entrant_key[t] = (comp, season, above)
                if prev is not None and prev == comp:
                    entrant_key.pop(t, None)
                comp_of[t], season_of[t] = comp, season
        rh, ra = R[h], R[a]
        he[i], ae[i], hx[i], ax[i] = rh, ra, Rx[h], Rx[a]
        exp_h = 1 / (1 + 10 ** ((ra - rh - home_adv) / 400))
        s = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        gmult = np.log1p(abs(hg - ag)) + 1
        R[h], R[a] = rh + k * gmult * (s - exp_h), ra - k * gmult * (s - exp_h)
        if not (np.isnan(xh) or np.isnan(xa)):
            ex = 1 / (1 + 10 ** ((Rx[a] - Rx[h] - home_adv) / 400))
            sx = 1 / (1 + np.exp(-1.5 * (xh - xa)))
            Rx[h], Rx[a] = Rx[h] + k * (sx - ex), Rx[a] - k * (sx - ex)
        comp_ratings[comp][h], comp_ratings[comp][a] = R[h], R[a]
        for t in (h, a):
            if t in entrant_key:
                entrant_end[entrant_key[t]][t] = R[t]
    return pd.DataFrame({"elo2_diff": he - ae, "xelo_diff": hx - ax, "home_new": new_h, "away_new": new_a,
                         "home_from_above": above_h, "away_from_above": above_a}, index=F.index)


def _carry_flags(F: pd.DataFrame, E: pd.DataFrame) -> pd.DataFrame:
    """The new-entrant flags are set only on a team's first match; carry them through the season."""
    out = E.copy()
    for side in ("home", "away"):
        for c in ("new", "from_above"):
            flag = pd.Series(E[f"{side}_{c}"].values, index=F.index)
            key = F.competition + "|" + F.season + "|" + F[f"{side}_team_id"]
            first = flag.groupby(key).transform("max")
            out[f"{side}_{c}"] = first.values
    # the same team may be home in its first match and away later: combine both sides
    long = pd.concat([pd.DataFrame({"k": F.competition + "|" + F.season + "|" + F.home_team_id,
                                    "n": E.home_new, "a": E.home_from_above}),
                      pd.DataFrame({"k": F.competition + "|" + F.season + "|" + F.away_team_id,
                                    "n": E.away_new, "a": E.away_from_above})]).groupby("k").max()
    for side in ("home", "away"):
        k = F.competition + "|" + F.season + "|" + F[f"{side}_team_id"]
        out[f"{side}_new"] = k.map(long.n).values
        out[f"{side}_from_above"] = k.map(long.a).values
    return out


# ---------------------------------------------------------------- extra form and league context
def form_plus(F: pd.DataFrame) -> pd.DataFrame:
    long = pd.concat([
        pd.DataFrame({"i": F.index, "date": F.date, "team": F.home_team_id, "xf": F.home_xg, "xa": F.away_xg,
                      "draw": (F.result == "D").astype(float), "home": 1}),
        pd.DataFrame({"i": F.index, "date": F.date, "team": F.away_team_id, "xf": F.away_xg, "xa": F.home_xg,
                      "draw": (F.result == "D").astype(float), "home": 0})]).sort_values(["team", "date", "i"])
    g = long.groupby("team")
    for c in ("xf", "xa"):
        long[f"ew_{c}"] = g[c].transform(lambda s: s.shift(1).ewm(halflife=5, min_periods=3).mean())
        long[f"l30_{c}"] = g[c].transform(lambda s: s.shift(1).rolling(30, min_periods=10).mean())
        long[f"venue_{c}"] = long.groupby(["team", "home"])[c].transform(
            lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    long["draw_rate"] = g.draw.transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    cols = ["ew_xf", "ew_xa", "l30_xf", "l30_xa", "venue_xf", "venue_xa", "draw_rate"]
    out = pd.DataFrame(index=F.index)
    for side, h in (("home", 1), ("away", 0)):
        x = long[long.home == h].set_index("i").reindex(F.index)
        for c in cols:
            out[f"{side}_{c}"] = x[c].values
    out["ew_xg_diff"] = (out.home_ew_xf - out.home_ew_xa) - (out.away_ew_xf - out.away_ew_xa)
    # league context: home-win and draw rates over earlier seasons of the same league
    s = F.groupby(["competition", "season_start"]).result.agg(
        hw=lambda r: (r == "H").mean(), dr=lambda r: (r == "D").mean()).reset_index()
    s = s.sort_values(["competition", "season_start"])
    for c in ("hw", "dr"):
        s[f"league_{c}"] = s.groupby("competition")[c].transform(lambda v: v.shift(1).expanding().mean())
    m = F[["competition", "season_start"]].merge(s, on=["competition", "season_start"], how="left")
    out["league_home_win"] = m.league_hw.values
    out["league_draw"] = m.league_dr.values
    return out


# ---------------------------------------------------------------- models
GROUPS = {}


def build() -> tuple[pd.DataFrame, dict]:
    r = pickle.load(open(os.path.join(PROCESSED, "match_results.pkl"), "rb"))
    F = r["matches"].copy()
    F["date"] = pd.to_datetime(F.date)
    _, _, L, _ = pickle.load(open(STAGE1, "rb"))
    t0 = time.time()
    parts = {}
    parts["schedule"] = schedule_features(F); print(f"  schedule {time.time()-t0:.0f}s", flush=True)
    parts["rotation"] = rotation_features(F, L); print(f"  rotation {time.time()-t0:.0f}s", flush=True)
    parts["stakes"] = table_features(F); print(f"  stakes {time.time()-t0:.0f}s", flush=True)
    E = elo_v2(F)
    parts["ratings"] = _carry_flags(F, E); print(f"  ratings {time.time()-t0:.0f}s", flush=True)
    fp = form_plus(F)
    parts["league"] = fp[["league_home_win", "league_draw"]]
    parts["form+"] = fp.drop(columns=["league_home_win", "league_draw"]); print(f"  form {time.time()-t0:.0f}s")
    for k, P in parts.items():
        GROUPS[k] = list(P.columns)
        F = F.join(P)
    return F, r


def _gb(**kw):
    from sklearn.ensemble import HistGradientBoostingClassifier
    base = dict(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=1.0, random_state=0)
    base.update(kw)
    return HistGradientBoostingClassifier(**base)


def models(F: pd.DataFrame, r: dict) -> dict:
    y = F.result.map({"H": 0, "D": 1, "A": 2}).values
    tr = F.season_start.between(2017, TRAIN_MAX).values & F.home_r_xf.notna().values
    va = (F.season_start == VAL).values
    te = (F.season_start == TEST).values
    trva = tr | va
    assert np.array_equal(np.where(te)[0], r["outcome"]["test_index"]), "test rows changed"
    X = F.astype({c: float for c in F.columns if F[c].dtype == bool})
    res, preds = {}, {}

    def fit(name, cols, **kw):
        m = _gb(**kw).fit(X.loc[tr, cols], y[tr])
        Pv = m.predict_proba(X.loc[va, cols])
        mf = _gb(**kw).fit(X.loc[trva, cols], y[trva])
        Pt = mf.predict_proba(X.loc[te, cols])
        res[name] = {"validation": scores(y[va], Pv), "test": scores(y[te], Pt), "n_features": len(cols)}
        preds[name] = Pt
        print(f"  {name:45s} val {res[name]['validation']['log_loss']:.4f}  test {res[name]['test']['log_loss']:.4f}",
              flush=True)
        return mf

    fit("base (Elo + form + lineup)", BASE)
    for g, cols in GROUPS.items():
        fit(f"base + {g}", BASE + cols)
    ALL = BASE + [c for cols in GROUPS.values() for c in cols]
    # small hyper-parameter search on the 2024 validation season (the test season is not looked at)
    grid = [dict(), dict(learning_rate=0.02, max_iter=600), dict(max_leaf_nodes=31, min_samples_leaf=100),
            dict(learning_rate=0.03, max_iter=500, max_leaf_nodes=15, l2_regularization=5.0, min_samples_leaf=200)]
    best, best_ll = None, np.inf
    for kw in grid:
        m = _gb(**kw).fit(X.loc[tr, ALL], y[tr])
        ll = scores(y[va], m.predict_proba(X.loc[va, ALL]))["log_loss"]
        print(f"    grid {kw} -> val {ll:.4f}", flush=True)
        if ll < best_ll:
            best, best_ll = kw, ll
    final = fit("all features", ALL, **best)
    # permutation importance by group on the test season (how much log loss rises when a group is shuffled)
    rng = np.random.default_rng(0)
    Xt = X.loc[te, ALL].copy()
    base_ll = scores(y[te], final.predict_proba(Xt))["log_loss"]
    imp = {}
    for g, cols in {"base": BASE, **GROUPS}.items():
        Xp = Xt.copy()
        perm = rng.permutation(len(Xp))
        Xp[cols] = Xp[cols].values[perm]
        imp[g] = scores(y[te], final.predict_proba(Xp))["log_loss"] - base_ll
    old = r["outcome"]
    all_preds = {**old["test_preds"], **preds}
    return {"table": res, "test_preds": all_preds, "y_test": y[te], "test_index": np.where(te)[0],
            "best_params": best, "group_importance": pd.Series(imp).sort_values(ascending=False),
            "groups": GROUPS, "features": ALL}


def run() -> dict:
    t0 = time.time()
    F, r = build()
    out = models(F, r)
    keep = ["match_id", "competition", "season", "season_start", "date", "home_team", "away_team", "home_team_id",
            "away_team_id", "hg", "ag", "result"] + out["features"]
    res = {"matches": F[list(dict.fromkeys(keep))], "outcome": out, "runtime_s": round(time.time() - t0)}
    pickle.dump(res, open(os.path.join(PROCESSED, "match_results_plus.pkl"), "wb"))
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    res = run()
    o = res["outcome"]
    print(pd.DataFrame({k: v["test"] for k, v in o["table"].items()}).T.round(4))
    print(o["group_importance"].round(4))
    from panna import odds
    k = odds.run(results_file="match_results_plus.pkl", out_name="odds_results_plus", model_key="all features")
    print(k["table"].round(4))
    print({m: tuple(round(float(x), 4) for x in v) for m, v in k["vs_market"].items()})
    print(k["stack"])
    print(k["disagreement_bins"].round(3))
    print(k["betting"].round(3))
