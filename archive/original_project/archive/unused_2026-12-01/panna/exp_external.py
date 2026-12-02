"""Experiment: pre-match features from an external open dataset (dcaribou/transfermarkt-datasets, CC0).

Source: games.csv.gz / clubs.csv.gz from the project's public R2 mirror
(https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/<table>.csv.gz), downloaded to
~/.cache/pannadata/raw/external/tm/. transfermarkt.com itself is never accessed.

Features (each computed only from games strictly before the match date; the TM history also includes cup and
European games, which helps manager / attendance histories):
  manager : tenure in days and in games of the current manager (NaN when the spell starts at the club's first
            game in the export = left-censored), new-manager flag (<= 5 games), manager's previous career points per
            game (shrunk), and the home - away differences.
  referee : referee's previous home-win / draw rate and goals per game in domestic-league games (shrunk to the
            competition mean, k=30) and number of previous games.
  crowd   : team's mean attendance over its last 3 home games (log), relative to its pre-2020 / long-run max,
            "empty stadium" flags (previous home game < 1000 spectators; share of league games in the previous
            14 days with < 1000 spectators), and the away team's own usual home attendance (club size proxy).
  derby   : same home stadium in the history, or same first city-like word in the club names.

Run: OMP_NUM_THREADS=1 /opt/anaconda3/bin/python3 -m panna.exp_external [--final]
"""
from __future__ import annotations

import os
import re
import sys
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

RAW = os.path.expanduser("~/.cache/pannadata/raw/external/tm")
OUT = os.path.expanduser("~/.cache/pannadata/processed/exp/external_features.parquet")
MIRROR = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/{}.csv.gz"
COMP = {"GB1": "EPL", "ES1": "La_Liga", "IT1": "Serie_A", "L1": "Bundesliga", "FR1": "Ligue_1",
        "NL1": "Eredivisie", "PO1": "Primeira_Liga", "BE1": "Belgian_First_Division", "DK1": "Danish_Superliga",
        "GR1": "Greek_Super_League", "SC1": "Scottish_Premiership", "TR1": "Super_Lig",
        "A1": "Austrian_Bundesliga", "ARG1": "Argentine_Liga_Profesional", "AUS1": "A_League",
        "BRA1": "Brazilian_Serie_A", "C1": "Swiss_Super_League", "MEX1": "Liga_MX", "MLS1": "MLS",
        "NO1": "Eliteserien", "PL1": "Ekstraklasa", "RO1": "Romanian_Liga_I", "SA1": "Saudi_League",
        "SE1": "Allsvenskan", "SER1": "Serbian_Super_Liga", "KR1": "Croatian_HNL", "TS1": "Czech_Liga"}
STOP = {"fc", "cf", "sc", "ac", "afc", "cd", "ca", "club", "de", "fk", "sk", "if", "bk", "united", "city", "the",
        "sv", "vfl", "vfb", "tsg", "rc", "ss", "us", "as", "ud", "cp", "sporting", "real", "atletico", "1", "04",
        "05", "1899", "1846", "1909", "1910", "kv", "krc", "rsc", "royal", "nk", "hnk", "gnk", "ks", "cs", "fcsb",
        "calcio", "football", "futbol", "sport", "sportiva", "associazione", "olympique", "racing", "athletic"}


def download() -> None:
    import urllib.request
    os.makedirs(RAW, exist_ok=True)
    for t in ("games", "clubs", "competitions"):
        p = os.path.join(RAW, f"{t}.csv.gz")
        if not os.path.exists(p):
            req = urllib.request.Request(MIRROR.format(t), headers={"User-Agent": "Mozilla/5.0 (research script)"})
            with urllib.request.urlopen(req) as r, open(p, "wb") as f:
                f.write(r.read())


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(w for w in s.split() if w not in STOP)


def _sim(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def load_games() -> pd.DataFrame:
    g = pd.read_csv(os.path.join(RAW, "games.csv.gz"), low_memory=False)
    g["date"] = pd.to_datetime(g.date)
    g = g.dropna(subset=["home_club_goals", "away_club_goals", "home_club_id", "away_club_id"])
    return g.sort_values(["date", "game_id"]).reset_index(drop=True)


# ------------------------------------------------------------------ join TM league games to our matches
def link(F: pd.DataFrame, g: pd.DataFrame, min_sim: float = 0.5) -> pd.DataFrame:
    """match_id -> game_id, by competition, date +-1 day, exact score, then team-name similarity / learned aliases
    (same logic as panna.odds.match_odds)."""
    T = F[["match_id", "competition", "date", "home_team", "away_team", "hg", "ag"]].copy()
    T["day"] = pd.to_datetime(T.date).dt.tz_localize(None).dt.normalize()
    G = g[g.competition_id.isin(COMP)].assign(competition=lambda d: d.competition_id.map(COMP))
    out = []
    for comp, Gc in G.groupby("competition"):
        Tc = T[T.competition == comp]
        cand = pd.concat([Gc.assign(day=Gc.date + pd.Timedelta(days=s))[
            ["game_id", "day", "home_club_name", "away_club_name", "home_club_goals", "away_club_goals",
             "home_club_id", "away_club_id"]].merge(Tc, on="day") for s in (-1, 0, 1)], ignore_index=True)
        C = cand[(cand.home_club_goals.astype(int) == cand.hg.astype(int))
                 & (cand.away_club_goals.astype(int) == cand.ag.astype(int))].copy()
        if C.empty:
            continue
        C["sim"] = [min(_sim(a, b), _sim(c, d)) for a, b, c, d in
                    zip(C.home_club_name, C.home_team, C.away_club_name, C.away_team)]
        C = C.sort_values("sim", ascending=False)
        got = C[C.sim >= min_sim].drop_duplicates("game_id").drop_duplicates("match_id")
        for _ in range(5):
            pairs = pd.concat([got[["home_team", "home_club_id"]].set_axis(["ours", "tm"], axis=1),
                               got[["away_team", "away_club_id"]].set_axis(["ours", "tm"], axis=1)])
            alias = pairs.groupby("ours").tm.agg(lambda s: s.value_counts().index[0])
            rest = C[~C.match_id.isin(got.match_id) & ~C.game_id.isin(got.game_id)]
            ok = (rest.home_team.map(alias) == rest.home_club_id) | (rest.away_team.map(alias) == rest.away_club_id)
            new = rest[ok].drop_duplicates("game_id").drop_duplicates("match_id")
            if new.empty:
                break
            got = pd.concat([got, new])
        out.append(got[["match_id", "game_id", "sim"]])
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------ per-game pre-match features on the TM side
def _long(g: pd.DataFrame) -> pd.DataFrame:
    """One row per club appearance with points, manager, venue."""
    pts = lambda a, b: np.where(a > b, 3, np.where(a == b, 1, 0))
    h = pd.DataFrame({"game_id": g.game_id, "date": g.date, "club": g.home_club_id, "mgr": g.home_club_manager_name,
                      "home": 1, "pts": pts(g.home_club_goals, g.away_club_goals), "att": g.attendance,
                      "stadium": g.stadium, "league": g.competition_type == "domestic_league"})
    a = pd.DataFrame({"game_id": g.game_id, "date": g.date, "club": g.away_club_id, "mgr": g.away_club_manager_name,
                      "home": 0, "pts": pts(g.away_club_goals, g.home_club_goals), "att": np.nan,
                      "stadium": np.nan, "league": g.competition_type == "domestic_league"})
    L = pd.concat([h, a], ignore_index=True).sort_values(["date", "game_id"]).reset_index(drop=True)
    L["k"] = L.groupby("club").cumcount()
    return L


def manager_feats(L: pd.DataFrame) -> pd.DataFrame:
    L = L.copy()
    L["mgr"] = L.mgr.fillna("?")
    L = L.sort_values(["club", "date", "game_id"])
    new_spell = (L.mgr != L.groupby("club").mgr.shift()).astype(int)
    L["spell"] = new_spell.groupby(L.club).cumsum()
    L["spell_start"] = L.groupby(["club", "spell"]).date.transform("min")
    L["tenure_games"] = L.groupby(["club", "spell"]).cumcount().astype(float)  # games before this one
    L["tenure_days"] = (L.date - L.spell_start).dt.days.astype(float)
    cens = (L.spell == 1) | (L.mgr == "?")
    L.loc[cens, ["tenure_games", "tenure_days"]] = np.nan
    L["new_mgr"] = (L.tenure_games <= 5).astype(float).where(L.tenure_games.notna())
    # manager's career before this game (any club): points per game, shrunk to 1.4 with k=20
    L = L.sort_values(["date", "game_id"])
    grp = L[L.mgr != "?"].groupby("mgr").pts
    L.loc[L.mgr != "?", "mgr_n"] = grp.cumcount().astype(float)
    L.loc[L.mgr != "?", "mgr_ptsum"] = (grp.cumsum() - L.loc[L.mgr != "?", "pts"]).astype(float)
    L["mgr_ppg"] = (L.mgr_ptsum + 20 * 1.4) / (L.mgr_n + 20)
    # points per game under this manager at this club so far vs club's previous 20 games before the spell
    L["spell_ppg"] = (L.groupby(["club", "spell"]).pts.cumsum() - L.pts) / L.tenure_games.replace(0, np.nan)
    return L[["game_id", "club", "home", "tenure_games", "tenure_days", "new_mgr", "mgr_n", "mgr_ppg"]]


def crowd_feats(L: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    H = L[L.home == 1].sort_values(["date", "game_id"]).copy()
    H["att"] = H.att.astype(float)
    gr = H.groupby("club").att
    H["att_last3"] = gr.transform(lambda s: s.shift().rolling(3, min_periods=1).mean())
    H["att_prev"] = gr.shift()
    H["att_max_prior"] = gr.transform(lambda s: s.shift().expanding().max())
    pre = H[H.date < "2020-03-01"].groupby("club").att.median()
    H["att_norm"] = H.club.map(pre).fillna(H.att_max_prior * 0.8)
    H["att_rel"] = H.att_last3 / H.att_norm.replace(0, np.nan)
    H["prev_empty"] = (H.att_prev.fillna(1e9) < 1000).astype(float).where(H.att_prev.notna() | (H.date >= "2020-03-01"))
    # club's usual home crowd as of this date (median of last 19 home games), a club-size proxy usable for both sides
    H["club_att"] = gr.transform(lambda s: s.shift().rolling(19, min_periods=3).median())
    # league-level: share of the league's games in the previous 14 days played with < 1000 spectators (or no figure)
    lg = g[g.competition_type == "domestic_league"][["game_id", "date", "competition_id", "attendance"]].copy()
    lg["is_empty"] = (lg.attendance.fillna(0) < 1000).astype(float)
    lg = lg.sort_values("date")
    share = []
    for c, d in lg.groupby("competition_id"):
        s = d.set_index("date").is_empty.rolling("14D", closed="left").mean()
        share.append(pd.Series(s.values, index=d.game_id.values))
    H["league_empty14"] = H.game_id.map(pd.concat(share))
    return H


def referee_feats(g: pd.DataFrame, k: float = 30) -> pd.DataFrame:
    d = g[g.competition_type == "domestic_league"].sort_values(["date", "game_id"]).copy()
    d["hw"] = (d.home_club_goals > d.away_club_goals).astype(float)
    d["dr"] = (d.home_club_goals == d.away_club_goals).astype(float)
    d["gl"] = (d.home_club_goals + d.away_club_goals).astype(float)
    for c in ("hw", "dr", "gl"):  # competition prior from earlier games (expanding mean)
        d[f"{c}_lg"] = d.groupby("competition_id")[c].transform(lambda s: s.shift().expanding().mean())
    r = d.dropna(subset=["referee"])
    gr = r.groupby("referee")
    n = gr.cumcount().astype(float)
    out = pd.DataFrame({"game_id": r.game_id, "ref_n": n})
    for c in ("hw", "dr", "gl"):
        s = gr[c].cumsum() - r[c]
        out[f"ref_{c}"] = (s + k * r[f"{c}_lg"]) / (n + k) - r[f"{c}_lg"]  # shrunk deviation from league mean
    return out


def derby_pairs(L: pd.DataFrame, g: pd.DataFrame) -> set:
    H = L[(L.home == 1) & L.stadium.notna()]
    main = H.groupby("club").stadium.agg(lambda s: s.value_counts().index[0])
    pairs = set()
    by_st = main.groupby(main).groups
    for st, clubs in by_st.items():
        cl = list(clubs)
        for i in cl:
            for j in cl:
                if i != j:
                    pairs.add((i, j))
    names = pd.concat([g[["home_club_id", "home_club_name"]].set_axis(["id", "n"], axis=1),
                       g[["away_club_id", "away_club_name"]].set_axis(["id", "n"], axis=1)]).dropna().drop_duplicates("id")
    first = {i: (_norm(n).split() or [""])[0] for i, n in zip(names.id, names.n)}
    comp = pd.concat([g[["home_club_id", "competition_id"]].set_axis(["id", "c"], axis=1)]).drop_duplicates()
    for c, d in comp.groupby("c"):
        ids = list(d.id)
        for i in ids:
            for j in ids:
                if i != j and len(first.get(i, "")) > 3 and first.get(i) == first.get(j):
                    pairs.add((i, j))
    return pairs


def build(F: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if F is None:
        from panna.exp_eval import load_base
        F, _ = load_base()
    download()
    g = load_games()
    M = link(F, g)
    L = _long(g)
    MG = manager_feats(L)
    CR = crowd_feats(L, g)
    RF = referee_feats(g)
    G = g.set_index("game_id")
    X = M.set_index("match_id")[["game_id"]].copy()
    X["home_club"] = X.game_id.map(G.home_club_id)
    X["away_club"] = X.game_id.map(G.away_club_id)
    mh = MG[MG.home == 1].set_index("game_id")
    ma = MG[MG.home == 0].set_index("game_id")
    for side, m in (("home", mh), ("away", ma)):
        for c in ("tenure_games", "tenure_days", "new_mgr", "mgr_ppg", "mgr_n"):
            X[f"{side}_{c}"] = X.game_id.map(m[c])
    X["tenure_log_diff"] = np.log1p(X.home_tenure_days) - np.log1p(X.away_tenure_days)
    X["mgr_ppg_diff"] = X.home_mgr_ppg - X.away_mgr_ppg
    cr = CR.set_index("game_id")
    X["home_att_log"] = np.log1p(X.game_id.map(cr.att_last3))
    X["home_att_rel"] = X.game_id.map(cr.att_rel)
    X["home_prev_empty"] = X.game_id.map(cr.prev_empty)
    X["league_empty14"] = X.game_id.map(cr.league_empty14)
    # each club's usual home crowd as of its latest home game before this date (as-of join)
    ca = CR[["date", "club", "club_att"]].dropna().sort_values("date")
    for side in ("home", "away"):
        q = pd.DataFrame({"match_id": X.index, "club": X[f"{side}_club"].values,
                          "date": X.game_id.map(G.date).values}).sort_values("date")
        j = pd.merge_asof(q, ca.rename(columns={"date": "d2"}), left_on="date", right_on="d2", by="club",
                          allow_exact_matches=False)
        X[f"{side}_club_att_log"] = np.log1p(j.set_index("match_id").club_att.reindex(X.index))
    X["club_att_diff"] = X.home_club_att_log - X.away_club_att_log
    rf = RF.set_index("game_id")
    for c in ("ref_n", "ref_hw", "ref_dr", "ref_gl"):
        X[c] = X.game_id.map(rf[c])
    pairs = derby_pairs(L, g)
    X["derby"] = [float((h, a) in pairs) for h, a in zip(X.home_club, X.away_club)]
    X = X.drop(columns=["game_id", "home_club", "away_club"]).astype(float)
    return X, M


GROUPS = {
    "manager": ["home_tenure_games", "away_tenure_games", "home_tenure_days", "away_tenure_days", "home_new_mgr",
                "away_new_mgr", "tenure_log_diff", "home_mgr_ppg", "away_mgr_ppg", "mgr_ppg_diff"],
    "referee": ["ref_n", "ref_hw", "ref_dr", "ref_gl"],
    "crowd": ["home_att_log", "home_att_rel", "home_prev_empty", "league_empty14", "home_club_att_log",
              "away_club_att_log", "club_att_diff"],
    "derby": ["derby"],
}


def coverage(F: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    linked = F.match_id.isin(X.index)
    c = F.assign(linked=linked).groupby("competition").agg(n=("match_id", "size"), linked=("linked", "mean"))
    by = F.assign(linked=linked).pivot_table(index="competition", columns="season_start", values="linked", aggfunc="mean")
    return c.join(by.round(2)).sort_values("linked", ascending=False)


if __name__ == "__main__":
    from panna.exp_eval import load_base, score_features
    F, _ = load_base()
    X, M = build(F)
    print("linked", len(M), "of", len(F), "| sim<0.5 (alias):", int((M.sim < 0.5).sum()))
    pd.set_option("display.width", 250)
    print(coverage(F, X).to_string())
    print(X.describe().T[["count", "mean", "std", "min", "max"]].round(3).to_string())
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    X.to_parquet(OUT)
    if "--final" not in sys.argv:
        for name, cols in GROUPS.items():
            print(name, score_features(X, cols=cols))
        print("all", score_features(X))
    else:
        print("all, final", score_features(X, final=True))
