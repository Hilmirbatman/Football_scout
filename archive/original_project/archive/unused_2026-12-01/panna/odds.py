"""Benchmark the match-outcome models against bookmaker closing odds, and rate how much each prediction disagrees
with the market.

Odds source: football-data.co.uk CSVs. Their robots.txt blocks AI agents, so the files are downloaded by hand and
placed in ODDS_DIR (any file names; league is read from the file name or from its Div/Country column):
  - main leagues, season 2025/26:  https://www.football-data.co.uk/mmz4281/2526/data.zip  (unzip into ODDS_DIR)
  - extra leagues (one CSV per country, all seasons): https://www.football-data.co.uk/new/ARG.csv, AUT, BRA, DNK,
    FIN, IRL, MEX, NOR, POL, ROU, SWE, SWZ, USA

What it does
1. Reads every CSV, takes closing odds (Pinnacle if present, else market average, else Bet365) and removes the
   bookmaker margin by normalising 1/odds (proportional method) -> market probabilities.
2. Matches each odds row to our test match: same league, kick-off date within ±1 day, same final score; ties broken
   by team-name similarity (difflib on normalised names). Rows with weak name similarity are dropped.
3. On the matched test matches: log loss / RPS / accuracy of every model vs the market, paired bootstrap.
4. "Beyond the odds": a multinomial logistic stack of log market probs (+ log model probs), 10-fold CV over the
   test set. If adding the model lowers CV log loss, the model knows something the closing line doesn't.
5. Disagreement rating per match: Jensen–Shannon divergence between model and market distributions, plus the
   largest per-outcome probability gap. Binned into deciles: in each bin, who was closer, model or market?
6. Flat-stake betting check at fixed (not tuned) edge thresholds, using the real closing odds incl. margin. ROI with
   bootstrap CI. This is a sanity check, not a strategy.

Run:  python -m panna.odds
"""
from __future__ import annotations

import glob
import os
import pickle
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

from panna.download import CACHE, PROCESSED

ODDS_DIR = os.path.join(CACHE, "raw", "odds")
MODEL_KEY = "gradient boosting: + lineup (ratings, values)"

FD_CODES = {  # football-data.co.uk division code / country file -> our competition name
    "E0": "EPL", "E1": "Championship", "E2": "League_One", "E3": "League_Two", "SC0": "Scottish_Premiership",
    "D1": "Bundesliga", "I1": "Serie_A", "SP1": "La_Liga", "F1": "Ligue_1", "N1": "Eredivisie",
    "B1": "Belgian_First_Division", "P1": "Primeira_Liga", "T1": "Super_Lig", "G1": "Greek_Super_League",
    "ARG": "Argentine_Liga_Profesional", "AUT": "Austrian_Bundesliga", "BRA": "Brazilian_Serie_A",
    "DNK": "Danish_Superliga", "FIN": "Veikkausliiga", "IRL": "Irish_Premier", "MEX": "Liga_MX",
    "NOR": "Eliteserien", "POL": "Ekstraklasa", "ROU": "Romanian_Liga_I", "SWE": "Allsvenskan",
    "SWZ": "Swiss_Super_League", "USA": "MLS",
}
# closing-odds column triples in order of preference (Pinnacle is the sharpest book)
ODDS_SETS = [("pinnacle", "PSCH", "PSCD", "PSCA"), ("market average", "AvgCH", "AvgCD", "AvgCA"),
             ("bet365", "B365CH", "B365CD", "B365CA"), ("pinnacle (pre-closing)", "PSH", "PSD", "PSA"),
             ("market average (pre-closing)", "AvgH", "AvgD", "AvgA")]
OU_SETS = [("PC>2.5", "PC<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("B365C>2.5", "B365C<2.5"), ("P>2.5", "P<2.5"),
           ("Avg>2.5", "Avg<2.5")]
STOP = {"fc", "cf", "sc", "ac", "afc", "cd", "ca", "club", "de", "fk", "sk", "if", "bk", "united", "city", "the",
        "sv", "vfl", "vfb", "tsg", "rc", "ss", "us", "as", "ud", "cp", "sporting", "real", "atletico", "1", "04",
        "05", "1899", "1846", "1909", "1910", "kv", "krc", "rsc", "royal", "nk", "hnk", "gnk", "ks", "cs", "fcsb"}


# ---------------------------------------------------------------- 1. read odds
def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(w for w in s.split() if w not in STOP)


def _league_of(path: str, df: pd.DataFrame) -> pd.Series:
    if "Div" in df.columns:
        return df.Div.map(FD_CODES)
    stem = os.path.splitext(os.path.basename(path))[0].upper()
    return pd.Series(FD_CODES.get(stem), index=df.index)


def read_odds(odds_dir: str = ODDS_DIR) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(os.path.join(odds_dir, "**", "*.csv"), recursive=True)):
        try:
            try:
                d = pd.read_csv(p, encoding="utf-8-sig", on_bad_lines="skip")
            except UnicodeDecodeError:
                d = pd.read_csv(p, encoding="latin-1", on_bad_lines="skip")
        except Exception as e:  # noqa: BLE001 - skip unreadable files, report them
            print(f"  skip {p}: {e}")
            continue
        d.columns = [str(c).strip().lstrip("﻿").lstrip("ï»¿") for c in d.columns]
        d = d.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam", "HG": "FTHG", "AG": "FTAG"})
        if not {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"} <= set(d.columns):
            continue
        d["competition"] = _league_of(p, d)
        d["date"] = pd.to_datetime(d.Date, dayfirst=True, errors="coerce")
        d["odds_source"] = None
        for c in ("oH", "oD", "oA"):
            d[c] = np.nan
        for name, h, dr, a in ODDS_SETS:  # first available, row by row
            if {h, dr, a} <= set(d.columns):
                for c in (h, dr, a):
                    d[c] = pd.to_numeric(d[c], errors="coerce")
                take = d.oH.isna() & d[[h, dr, a]].notna().all(axis=1) & (d[[h, dr, a]] > 1).all(axis=1)
                d.loc[take, ["oH", "oD", "oA"]] = d.loc[take, [h, dr, a]].values
                d.loc[take, "odds_source"] = name
        d["oO"], d["oU"] = np.nan, np.nan                 # over / under 2.5 goals, closing first
        for o, u in OU_SETS:
            if {o, u} <= set(d.columns):
                d[o], d[u] = pd.to_numeric(d[o], errors="coerce"), pd.to_numeric(d[u], errors="coerce")
                take = d.oO.isna() & (d[o] > 1) & (d[u] > 1)
                d.loc[take, ["oO", "oU"]] = d.loc[take, [o, u]].values
        d["file"] = os.path.basename(p)
        rows.append(d[["competition", "date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "oH", "oD", "oA",
                       "odds_source", "oO", "oU", "file"]])
    if not rows:
        raise FileNotFoundError(f"no odds CSVs found in {odds_dir}; see the module docstring for download links")
    O = pd.concat(rows, ignore_index=True).dropna(subset=["competition", "date", "oH", "FTHG", "FTAG"])
    O = O.drop_duplicates(["competition", "date", "HomeTeam", "AwayTeam"])
    inv = 1 / O[["oH", "oD", "oA"]].values
    O["overround"] = inv.sum(axis=1)
    O[["pH", "pD", "pA"]] = inv / inv.sum(axis=1, keepdims=True)
    O["pO"] = (1 / O.oO) / (1 / O.oO + 1 / O.oU)
    return O


# ---------------------------------------------------------------- 2. match to our fixtures
def _sim(a: str, b: str) -> float:
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def match_odds(T: pd.DataFrame, O: pd.DataFrame, min_sim: float = 0.45) -> pd.DataFrame:
    """T: our matches (index kept) with competition, date, home_team, away_team, hg, ag. Returns T's index -> odds."""
    T = T.assign(day=T.date.dt.normalize())
    out = []
    for comp, Oc in O.groupby("competition"):
        Tc = T[T.competition == comp]
        if Tc.empty:
            continue
        cand = []
        for shift in (-1, 0, 1):
            k = Oc.assign(day=Oc.date + pd.Timedelta(days=shift))
            cand.append(k.reset_index().merge(Tc.reset_index(), on="day", suffixes=("_o", "")))
        C = pd.concat(cand, ignore_index=True)
        C = C[(C.FTHG.astype(int) == C.hg.astype(int)) & (C.FTAG.astype(int) == C.ag.astype(int))]
        if C.empty:
            continue
        C["sim"] = [min(_sim(a, b), _sim(c, d)) for a, b, c, d in
                    zip(C.HomeTeam, C.home_team, C.AwayTeam, C.away_team)]
        C = C.sort_values("sim", ascending=False)
        # pass 1: both names similar
        got = C[C.sim >= min_sim].drop_duplicates("index_o").drop_duplicates("index")
        # pass 2+: learn aliases (our name -> odds name) from accepted matches by majority vote; then accept a
        # candidate (same league, date ±1, same score) when at least one side is a known alias. Repeat until stable.
        for _ in range(5):
            pairs = pd.concat([got[["home_team", "HomeTeam"]].set_axis(["ours", "theirs"], axis=1),
                               got[["away_team", "AwayTeam"]].set_axis(["ours", "theirs"], axis=1)])
            alias = pairs.groupby("ours").theirs.agg(lambda s: s.value_counts().index[0])
            rest = C[~C["index"].isin(got["index"]) & ~C.index_o.isin(got.index_o)]
            ok = (rest.home_team.map(alias) == rest.HomeTeam) | (rest.away_team.map(alias) == rest.AwayTeam)
            new = rest[ok].drop_duplicates("index_o").drop_duplicates("index")
            if new.empty:
                break
            got = pd.concat([got, new.assign(sim=new.sim.clip(upper=min_sim - 1e-9) * 0 - 1)])  # sim -1 = alias
        out.append(got)
    if not out:
        return pd.DataFrame()
    M = pd.concat(out).set_index("index")
    return M[["HomeTeam", "AwayTeam", "oH", "oD", "oA", "pH", "pD", "pA", "overround", "odds_source", "sim", "oO", "oU", "pO"]]


# ---------------------------------------------------------------- 3. scores
def _scores(P: np.ndarray, y: np.ndarray) -> dict:
    P = np.clip(P, 1e-12, 1)
    ll = -np.log(P[np.arange(len(y)), y])
    cum = np.cumsum(P, axis=1)[:, :2]
    obs = np.cumsum(np.eye(3)[y], axis=1)[:, :2]
    rps = ((cum - obs) ** 2).sum(axis=1) / 2
    return {"log_loss": ll.mean(), "rps": rps.mean(), "accuracy": (P.argmax(1) == y).mean(), "n": len(y)}


def _boot_diff(a: np.ndarray, b: np.ndarray, B: int = 2000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(axis=1)
    return d.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def _ll_vec(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))


# ---------------------------------------------------------------- 4. beyond the odds (stacking)
def stack_cv(book: np.ndarray, model: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int = 10) -> dict:
    """Out-of-fold log loss of (a) market recalibrated and (b) market + model, multinomial logistic on log probs.
    Folds are split by match date (groups = week number) so near-duplicate rounds don't leak."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    Xb = np.log(np.clip(book, 1e-6, 1))
    Xm = np.log(np.clip(model, 1e-6, 1))
    oof = {"market (recalibrated)": np.zeros_like(book), "market + model": np.zeros_like(book)}
    for tr, te in GroupKFold(n_splits=k).split(Xb, y, groups):
        for name, X in (("market (recalibrated)", Xb), ("market + model", np.hstack([Xb, Xm]))):
            m = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
            oof[name][te] = m.predict_proba(X[te])
    res = {name: _scores(P, y) for name, P in oof.items()}
    res["gain (market+model − market)"] = _boot_diff(_ll_vec(oof["market + model"], y),
                                                      _ll_vec(oof["market (recalibrated)"], y))
    return res


# ---------------------------------------------------------------- 5. disagreement rating
def _js(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    P, Q = np.clip(P, 1e-12, 1), np.clip(Q, 1e-12, 1)
    M = (P + Q) / 2
    return 0.5 * (P * np.log(P / M)).sum(1) + 0.5 * (Q * np.log(Q / M)).sum(1)


def disagreement(D: pd.DataFrame, model: np.ndarray, book: np.ndarray, y: np.ndarray, bins: int = 10) -> tuple:
    D = D.copy()
    D[["mH", "mD", "mA"]] = model
    D["js"] = _js(model, book)
    gap = model - book
    D["max_gap"] = np.abs(gap).max(axis=1)
    D["model_lean"] = np.array(["H", "D", "A"])[np.argmax(gap, axis=1)]  # outcome model likes more than market
    D["model_ll"] = _ll_vec(model, y)
    D["market_ll"] = _ll_vec(book, y)
    D["bin"] = pd.qcut(D.js.rank(method="first"), bins, labels=False) + 1
    tab = D.groupby("bin").agg(n=("js", "size"), js_mean=("js", "mean"), max_gap=("max_gap", "mean"),
                               model_log_loss=("model_ll", "mean"), market_log_loss=("market_ll", "mean"))
    tab["model − market"] = tab.model_log_loss - tab.market_log_loss
    # calibration of the disagreement itself: on the outcome the model leans towards, how often did it happen?
    lean = np.argmax(gap, axis=1)
    D["lean_model_p"] = model[np.arange(len(y)), lean]
    D["lean_market_p"] = book[np.arange(len(y)), lean]
    D["lean_happened"] = (lean == y).astype(int)
    cal = D.groupby("bin").agg(model_says=("lean_model_p", "mean"), market_says=("lean_market_p", "mean"),
                               happened=("lean_happened", "mean"))
    return D, tab.join(cal)


# ---------------------------------------------------------------- 6. flat-stake betting check
def betting(D: pd.DataFrame, model: np.ndarray, y: np.ndarray, thresholds=(0.0, 0.05, 0.10, 0.20),
            B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Bet 1 unit on the single outcome with the largest expected value model_p * odds − 1, when it exceeds the
    threshold. Real closing odds (with margin). Thresholds are fixed in advance, not tuned."""
    odds = D[["oH", "oD", "oA"]].values
    ev = model * odds - 1
    pick = ev.argmax(axis=1)
    best = ev[np.arange(len(y)), pick]
    profit = np.where(pick == y, odds[np.arange(len(y)), pick] - 1, -1.0)
    rng = np.random.default_rng(seed)
    rows = []
    for t in thresholds:
        sel = best > t
        p = profit[sel]
        if len(p) == 0:
            continue
        bs = p[rng.integers(0, len(p), (B, len(p)))].mean(axis=1)
        rows.append({"edge threshold": t, "bets": int(sel.sum()), "hit rate": (pick[sel] == y[sel]).mean(),
                     "ROI": p.mean(), "ROI 2.5%": np.quantile(bs, 0.025), "ROI 97.5%": np.quantile(bs, 0.975)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- run
def run(odds_dir: str = ODDS_DIR, results_file: str = "match_results.pkl", out_name: str = "odds_results",
        model_key: str = MODEL_KEY) -> dict:
    r = pickle.load(open(os.path.join(PROCESSED, results_file), "rb"))
    M = r["matches"]
    idx = r["outcome"]["test_index"]
    y_all = r["outcome"]["y_test"]
    preds = r["outcome"]["test_preds"]
    T = M.loc[idx, ["match_id", "competition", "date", "home_team", "away_team", "hg", "ag"]].copy()
    T["pos"] = np.arange(len(T))

    O = read_odds(odds_dir)
    L = match_odds(T, O)
    print(f"odds rows {len(O):,}; matched to test matches {len(L):,} of {len(T):,}")
    D = T.join(L, how="inner")
    pos = D.pos.values
    y = y_all[pos]
    book = D[["pH", "pD", "pA"]].values

    coverage = (T.assign(matched=T.index.isin(D.index)).groupby("competition").matched
                .agg(["sum", "size"]).rename(columns={"sum": "matched", "size": "test_matches"}))

    table = {"bookmaker closing odds (margin removed)": _scores(book, y)}
    for name, P in preds.items():
        table[name] = _scores(np.asarray(P)[pos], y)
    table = pd.DataFrame(table).T
    vs_market = {name: _boot_diff(_ll_vec(np.asarray(P)[pos], y), _ll_vec(book, y)) for name, P in preds.items()}

    # per league: our best model vs market
    model = np.asarray(preds[model_key])[pos]
    per_league = (pd.DataFrame({"competition": D.competition.values, "model": _ll_vec(model, y),
                                "market": _ll_vec(book, y)}).groupby("competition")
                  .agg(n=("model", "size"), model_log_loss=("model", "mean"), market_log_loss=("market", "mean")))
    per_league["model − market"] = per_league.model_log_loss - per_league.market_log_loss
    per_league["margin"] = D.groupby("competition").overround.mean() - 1

    groups = (D.date - D.date.min()).dt.days.values // 7
    stack = stack_cv(book, model, y, groups)
    Dd, dis = disagreement(D, model, book, y)
    top = Dd.assign(result=np.array(["H", "D", "A"])[y]).sort_values("js", ascending=False)
    top = top[["date", "competition", "home_team", "away_team", "mH", "mD", "mA", "pH", "pD", "pA", "js",
               "model_lean", "result"]].head(25)
    bets = betting(D, model, y)

    res = {"table": table, "vs_market": vs_market, "per_league": per_league, "coverage": coverage,
           "stack": stack, "disagreement_bins": dis, "top_disagreements": top, "betting": bets,
           "odds_source_counts": D.odds_source.value_counts(), "n_matched": len(D), "n_test": len(T),
           "mean_overround": D.overround.mean(), "match_sim_min": D.sim.min(),
           "per_match": Dd[["match_id", "competition", "date", "home_team", "away_team", "mH", "mD", "mA",
                            "pH", "pD", "pA", "js", "max_gap", "model_lean", "bin"]]}
    pickle.dump(res, open(os.path.join(PROCESSED, f"{out_name}.pkl"), "wb"))
    res["per_match"].to_csv(os.path.join(PROCESSED, "model_vs_market_2025.csv" if out_name == "odds_results" else f"{out_name}_per_match.csv"), index=False)
    return res


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    res = run()
    print(res["table"].round(4))
    print({k: tuple(round(x, 4) for x in v) for k, v in res["vs_market"].items()})
    print(res["stack"])
    print(res["disagreement_bins"].round(3))
    print(res["betting"].round(3))
    print(res["per_league"].round(4))
