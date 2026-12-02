"""League coefficients: how much does a player's output change when he moves between leagues?

    python3 -m panna.leagues
    from panna.leagues import fit_coefficients; R = fit_coefficients()

Idea (like hockey's "NHL equivalents" or baseball's MLEs): the same player is observed in two leagues in consecutive
seasons. For a metric m (per 90),
    log(m_next + eps) - log(m_now + eps) = c[league_next] - c[league_now] + a[age] + noise
c is the league coefficient (EPL = 0), a[age] the normal year-on-year age change (identified from players who stay in
the same league). Fitted by weighted ridge least squares (weight = harmonic mean of the two seasons' event minutes)
on all consecutive reliable main-club seasons that start before the test year. The factor exp(c_B - c_A) translates
a per-90 number from league A to league B ("20 goals in Iceland = x in the Premier League").

Leagues are nodes and players who move are edges: a league can only be placed on the scale if it is connected to
the EPL through movers (checked with networkx).

Validation (untouched): players who change league with destination season starting in 2025. Predict their new per-90
from the old one: no adjustment vs age only vs league + age. Also compared with two independent strength measures:
pannadata's own league_strength table and the median Transfermarkt value of each league's players.
"""
from __future__ import annotations

import os

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr

from panna.download import PROCESSED, export, fetch

METRICS = {"goals_p90": 0.05, "shots_p90": 0.1, "key_passes_p90": 0.1, "progressive_passes_p90": 0.2,
           "dribbles_p90": 0.1, "def_actions_p90": 0.5, "passes_p90": 1.0}
TEST_YEAR = 2025
REF = "EPL"
PANNA_CODES = {"ENG": "EPL", "GER": "Bundesliga", "ESP": "La_Liga", "ENG2": "Championship", "BRA": "Brazilian_Serie_A",
               "MEX": "Liga_MX", "SAU": "Saudi_League", "FRA": "Ligue_1", "ARG": "Argentine_Liga_Profesional",
               "ITA": "Serie_A", "POR": "Primeira_Liga", "TUR": "Super_Lig", "NED": "Eredivisie",
               "SCO": "Scottish_Premiership", "MLS": "MLS"}


def season_pairs(S: pd.DataFrame) -> pd.DataFrame:
    """Consecutive reliable main-club seasons of the same player (~1 year apart), same or different league."""
    d = S.dropna(subset=["age"]).sort_values(["player_id", "season_mid"])
    nx_ = d.groupby("player_id").shift(-1)
    gap = (nx_.season_mid - d.season_mid).dt.days / 365.25
    ok = gap.between(0.5, 1.5)
    a, b = d[ok], nx_[ok]
    P = pd.DataFrame({"player_id": a.player_id.values, "player_name": a.player_name.values, "age": a.age.values,
                      "from_comp": a.competition.values, "to_comp": b.competition.values,
                      "dest_year": b.season_start.astype(int).values,
                      "w": (2 / (1 / a.event_minutes.values + 1 / b.event_minutes.values)),
                      "group": a.group.values})
    for m in METRICS:
        P[m] = a[m].values
        P[f"next_{m}"] = b[m].values.astype(float)
    return P


def mover_graph(P: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    for (u, v), n in P[P.from_comp != P.to_comp].groupby(["from_comp", "to_comp"]).size().items():
        if G.has_edge(u, v):
            G[u][v]["weight"] += n
        else:
            G.add_edge(u, v, weight=n)
    return G


def _fit(P: pd.DataFrame, m: str, leagues: list[str], ridge: float = 1.0):
    eps = METRICS[m]
    y = np.log(P[f"next_{m}"] + eps) - np.log(P[m] + eps)
    ok = y.notna().values
    P, y = P[ok], y[ok].values
    li = {c: i for i, c in enumerate(leagues)}
    ages = np.clip(np.floor(P.age).astype(int), 18, 35).values
    na = 35 - 18 + 1
    n, k = len(P), len(leagues) + na
    rows = np.repeat(np.arange(n), 3)
    cols = np.column_stack([P.to_comp.map(li).values, P.from_comp.map(li).values, len(leagues) + ages - 18]).ravel()
    vals = np.tile([1.0, -1.0, 1.0], n)
    same = (P.to_comp == P.from_comp).values
    vals = vals.reshape(n, 3)
    vals[same, :2] = 0.0                                     # same league: only the age term
    X = sparse.csr_matrix((vals.ravel(), (rows, cols)), shape=(n, k))
    sw = np.sqrt(P.w.values / P.w.mean())
    Xw = sparse.diags(sw) @ X
    # ridge on league terms only (pull weakly connected leagues towards the reference), fix EPL = 0
    ref = li[REF]
    pen = sparse.diags([np.sqrt(ridge) if (j < len(leagues) and j != ref) else (1e3 if j == ref else 0.0)
                        for j in range(k)])
    A = sparse.vstack([Xw, pen]).tocsr()
    b = np.concatenate([y * sw, np.zeros(k)])
    coef = lsqr(A, b, atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    c = pd.Series(coef[:len(leagues)], index=leagues) - coef[ref]
    age = pd.Series(coef[len(leagues):], index=range(18, 36))
    return c, age


def predict(P: pd.DataFrame, m: str, c: pd.Series | None, age: pd.Series | None) -> np.ndarray:
    eps = METRICS[m]
    lp = np.log(P[m] + eps)
    if age is not None:
        lp = lp + np.clip(np.floor(P.age).astype(int), 18, 35).map(age).values
    if c is not None:
        lp = lp + (P.to_comp.map(c).fillna(0) - P.from_comp.map(c).fillna(0)).values
    return np.asarray(np.exp(lp) - eps, dtype=float)


def fit_coefficients(S: pd.DataFrame | None = None, ridge: float = 0.1) -> dict:
    from scipy.stats import spearmanr
    if S is None:
        from panna.recruit import load
        S = load()
    P = season_pairs(S)
    train, test = P[P.dest_year < TEST_YEAR], P[P.dest_year == TEST_YEAR]
    G = mover_graph(train)
    comp = nx.node_connected_component(G, REF)
    leagues = sorted(set(train.from_comp) | set(train.to_comp))
    coefs, ages, val = {}, {}, []
    tm = test[(test.from_comp != test.to_comp) & test.from_comp.isin(comp) & test.to_comp.isin(comp)]
    for m in METRICS:
        c, a = _fit(train, m, leagues, ridge)
        coefs[m], ages[m] = c, a
        y = tm[f"next_{m}"].values
        ok = ~np.isnan(y) & tm[m].notna().values
        eps = METRICS[m]
        errs = {}
        for name, (cc, aa) in {"no adjustment": (None, None), "age only": (None, a), "league + age": (c, a)}.items():
            p = predict(tm, m, cc, aa)
            lerr = np.abs(np.log(p[ok] + eps) - np.log(y[ok] + eps))
            errs[name] = np.asarray(lerr, dtype=float)
            val.append({"metric": m, "method": name, "median_abs_log_error": float(np.median(lerr)),
                        "mean_abs_log_error": float(np.mean(lerr)), "n": int(ok.sum())})
        rng = np.random.default_rng(0)
        d = errs["league + age"] - errs["age only"]
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        val.append({"metric": m, "method": "league+age minus age only (mean)", "median_abs_log_error": np.nan,
                    "mean_abs_log_error": float(d.mean()), "n": int(len(d)),
                    "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5))})
    C = pd.DataFrame(coefs)
    C["factor_goals_vs_EPL"] = np.exp(C.goals_p90)
    C["factor_shots_vs_EPL"] = np.exp(C.shots_p90)
    attack = ["goals_p90", "shots_p90", "key_passes_p90", "progressive_passes_p90"]
    C["strength"] = -C[attack].mean(axis=1)                  # higher = output shrinks less going there = stronger
    C = C.loc[[l for l in C.index if l in comp]].sort_values("strength", ascending=False)
    mv = train[train.from_comp != train.to_comp]
    C["movers_in_or_out"] = pd.concat([mv.from_comp, mv.to_comp]).value_counts().reindex(C.index).fillna(0).astype(int)
    # comparison with independent strength measures
    comp_tab = {}
    try:
        import subprocess, sys
        p = fetch("league_strength.parquet", quiet=True)
        code = f"import pandas as pd; pd.read_parquet({p!r}).to_csv({p.replace('.parquet', '.csv')!r}, index=False)"
        py = os.path.expanduser("~/.cache/pannadata/venv/bin/python")    # newer pyarrow (file written by Arrow 23)
        if subprocess.run([py if os.path.exists(py) else sys.executable, "-I", "-c", code]).returncode == 0:
            LS = pd.read_csv(p.replace(".parquet", ".csv"))
            LS["competition"] = LS.league.map(PANNA_CODES)
            comp_tab["pannadata_league_strength"] = LS.dropna(subset=["competition", "offset_tot"])
    except Exception:
        pass
    from panna.recruit import values_asof
    V = values_asof(2024)
    Sv = S[S.season_start.between(2022, 2023)].dropna(subset=["tm_id"]).drop_duplicates(["player_id", "competition"])
    Sv = Sv.merge(V, left_on=Sv.tm_id.astype(int), right_on="tm_id", how="inner")
    med = Sv.groupby("competition").value.median()
    C["median_tm_value_2024"] = med.reindex(C.index)
    comp_tab["spearman_vs_tm_value"] = float(spearmanr(C.strength, C.median_tm_value_2024, nan_policy="omit").statistic)
    return {"coefficients": C, "age": pd.DataFrame(ages), "validation": pd.DataFrame(val), "graph": G,
            "connected": sorted(comp), "pairs_train": train, "test_movers": tm, "comparison": comp_tab,
            "n_cross_league_train": int((train.from_comp != train.to_comp).sum())}


def translate(value_p90: float, metric: str, from_comp: str, to_comp: str, C: pd.DataFrame) -> float:
    """e.g. translate(0.8, 'goals_p90', 'Icelandic_Premier', 'EPL', C)"""
    eps = METRICS[metric]
    return float(np.exp(np.log(value_p90 + eps) + C.loc[to_comp, metric] - C.loc[from_comp, metric]) - eps)


if __name__ == "__main__":
    from scipy.stats import spearmanr
    R = fit_coefficients()
    pd.set_option("display.width", 220)
    C = R["coefficients"]
    print("cross-league pairs (train):", R["n_cross_league_train"], "| leagues connected to EPL:", len(R["connected"]))
    print(C[["strength", "movers_in_or_out", "factor_goals_vs_EPL", "factor_shots_vs_EPL", "median_tm_value_2024"]].round(3).to_string())
    print("spearman(strength, median TM value):", round(R["comparison"]["spearman_vs_tm_value"], 3))
    if "pannadata_league_strength" in R["comparison"]:
        LS = R["comparison"]["pannadata_league_strength"]
        j = C.join(LS.set_index("competition")[["offset_tot"]], how="inner")
        print("vs pannadata league_strength (n=%d): spearman %.3f" % (len(j), spearmanr(j.strength, j.offset_tot).statistic))
    Vd = R["validation"]
    print(Vd[Vd.method != "league+age minus age only (mean)"].pivot(index="metric", columns="method", values="mean_abs_log_error").round(3))
    print(Vd[Vd.method == "league+age minus age only (mean)"][["metric", "mean_abs_log_error", "ci_low", "ci_high", "n"]].round(4).to_string(index=False))
    for m in ["goals_p90"]:
        for lg in ["Icelandic_Premier", "Eredivisie", "Championship", "MLS", "Danish_Superliga"]:
            if lg in C.index:
                print(f"20 league goals (0.6/90) in {lg} -> {translate(0.6, m, lg, 'EPL', C):.2f}/90 in EPL = {translate(0.6, m, lg, 'EPL', C)/0.6*20:.1f} goals")
    out = os.path.join(PROCESSED, "league_coefficients.csv")
    C.to_csv(out)
    export(out)
