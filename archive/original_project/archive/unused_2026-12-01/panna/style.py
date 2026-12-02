"""Playing-style analyses on pannadata: the rebuild of the original Wyscout notebooks 01-06 (now in old/).

    python -m panna.style            # ~25 min: split-half profiles, networks, transfer and club-vs-country tests
                                     # -> PROCESSED/style_*.parquet / .pkl, read by notebooks 01-06

Everything uses the same player profiles as the rest of the project (panna.profiles): per-90 counts and ratios
("summary"), action@zone tokens per 90 ("tokens"), passing-network features ("net_*") and expected threat ("xt_*").

Main season: 2023/24 (calendar-year leagues: 2023), all 37 leagues with usable events. The "big five" subset is
about the size of the old Wyscout sample (five leagues, one season), so the two can be compared.

1. Stability test (the shared yardstick). Each team's usable matches are split alternately into half A (1st, 3rd,
   ...) and half B. A player qualifies with >= 450 event minutes in each half. From his half-A profile, can we pick
   out his own half-B profile among all qualifying players? Cosine similarity on standardised features.
2. Clustering: our own k-means++ and Davies-Bouldin (panna.methods) on three representations.
3. Passing networks: Louvain vs our spectral clustering, scored with our modularity; flank check; modularity vs points.
4. xT: the frozen England-trained grid; who adds threat; does xT help the stability test.
5. Transfer tests with Transfermarkt market values (no fees in our data): moneyball, does style explain value,
   does the market correct mispricing, and do clubs replace a sold player with a similar one.
6. Player or team: club profiles vs World Cup 2018/2022 and Euro 2020/2024 profiles of the same players.
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from panna.download import PROCESSED
from panna.events import STAGE
from panna.methods import (MIN_COMINUTES, MIN_TEAM_MINUTES, _unit, davies_bouldin, kmeans,
                           louvain_communities, modularity, spectral_communities, standardise, team_graph)
from panna.profiles import COUNT_COLS, RATIOS, SUMMARY_COLS, XT_COLS, comp_season_profiles, xt_per_match

SEASON_START = 2023
BIG5 = ["EPL", "La_Liga", "Serie_A", "Bundesliga", "Ligue_1"]
HALF_MIN = 450
GRID_PATH = os.path.join(PROCESSED, "xt_grid_england_train.npy")
NET_COLS = ["net_betweenness", "net_clustering", "net_give_share", "net_pagerank", "net_strength_share"]
TOURNAMENTS = {("World_Cup", "2018 Russia"): 2017, ("UEFA_Euros", "2020"): 2020,
               ("World_Cup", "2022 Qatar"): 2021, ("UEFA_Euros", "2024 Germany"): 2023}   # -> club season_start


def out(name: str) -> str:
    return os.path.join(PROCESSED, name)


# ---------------------------------------------------------------- data
def seasons(start: int = SEASON_START) -> list[tuple[str, str]]:
    c = pd.read_csv(out("coverage_all.csv"))
    c = c[(c.season_start == start) & (c.usable_matches > 0)]
    return list(zip(c.competition, c.season))


_P: dict = {}


def profiles(start: int | None = None, reliable: bool = True) -> pd.DataFrame:
    """Full-season profiles (one row per player x club x league-season)."""
    if "P" not in _P:
        _P["P"] = pd.read_parquet(out("profiles_all.parquet"))
    P = _P["P"]
    if start is not None:
        P = P[P.season_start == start]
    if reliable:
        P = P[P.reliable]
    return P.copy()


def token_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("tok:")]


def groups(df: pd.DataFrame) -> dict[str, list[str]]:
    tok = token_cols(df)
    return {"summary": list(SUMMARY_COLS), "tokens": tok, "network": NET_COLS, "xT": XT_COLS,
            "summary + tokens": list(SUMMARY_COLS) + tok,
            "summary + tokens + network": list(SUMMARY_COLS) + tok + NET_COLS,
            "full (summary + tokens + network + xT)": list(SUMMARY_COLS) + tok + NET_COLS + XT_COLS}


def key(df: pd.DataFrame) -> pd.Series:
    return df.player_id.astype(str) + "|" + df.team_id.astype(str) + "|" + df.competition.astype(str)


# ---------------------------------------------------------------- 1. split-half profiles
def _split(comp: str, season: str) -> pd.DataFrame:
    folder = os.path.join(STAGE, comp, season)
    L = pd.read_parquet(os.path.join(folder, "lineups.parquet"))
    usable = set(pd.read_parquet(os.path.join(folder, "pm.parquet"), columns=["actions"]).index.get_level_values("match_id"))
    tm = L[L.match_id.isin(usable)].groupby(["team_id", "match_id"]).match_date.first().reset_index()
    tm = tm.sort_values(["team_id", "match_date", "match_id"])
    tm["half"] = np.where(tm.groupby("team_id").cumcount() % 2 == 0, "A", "B")
    return tm


def build_halves(start: int = SEASON_START, force: bool = False) -> pd.DataFrame:
    path = out(f"style_halves_{start}.parquet")
    if os.path.exists(path) and not force:
        return pd.read_parquet(path)
    grid = np.load(GRID_PATH)
    parts = []
    for comp, season in seasons(start):
        tm = _split(comp, season)
        for h in ("A", "B"):
            S = comp_season_profiles(comp, season, grid, keep=tm[tm.half == h],
                                     net_min=(MIN_TEAM_MINUTES / 2, MIN_COMINUTES / 2))
            if len(S):
                parts.append(S.assign(half=h))
        print(comp, season, flush=True)
    H = pd.concat(parts, ignore_index=True)
    tok = token_cols(H)
    has = H.event_minutes > 0
    H.loc[has, tok] = H.loc[has, tok].fillna(0)
    H.to_parquet(path)
    return H


def half_table(start: int = SEASON_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Qualifying players' half profiles (index: key, half) and their full-season profiles (index: key)."""
    H = build_halves(start)
    F = profiles(start)
    F.index = key(F)
    H.index = key(H)
    H = H[~H.is_gk & (H.event_minutes >= HALF_MIN)]
    both = H.groupby(level=0).half.nunique()
    ok = both.index[both == 2].intersection(F.index)
    H = H.loc[H.index.isin(ok)].set_index("half", append=True).sort_index()
    for c in set(token_cols(F)) - set(H.columns):          # tokens nobody produced in a half: a true zero
        H[c] = 0.0
    return H, F.loc[ok]


def prep(X: pd.DataFrame, ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Standardise (with ref's mean and sd) and set missing values (e.g. shot distance with no shots) to the mean."""
    return standardise(X.astype(float), None if ref is None else ref.astype(float)).fillna(0.0)


def ranks(A: np.ndarray, B: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """Row i of A against all rows of B: rank of B[i] (1 = most similar)."""
    A, B = _unit(np.asarray(A, np.float32)), _unit(np.asarray(B, np.float32))
    r = np.empty(len(A), int)
    for s in range(0, len(A), chunk):
        sim = A[s:s + chunk] @ B.T
        own = sim[np.arange(len(sim)), np.arange(s, s + len(sim))]
        r[s:s + chunk] = (sim > own[:, None]).sum(1) + 1
    return r


def stability(H: pd.DataFrame, cols, pool=None, transform=None) -> dict:
    """Split-half identification. pool: index of keys to restrict the candidate set (e.g. big five)."""
    X = H[list(cols)]
    if pool is not None:
        X = X[X.index.get_level_values(0).isin(pool)]
    Z = prep(X)
    if transform is not None:
        Z = transform(Z)
    A = Z.xs("A", level="half")
    B = Z.xs("B", level="half").loc[A.index]
    r = ranks(A.values, B.values)
    return {"top1": float(np.mean(r == 1)), "top5": float(np.mean(r <= 5)), "top10": float(np.mean(r <= 10)),
            "median_rank": float(np.median(r)), "players": len(A)}


def nearest(Z: pd.DataFrame, k_: str, info: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    sims = pd.Series(_unit(Z.values) @ _unit(Z.loc[[k_]].values)[0], index=Z.index).drop(k_)
    top = sims.nlargest(k)
    return info.loc[top.index, ["player_name", "team_name", "competition", "listed_position", "event_minutes"]].assign(
        similarity=top.round(3).values)


# ---------------------------------------------------------------- 2. clustering
def pca_fit(Z: pd.DataFrame, var: float = 0.90):
    mu = Z.mean()
    U, s, Vt = np.linalg.svd((Z - mu).values, full_matrices=False)
    ev = s ** 2 / (s ** 2).sum()
    k = int(np.searchsorted(np.cumsum(ev), var) + 1)
    return mu, Vt[:k], k


def representations(F: pd.DataFrame, var: float = 0.90) -> dict[str, pd.DataFrame]:
    tok = token_cols(F)
    raw = prep(F[list(SUMMARY_COLS) + tok])
    T = F[tok].astype(float)
    shares_tok = T.div(T.sum(1).replace(0, np.nan), axis=0).fillna(0)
    shares = prep(pd.concat([F[list(SUMMARY_COLS)], shares_tok], axis=1))
    mu, V, k = pca_fit(shares, var)
    pc = pd.DataFrame((shares - mu).values @ V.T, index=F.index, columns=[f"pc{i + 1}" for i in range(k)])
    return {"raw": raw, "shares": shares, "pca": pc}


def scan_k(X: pd.DataFrame, ks=range(3, 13), seed: int = 0) -> pd.DataFrame:
    rows = []
    for k in ks:
        lab, C, inertia = kmeans(X.values, k, n_init=5, seed=seed)
        sizes = np.bincount(lab, minlength=k)
        rows.append({"k": k, "davies_bouldin": davies_bouldin(X.values, lab), "smallest_cluster": int(sizes.min())})
    return pd.DataFrame(rows).set_index("k")


SIDE = {"Left": "L", "Left/Centre": "LC", "Centre": "C", "Centre/Right": "CR", "Right": "R", "": "?"}


def side_position(F: pd.DataFrame) -> pd.Series:
    return F.listed_side.map(SIDE).fillna("?") + " " + F.listed_position.replace("", "?")


def describe(labels: pd.Series, F: pd.DataFrame, n_feat: int = 5, n_players: int = 6) -> pd.DataFrame:
    Zs = prep(F[list(SUMMARY_COLS)])
    rows = []
    for c in sorted(labels.unique()):
        m = labels == c
        z = Zs[m].mean().sort_values(ascending=False)
        top = F[m].assign(b5=F[m].competition.isin(BIG5)).sort_values(["b5", "event_minutes"], ascending=False)
        pos = side_position(F[m]).value_counts(normalize=True)
        rows.append({"cluster": c, "players": int(m.sum()),
                     "highest features": ", ".join(f"{i.replace('_p90', '')} {v:+.1f}" for i, v in z.head(n_feat).items()),
                     "lowest": ", ".join(f"{i.replace('_p90', '')} {v:+.1f}" for i, v in z.tail(2).items()),
                     "listed (side-position)": ", ".join(f"{i} {v:.0%}" for i, v in pos.head(3).items()),
                     "examples": ", ".join(top.player_name.head(n_players))})
    return pd.DataFrame(rows).set_index("cluster")


# ---------------------------------------------------------------- 3. passing networks
def team_networks(start: int = SEASON_START, seed: int = 0) -> pd.DataFrame:
    path = out(f"style_networks_{start}.parquet")
    if os.path.exists(path):
        return pd.read_parquet(path)
    from panna.download import fetch
    F = profiles(start, reliable=False)
    avg_y = F.groupby(["player_id", "team_id"]).avg_y.mean()
    fx = pd.read_parquet(fetch("opta_fixtures.parquet", quiet=True),
                         columns=["match_id", "home_team_id", "away_team_id", "home_score", "away_score"])
    rng = np.random.default_rng(seed)
    rows = []
    for comp, season in seasons(start):
        folder = os.path.join(STAGE, comp, season)
        L = pd.read_parquet(os.path.join(folder, "lineups.parquet"))
        usable = set(pd.read_parquet(os.path.join(folder, "pm.parquet"), columns=["actions"]).index.get_level_values("match_id"))
        mu = L[L.match_id.isin(usable) & (L.minutes > 0)]
        E = pd.read_parquet(os.path.join(folder, "edges.parquet"))
        f = fx[fx.match_id.isin(L.match_id.unique())].dropna(subset=["home_score"])
        pts = pd.concat([pd.DataFrame({"team_id": f.home_team_id, "p": np.select([f.home_score > f.away_score, f.home_score == f.away_score], [3, 1], 0)}),
                         pd.DataFrame({"team_id": f.away_team_id, "p": np.select([f.away_score > f.home_score, f.home_score == f.away_score], [3, 1], 0)})])
        ppg = pts.groupby("team_id").p.mean()
        for t in mu.team_id.unique():
            G = team_graph(E, mu, t)
            G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
            if G.number_of_nodes() < 8:
                continue
            lv = louvain_communities(G, seed=seed)
            sp = spectral_communities(G, seed=seed)
            # flank check: spread of avg_y inside communities vs random groups of the same sizes
            y = pd.Series({n: avg_y.get((n, t), np.nan) for n in G.nodes}).dropna()
            def spread(coms):
                return float(np.mean([y.reindex(list(c)).std() for c in coms if y.reindex(list(c)).notna().sum() >= 2]))
            sizes = [len(c) for c in lv]
            rand = []
            for _ in range(50):
                perm = rng.permutation(list(G.nodes))
                cut = np.cumsum(sizes)[:-1]
                rand.append(spread([set(p) for p in np.split(perm, cut)]))
            rows.append({"competition": comp, "season": season, "team_id": t,
                         "team_name": L[L.team_id == t].team_name.iloc[0], "players": G.number_of_nodes(),
                         "louvain_q": modularity(G, lv), "spectral_q": modularity(G, sp), "louvain_k": len(lv),
                         "spectral_k": len(sp), "y_spread_communities": spread(lv), "y_spread_random": float(np.nanmean(rand)),
                         "points_per_game": ppg.get(t, np.nan)})
        print(comp, flush=True)
    N = pd.DataFrame(rows)
    N.to_parquet(path)
    return N


# ---------------------------------------------------------------- 5. transfers and market values
def group_of(df: pd.DataFrame) -> pd.Series:
    from panna.recruit import group_of as g
    return g(df.listed_position, df.listed_side)


def values_at(year: int) -> pd.Series:
    """Transfermarkt market value on 1 July of `year` (latest valuation in the year before), by pannadata player_id."""
    from panna.recruit import values_asof
    v = values_asof(year)
    link = pd.read_csv(out("tm_link.csv"))
    return link.merge(v, on="tm_id").drop_duplicates("player_id").set_index("player_id").value


def style_space(start_from: int, start_to: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Main-club reliable spells in seasons start_from..start_to, standardised full profile within each season."""
    P = profiles(None)
    P = P[P.season_start.between(start_from, start_to) & P.main_club & ~P.calendar_year]
    cols = groups(P)["full (summary + tokens + network + xT)"]
    Zs = [prep(g[cols]) for _, g in P.groupby("season_start")]
    Z = pd.concat(Zs).loc[P.index]
    return P, Z


def moves(P: pd.DataFrame) -> pd.DataFrame:
    """Player changes main club between consecutive seasons (split-season leagues, both spells reliable)."""
    a = P[["player_id", "team_id", "team_name", "competition", "season_start"]]
    b = a.assign(season_start=a.season_start - 1)
    m = a.merge(b, on=["player_id", "season_start"], suffixes=("_from", "_to"))
    m = m[m.team_id_from != m.team_id_to].rename(columns={"season_start": "from_start"})
    m["window"] = m.from_start + 1
    return m


def age_at(P: pd.DataFrame, year: int) -> pd.Series:
    return (pd.Timestamp(f"{year}-07-01") - pd.to_datetime(P.dob, errors="coerce")).dt.days / 365.25


def moneyball(year: int = 2023, min_value: float = 40e6, share: float = 0.25, k: int = 5, max_age: float = 30) -> pd.DataFrame:
    P, Z = style_space(year - 1, year)
    M = with_fees(moves(P))
    M = M[M.window == year]
    val = values_at(year)
    M["value"] = M.player_id.map(val)
    M["price"] = M.fee.where(M.fee > 0, M.value)              # the fee when one was paid, else the market value
    big = M[M.price >= min_value].sort_values("price", ascending=False)
    pool = P[P.season_start == year - 1].copy()
    pool["group"] = group_of(pool)
    pool["value"] = pool.player_id.map(val)
    pool["age"] = age_at(pool, year)
    Zp = Z.loc[pool.index]
    U = pd.DataFrame(_unit(Zp.values), index=Zp.index)
    rows = []
    for r in big.itertuples():
        me = pool[(pool.player_id == r.player_id) & (pool.team_id == r.team_id_from)]
        if me.empty:
            continue
        i = me.index[0]
        sims = pd.Series(U.values @ U.loc[i].values, index=U.index)
        c = pool[(pool.group == me.group.iloc[0]) & (pool.value <= share * r.price) & (pool.player_id != r.player_id)
                 & (pool.age <= max_age)].copy()
        c["similarity"] = sims.reindex(c.index)
        c = c.nlargest(k, "similarity")
        for j, x in enumerate(c.itertuples()):
            rows.append({"signing": me.player_name.iloc[0], "from": r.team_name_from, "to": r.team_name_to,
                         "fee €m": r.fee / 1e6 if r.fee > 0 else np.nan, "value €m": r.value / 1e6, "rank": j + 1, "alternative": x.player_name, "club": x.team_name,
                         "league": x.competition, "age": round(x.age, 1), "alt value €m": x.value / 1e6,
                         "similarity": round(x.similarity, 3)})
    return pd.DataFrame(rows)


def value_panel(years=range(2019, 2024), k: int = 10) -> pd.DataFrame:
    """One row per reliable main-club spell in season y-1 with its value on 1 July y, context and style predictors,
    and the value two years later."""
    out_rows = []
    for y in years:
        P, Z = style_space(y - 1, y - 1)
        val, fut = values_at(y), values_at(y + 2)
        P = P.assign(value=P.player_id.map(val), future=P.player_id.map(fut), age=age_at(P, y), group=group_of(P), year=y)
        P = P[P.value.notna() & P.age.between(16, 40)]
        Z = Z.loc[P.index]
        U = _unit(Z.values.astype(np.float32))
        lv = np.log(P.value.values)
        nb = np.empty(len(P))
        for s in range(0, len(P), 2000):
            sim = U[s:s + 2000] @ U.T
            sim[np.arange(len(sim)), np.arange(s, s + len(sim))] = -np.inf     # never your own neighbour
            idx = np.argpartition(-sim, k, axis=1)[:, :k]
            nb[s:s + 2000] = lv[idx].mean(1)
        P["style_neighbours"] = nb
        P["age_band"] = pd.cut(P.age, [0, 21, 24, 27, 30, 50], labels=False)
        g = P.groupby(["competition", "group", "age_band"])
        s_, n_ = g.value.transform(lambda v: np.log(v).sum()), g.value.transform("size")
        P["context"] = ((s_ - np.log(P.value)) / (n_ - 1)).where(n_ > 1)                # leave-one-out mean
        out_rows.append(P[["player_id", "player_name", "team_name", "competition", "group", "year", "age", "value",
                           "future", "lineup_minutes", "context", "style_neighbours"]])
    D = pd.concat(out_rows, ignore_index=True).dropna(subset=["context"])
    D["log_value"] = np.log(D.value)
    D["log_minutes"] = np.log(D.lineup_minutes)
    return D


def ols_cv(D: pd.DataFrame, cols: list[str], y: str = "log_value", folds: int = 5, seed: int = 0) -> tuple[float, np.ndarray]:
    """Out-of-fold R^2 and out-of-fold predictions of an OLS fit (folds by player, so a player is never in both)."""
    X = np.column_stack([np.ones(len(D))] + [D[c].values for c in cols])
    Y = D[y].values
    players = D.player_id.unique()
    f = pd.Series(np.random.default_rng(seed).integers(0, folds, len(players)), index=players).reindex(D.player_id).values
    pred = np.empty(len(D))
    for i in range(folds):
        tr, te = f != i, f == i
        b, *_ = np.linalg.lstsq(X[tr], Y[tr], rcond=None)
        pred[te] = X[te] @ b
    return 1 - ((Y - pred) ** 2).sum() / ((Y - Y.mean()) ** 2).sum(), pred


def replacement_test(years=range(2017, 2025), n_sim: int = 500, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """For every player a club lost, how close was the club's most similar signing in the same window (percentile
    among all players of that season, 0 = closest)? Null: the same number of signings drawn from other clubs."""
    P, Z = style_space(min(years) - 1, max(years))
    M = moves(P)
    rng = np.random.default_rng(seed)
    rows, null_means = [], []
    null_per_window = []
    for y in years:
        m = M[M.window == y]
        prev = P[P.season_start == y - 1]
        U = pd.DataFrame(_unit(Z.loc[prev.index].values), index=prev.index)
        idx_of = {(r.player_id, r.team_id): i for i, r in zip(prev.index, prev.itertuples())}
        buys = m.assign(i=[idx_of.get((a, b)) for a, b in zip(m.player_id, m.team_id_from)]).dropna(subset=["i"])
        buys["i"] = buys.i.astype(int)
        for club, sold in m.groupby("team_id_from"):
            bought = buys[buys.team_id_to == club]
            if bought.empty:
                continue
            league = bought.competition_to.mode().iloc[0]
            # null: signings by other clubs of the same league in the same window (controls for league style)
            others = buys[(buys.team_id_to != club) & (buys.competition_to == league)]
            if len(others) < len(bought):
                continue
            for s in sold.itertuples():
                i = idx_of.get((s.player_id, s.team_id_from))
                if i is None:
                    continue
                sims = U.values @ U.loc[i].values
                order = pd.Series(sims, index=U.index).drop(i).rank(ascending=False, pct=True)
                best = order.reindex(bought.i).min()
                draws = [order.reindex(others.i.sample(len(bought), random_state=int(rng.integers(1e9)))).min()
                         for _ in range(n_sim)]
                rows.append({"window": y, "club": s.team_name_from, "sold": P.loc[i, "player_name"],
                             "to": s.team_name_to, "signings": len(bought),
                             "closest signing": P.loc[bought.i.iloc[order.reindex(bought.i).values.argmin()], "player_name"],
                             "percentile": best, "null_mean": float(np.nanmean(draws))})
                null_per_window.append(draws)
    R = pd.DataFrame(rows)
    sims_ = np.array(null_per_window)                         # players x draws
    null_means = np.nanmean(sims_, 0)                         # mean percentile per simulated world
    summary = {"sold players": len(R), "mean percentile": float(R.percentile.mean()),
               "null mean": float(null_means.mean()),
               "p (one-sided, clubs closer than chance)": float((null_means <= R.percentile.mean()).mean()),
               "share within closest 1%": float((R.percentile <= 0.01).mean()),
               "null share within closest 1%": float(np.nanmean(np.where(np.isnan(sims_), np.nan, sims_ <= 0.01)))}
    return R, summary


# ---------------------------------------------------------------- 6. player or team
def _match_tables(comp: str, season: str, grid: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    folder = os.path.join(STAGE, comp, season)
    pm = pd.read_parquet(os.path.join(folder, "pm.parquet"))
    L = pd.read_parquet(os.path.join(folder, "lineups.parquet"))
    L = L[L.match_id.isin(set(pm.index.get_level_values("match_id"))) & (L.minutes > 0)]
    xt = xt_per_match(pd.read_parquet(os.path.join(folder, "actions.parquet")), grid)
    return pm, L, xt


def aggregate(pm: pd.DataFrame, xt: pd.DataFrame, minutes: float) -> pd.Series:
    """One profile from a player's per-match rows (same definitions as panna.profiles)."""
    p = pm.sum()
    x = xt.sum() if len(xt) else pd.Series(0.0, index=["xt_pass", "xt_carry", "xt_received", "xt_positive_moves", "n_moves"])
    f = {c + "_p90": 90 * p.get(c, 0) / minutes for c in COUNT_COLS}
    for name, (a, b) in RATIOS.items():
        f[name] = p.get(a, 0) / p[b] if p.get(b, 0) > 0 else np.nan
    for c in [c for c in pm.columns if c.startswith("tok:")]:
        f[c] = 90 * p[c] / minutes
    for c in ["xt_pass", "xt_carry", "xt_received", "xt_positive_moves"]:
        f[c + "_p90"] = 90 * x.get(c, 0) / minutes
    f["xt_per_move"] = (x.get("xt_pass", 0) + x.get("xt_carry", 0)) / x["n_moves"] if x.get("n_moves", 0) > 0 else np.nan
    return pd.Series(f)


def context_test(min_minutes: float = 180, min_rest: float = 450, seeds=(0, 1, 2)) -> dict:
    path = out("style_context.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    grid = np.load(GRID_PATH)
    ranks_rows, feats = [], []
    for (tc, ts), cs in TOURNAMENTS.items():
        tpm, tL, txt = _match_tables(tc, ts, grid)
        tmin = tL.groupby("player_id").minutes.sum()
        gk = tL[tL.position != ""].assign(g=lambda d: d.position == "Goalkeeper").groupby("player_id").g.mean()
        players = tmin.index[(tmin >= min_minutes) & ~(gk.reindex(tmin.index).fillna(0) >= 0.5)]
        F = profiles(cs)
        F = F[F.main_club & ~F.is_gk]
        cols = list(SUMMARY_COLS) + token_cols(F) + XT_COLS
        cand = F[F.player_id.isin(players)]
        for (comp, season), grp in cand.groupby(["competition", "season"]):
            cpm, cL, cxt = _match_tables(comp, season, grid)
            for r in grp.itertuples():
                me = cL[(cL.player_id == r.player_id) & (cL.team_id == r.team_id)]
                if me.minutes.sum() < tmin[r.player_id] + min_rest:
                    continue
                tp = tpm.xs(r.player_id, level="player_id") if r.player_id in tpm.index.get_level_values(0) else None
                if tp is None:
                    continue
                txp = txt.xs(r.player_id, level="player_id") if r.player_id in txt.index.get_level_values(0) else txt.iloc[:0]
                T = aggregate(tp, txp, tmin[r.player_id])
                mp = cpm.xs(r.player_id, level="player_id")
                mx = cxt.xs(r.player_id, level="player_id") if r.player_id in cxt.index.get_level_values(0) else cxt.iloc[:0]
                for sd in seeds:
                    order = me.sample(frac=1, random_state=sd)
                    cum = order.minutes.cumsum()
                    nS = int(np.searchsorted(cum.values, tmin[r.player_id]) + 1)
                    sm, rm = order.match_id.iloc[:nS], order.match_id.iloc[nS:]
                    S = aggregate(mp.reindex(sm).dropna(how="all"), mx.reindex(mx.index.intersection(sm)), order.minutes.iloc[:nS].sum())
                    R = aggregate(mp.reindex(rm).dropna(how="all"), mx.reindex(mx.index.intersection(rm)), order.minutes.iloc[nS:].sum())
                    feats.append({"tournament": f"{tc} {ts}", "player_id": r.player_id, "player_name": r.player_name,
                                  "club": r.team_name, "seed": sd, "T": T.reindex(cols), "S": S.reindex(cols), "R": R.reindex(cols),
                                  "season_start": cs,
                                  "listed_position": r.listed_position, "t_minutes": tmin[r.player_id]})
        print(tc, ts, len(feats), flush=True)
    # ranks: for each case, R is placed among all other reliable main-club profiles of that club season
    sets = groups(profiles(2023))
    sub = {"summary": list(SUMMARY_COLS), "summary + tokens": sets["summary + tokens"],
           "full without network": list(SUMMARY_COLS) + sets["tokens"] + XT_COLS}
    for cs in sorted({f["season_start"] for f in feats}):
        F = profiles(cs)
        F = F[F.main_club & ~F.is_gk]
        pid = F.player_id.values
        for name, cols in sub.items():
            cols = [c for c in cols if c in F.columns]
            O = F[cols].astype(float)
            mu, sd = O.mean(), O.std().replace(0, 1)
            Oz = ((O - mu) / sd).fillna(0).values
            z = lambda v: ((v.reindex(cols).astype(float) - mu) / sd).fillna(0).values
            for f in [f for f in feats if f["season_start"] == cs]:
                others = _unit(Oz[pid != f["player_id"]])
                target = _unit(z(f["R"])[None, :])[0]
                for q in ("S", "T"):
                    qv = _unit(z(f[q])[None, :])[0]
                    own, st = target @ qv, others @ qv
                    ranks_rows.append({"tournament": f["tournament"], "player_id": f["player_id"],
                                       "player_name": f["player_name"], "club": f["club"], "seed": f["seed"],
                                       "features": name, "query": "club sample" if q == "S" else "tournament",
                                       "rank": int((st > own).sum() + 1), "pool": len(others) + 1})
    res = {"ranks": pd.DataFrame(ranks_rows),
           "profiles": pd.DataFrame([{**{k: f[k] for k in ("tournament", "player_id", "player_name", "club", "seed",
                                                            "listed_position", "t_minutes")},
                                      **{f"{q}|{c}": f[q][c] for q in ("T", "S", "R") for c in f["R"].index}} for f in feats])}
    pickle.dump(res, open(path, "wb"))
    return res


def run():
    build_halves()
    print("halves done", flush=True)
    team_networks()
    print("networks done", flush=True)
    context_test()
    print("context done", flush=True)


if __name__ == "__main__":
    run()


# ---------------------------------------------------------------- transfer fees (transfermarkt-datasets transfers.csv.gz)
def tm_transfers() -> pd.DataFrame:
    from panna.market import TM
    T = pd.read_csv(os.path.join(TM, "transfers.csv.gz")).rename(columns={"player_id": "tm_id"})
    T["date"] = pd.to_datetime(T.transfer_date, errors="coerce")
    return T


def with_fees(M: pd.DataFrame) -> pd.DataFrame:
    """Attach the Transfermarkt transfer behind each inferred move: same player, dated between 1 December before the
    window and 31 October of the window year (closest to 1 July). fee = NaN when unknown (often loans), 0 = free."""
    link = pd.read_csv(out("tm_link.csv"))[["player_id", "tm_id"]]
    T = tm_transfers()[["tm_id", "date", "transfer_fee", "from_club_name", "to_club_name"]]
    j = M.reset_index().merge(link, on="player_id").merge(T, on="tm_id")
    lo = pd.to_datetime((j.window - 1).astype(str) + "-12-01")
    hi = pd.to_datetime(j.window.astype(str) + "-10-31")
    j = j[(j.date >= lo) & (j.date <= hi)]
    j["gap"] = (j.date - pd.to_datetime(j.window.astype(str) + "-07-01")).abs()
    j = j.sort_values("gap").drop_duplicates("index").set_index("index")
    out_ = M.copy()
    out_["fee"] = j.transfer_fee.reindex(M.index)
    out_["tm_date"] = j.date.reindex(M.index)
    out_["tm_from"], out_["tm_to"] = j.from_club_name.reindex(M.index), j.to_club_name.reindex(M.index)
    return out_
