"""Match-level models: expected goals (xG), match outcome prediction from lineups, and player impact.

    python3 -m panna.matches shots      # extract every shot with its tags from the raw events (~10 min, cached)
    python3 -m panna.matches all        # xG model, match table, Elo, features, outcome models, player impact

Steps
1. Shots: types 13-16 (miss, post, saved, goal) from the raw events of the 37 leagues with events, 2016-2025, with
   distance and angle to goal and Opta's tags: header, penalty, direct free kick, corner, set piece, fast break,
   big chance. Own goals are kept for the score but not used to fit xG.
2. xG: logistic regression (interpretable) and gradient boosting, fitted on seasons starting <= 2023, tested on
   2024-2025 shots (log loss, AUC, calibration); team xG per match = sum of shot xG (penalties included).
3. Matches: opta_fixtures (home/away, final score) + staged lineups (starting XI, minutes) + team xG.
4. Pre-match features only: Elo (sequential, per team), rolling xG for/against over the last 10 matches, lineup
   strength (sum of the starters' Transfermarkt values before the match; sum of their adjusted plus-minus ratings
   fitted on earlier seasons), lineup continuity.
5. Outcome models (home win / draw / away win), train <= 2023, validation 2024, test 2025:
   class frequencies, Elo-only multinomial logistic, gradient boosting on all features, and a neural network that
   learns an embedding for every player and represents a team as the average embedding of its starting XI.
6. Player impact: ridge-regularised adjusted plus-minus on xG difference per 90 (match level, minutes-weighted),
   and a lineup-swap test (replace a team's best starter by an average squad player).
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

from panna.download import CACHE, PROCESSED, RAW, export, fetch
from panna.events import STAGE

SHOTS = os.path.join(CACHE, "processed", "shots.parquet")
GOAL_TYPES = [13, 14, 15, 16]
Q = {"header": "15", "penalty": "9", "direct_fk": "26", "corner": "25", "set_piece": "24", "fast_break": "23",
     "big_chance": "214", "own_goal": "28", "left_foot": "72", "right_foot": "20", "regular_play": "22",
     "assisted": "29", "blocked": "82"}
TRAIN_MAX, VAL, TEST = 2023, 2024, 2025


def leagues() -> list[str]:
    cov = pd.read_csv(os.path.join(PROCESSED, "coverage_all.csv"))
    return sorted(cov[(cov.window == "main") & (cov.usable_matches >= 100)].competition.unique())


# ---------------------------------------------------------------- 1. shots
def extract_shots(force: bool = False) -> pd.DataFrame:
    if os.path.exists(SHOTS) and not force:
        return pd.read_parquet(SHOTS)
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    parts = []
    for comp in leagues():
        t = time.time()
        d = ds.dataset(fetch(f"events_{comp}.parquet", quiet=True))
        tab = d.to_table(columns=["match_id", "type_id", "player_id", "team_id", "minute", "second", "period_id", "x",
                                  "y", "qualifier_json", "season"],
                         filter=pc.field("type_id").isin(GOAL_TYPES))
        E = tab.to_pandas()
        E = E[E.season.str[:4].astype(int).between(2016, 2025)]
        q = E.qualifier_json.fillna("")
        for k, code in Q.items():
            E[k] = q.str.contains(f'"{code}":', regex=False)
        E["competition"] = comp
        parts.append(E.drop(columns=["qualifier_json"]))
        print(f"  {comp}: {len(E):,} shots ({time.time() - t:.0f} s)", flush=True)
    S = pd.concat(parts, ignore_index=True)
    S["goal"] = S.type_id == 16
    # geometry (x towards goal 0-100, y 0-100; goal centre at (100, 50); 105 x 68 m pitch)
    dx = (100 - S.x) * 1.05
    dy = (S.y - 50) * 0.68
    S["distance_m"] = np.hypot(dx, dy)
    post = 7.32 / 2
    a1, a2 = np.arctan2(dy - post, dx), np.arctan2(dy + post, dx)
    S["angle"] = np.abs(a2 - a1)                             # opening angle of the goal mouth (radians)
    S["season_start"] = S.season.str[:4].astype(int)
    os.makedirs(os.path.dirname(SHOTS), exist_ok=True)
    S.to_parquet(SHOTS)
    return S


XG_FEATURES = ["distance_m", "angle", "header", "penalty", "direct_fk", "corner", "set_piece", "fast_break",
               "big_chance", "left_foot", "right_foot", "assisted"]


def xg_model(S: pd.DataFrame, seed: int = 0) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss, roc_auc_score
    S = S[~S.own_goal & S.x.notna()].copy()
    X = S[XG_FEATURES].astype(float).copy()
    X["log_distance"] = np.log1p(S.distance_m)
    X["distance_sq"] = S.distance_m ** 2 / 100
    tr = (S.season_start <= TRAIN_MAX).values
    te = (S.season_start >= VAL).values
    y = S.goal.values
    lr = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=seed).fit(X[tr], y[tr])
    res = {}
    base = np.full(te.sum(), y[tr].mean())
    for name, p in {"base rate": base, "logistic regression": lr.predict_proba(X[te])[:, 1],
                    "gradient boosting": gb.predict_proba(X[te])[:, 1]}.items():
        res[name] = {"log_loss": log_loss(y[te], p), "auc": roc_auc_score(y[te], p) if np.std(p) > 0 else 0.5,
                     "mean_pred": float(p.mean()), "goal_rate": float(y[te].mean()), "n": int(te.sum())}
    p_te = gb.predict_proba(X[te])[:, 1]
    cal = pd.DataFrame({"p": p_te, "y": y[te]})
    cal["bin"] = pd.qcut(cal.p, 10, duplicates="drop")
    calib = cal.groupby("bin", observed=True).agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    coefs = pd.Series(lr.coef_[0], index=X.columns)
    S["xg"] = gb.predict_proba(X)[:, 1]
    return {"table": pd.DataFrame(res).T, "calibration": calib, "logit_coefs": coefs, "shots": S, "model": gb}


# ---------------------------------------------------------------- 3. matches
def match_table(shots_xg: pd.DataFrame, all_shots: pd.DataFrame) -> pd.DataFrame:
    F = pd.read_parquet(fetch("opta_fixtures.parquet", quiet=True))
    F = F[F.competition.isin(leagues()) & (F.match_status == "Played")].copy()
    F["season_start"] = F.season.str[:4].astype(int)
    F = F[F.season_start.between(2016, 2025)]
    F["date"] = pd.to_datetime(F.match_date.str[:10], errors="coerce")
    F["hg"], F["ag"] = pd.to_numeric(F.home_score, errors="coerce"), pd.to_numeric(F.away_score, errors="coerce")
    F = F.dropna(subset=["hg", "ag"])
    F["result"] = np.select([F.hg > F.ag, F.hg == F.ag], ["H", "D"], "A")
    xg = shots_xg.groupby(["match_id", "team_id"]).xg.sum()
    has_shots = set(all_shots.match_id)
    F["home_xg"] = [xg.get((m, t), 0.0) if m in has_shots else np.nan for m, t in zip(F.match_id, F.home_team_id)]
    F["away_xg"] = [xg.get((m, t), 0.0) if m in has_shots else np.nan for m, t in zip(F.match_id, F.away_team_id)]
    return F.sort_values("date").reset_index(drop=True)


def lineups_all() -> pd.DataFrame:
    parts = []
    for comp in leagues():
        for s in sorted(os.listdir(os.path.join(STAGE, comp))):
            f = os.path.join(STAGE, comp, s, "lineups.parquet")
            if s[:4].isdigit() and 2016 <= int(s[:4]) <= 2025 and os.path.exists(f):
                parts.append(pd.read_parquet(f, columns=["match_id", "team_id", "player_id", "is_starter", "minutes",
                                                         "position"]))
    L = pd.concat(parts, ignore_index=True)
    return L[L.minutes > 0]


# ---------------------------------------------------------------- 4. pre-match features
def elo(F: pd.DataFrame, k: float = 20.0, home_adv: float = 60.0) -> pd.DataFrame:
    """Sequential Elo per team (all leagues, one pass in date order). Returns pre-match ratings."""
    R = {}
    he, ae = np.empty(len(F)), np.empty(len(F))
    for i, (h, a, hg, ag) in enumerate(zip(F.home_team_id.values, F.away_team_id.values, F.hg.values, F.ag.values)):
        rh, ra = R.get(h, 1500.0), R.get(a, 1500.0)
        he[i], ae[i] = rh, ra
        exp_h = 1 / (1 + 10 ** ((ra - rh - home_adv) / 400))
        s = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        g = np.log1p(abs(hg - ag)) + 1                          # goal-difference multiplier
        R[h], R[a] = rh + k * g * (s - exp_h), ra - k * g * (s - exp_h)
    return pd.DataFrame({"home_elo": he, "away_elo": ae}, index=F.index)


def rolling_form(F: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Mean xG for and against over each team's previous n matches (strictly before the match)."""
    long = pd.concat([
        pd.DataFrame({"i": F.index, "date": F.date, "team": F.home_team_id, "xf": F.home_xg, "xa": F.away_xg,
                      "gf": F.hg, "ga": F.ag}),
        pd.DataFrame({"i": F.index, "date": F.date, "team": F.away_team_id, "xf": F.away_xg, "xa": F.home_xg,
                      "gf": F.ag, "ga": F.hg})]).sort_values(["team", "date", "i"])
    g = long.groupby("team")
    for c in ["xf", "xa", "gf", "ga"]:
        long[f"r_{c}"] = g[c].transform(lambda s: s.shift(1).rolling(n, min_periods=3).mean())
    long["n_prev"] = g.cumcount()
    h = long.merge(F[["home_team_id"]], left_on="i", right_index=True)
    home = h[h.team == h.home_team_id].set_index("i")
    a = long.merge(F[["away_team_id"]], left_on="i", right_index=True)
    away = a[a.team == a.away_team_id].set_index("i")
    out = pd.DataFrame(index=F.index)
    for c in ["r_xf", "r_xa", "r_gf", "r_ga"]:
        out[f"home_{c}"], out[f"away_{c}"] = home[c].reindex(F.index), away[c].reindex(F.index)
    return out


def rapm(F: pd.DataFrame, L: pd.DataFrame, train_mask: np.ndarray, alpha: float = 50.0, target: str = "xg"):
    """Match-level adjusted plus-minus. For each match: y = (home - away) xG (or goals), each player enters with
    +minutes/90 (home) or -minutes/90 (away); plus a home-advantage intercept. Ridge (alpha) shrinks players with
    little data towards 0 (= average). Returns per-player rating = xG difference per 90 he adds vs average."""
    from scipy import sparse
    from sklearn.linear_model import Ridge
    M = F[train_mask]
    if target == "xg":
        M = M.dropna(subset=["home_xg", "away_xg"])
        y = (M.home_xg - M.away_xg).values
    else:
        y = (M.hg - M.ag).values
    mi = {m: i for i, m in enumerate(M.match_id)}
    l = L[L.match_id.isin(mi)].merge(M[["match_id", "home_team_id"]], on="match_id")
    sign = np.where(l.team_id == l.home_team_id, 1.0, -1.0)
    players = pd.Index(l.player_id.unique())
    X = sparse.csr_matrix((sign * l.minutes.values / 90, (l.match_id.map(mi).values, players.get_indexer(l.player_id))),
                          shape=(len(M), len(players)))
    r = Ridge(alpha=alpha, fit_intercept=True).fit(X, y)
    n_min = l.groupby("player_id").minutes.sum().reindex(players).values
    return pd.DataFrame({"rating": r.coef_, "minutes": n_min}, index=players), float(r.intercept_)


def lineup_features(F: pd.DataFrame, L: pd.DataFrame, ratings: dict, value_lookup) -> pd.DataFrame:
    """ratings: {season_start: Series(player -> rating)}, each fitted only on seasons before that season."""
    st = L[L.is_starter].copy()
    st["season_start"] = st.match_id.map(F.set_index("match_id").season_start)
    st["rating"] = 0.0
    for yr, R in ratings.items():
        m = (st.season_start == yr).values
        st.loc[m, "rating"] = st.player_id[m].map(R).fillna(0.0).values
    st["log_value"] = value_lookup(st)
    st = st.merge(F[["match_id", "home_team_id"]], on="match_id")
    st["side"] = np.where(st.team_id == st.home_team_id, "home", "away")
    agg = st.groupby(["match_id", "side"]).agg(xi_rating=("rating", "sum"), xi_rating_max=("rating", "max"),
                                               xi_value=("log_value", "mean"), xi_value_max=("log_value", "max"),
                                               xi_n=("player_id", "size")).unstack("side")
    agg.columns = [f"{s}_{c}" for c, s in agg.columns]
    # continuity: share of starters who also started the team's previous match
    # the highest-rated starter of each side (used by the swap test)
    best = st.sort_values("rating").drop_duplicates(["match_id", "side"], keep="last")
    bb = best.set_index(["match_id", "side"])[["player_id", "rating", "log_value"]].unstack("side")
    bb.columns = [f"{s}_best_{c}" for c, s in bb.columns]
    agg = agg.join(bb)
    st = st.sort_values("date")
    prev, cont = {}, {}
    order = st.drop_duplicates(["match_id", "team_id"])[["match_id", "team_id", "date", "side"]].sort_values("date")
    sets = st.groupby(["match_id", "team_id"]).player_id.agg(set)
    for m, t, side in zip(order.match_id, order.team_id, order.side):
        s = sets[(m, t)]
        cont[(m, side)] = len(s & prev[t]) / max(len(s), 1) if t in prev else np.nan
        prev[t] = s
    c = pd.Series(cont).unstack()
    c.columns = [f"{x}_continuity" for x in c.columns]
    return agg.join(c)


def value_lookup_factory():
    """log Transfermarkt value of a player at the latest valuation before each match date (NaN if unknown)."""
    from panna.market import tm_values
    # the reported match-model results (notebooks 09-10) were built with the first link version; keep it for
    # reproducibility (tm_link.csv is the improved link used from notebook 11 on)
    v1 = os.path.join(PROCESSED, "tm_link_v1.csv")
    link = pd.read_csv(v1 if os.path.exists(v1) else os.path.join(PROCESSED, "tm_link.csv"))
    V = tm_values()[["tm_id", "date", "market_value_in_eur"]].dropna().sort_values("date")
    V = V[V.market_value_in_eur > 0].merge(link[["player_id", "tm_id"]], on="tm_id")
    V["log_value"] = np.log(V.market_value_in_eur)

    def lookup(st: pd.DataFrame) -> np.ndarray:
        q = st[["player_id", "date"]].reset_index().sort_values("date")
        m = pd.merge_asof(q, V[["player_id", "date", "log_value"]].sort_values("date"), on="date", by="player_id",
                          direction="backward", tolerance=pd.Timedelta(days=400))
        return m.set_index("index").log_value.reindex(st.index).values
    return lookup


# ---------------------------------------------------------------- 5. outcome models
FEATURES = ["elo_diff", "home_r_xf", "home_r_xa", "away_r_xf", "away_r_xa", "home_r_gf", "home_r_ga", "away_r_gf",
            "away_r_ga", "home_xi_rating", "away_xi_rating", "xi_rating_diff", "home_xi_value", "away_xi_value",
            "xi_value_diff", "home_xi_value_max", "away_xi_value_max", "home_continuity", "away_continuity"]


def scores(y: np.ndarray, P: np.ndarray) -> dict:
    """y in {0: H, 1: D, 2: A}; P n x 3 probabilities."""
    from sklearn.metrics import log_loss
    Y = np.eye(3)[y]
    rps = np.mean(np.sum((np.cumsum(P, 1) - np.cumsum(Y, 1))[:, :2] ** 2, 1) / 2)   # ranked probability score
    return {"log_loss": float(log_loss(y, P, labels=[0, 1, 2])), "rps": float(rps),
            "accuracy": float(np.mean(P.argmax(1) == y)), "brier": float(np.mean(np.sum((P - Y) ** 2, 1))), "n": int(len(y))}


class LineupNet:
    """Neural lineup model (PyTorch): every player has a learned 32-d embedding; a team = mean of its starting XI's
    embeddings (+ an 'unknown player' embedding for players not seen in training). An MLP takes
    [home team, away team, home - away, elo_diff] and outputs H/D/A probabilities. Early stopping on validation."""

    FORM = ["elo_diff", "home_r_xf", "home_r_xa", "away_r_xf", "away_r_xa"]

    def __init__(self, dim=8, hidden=64, lr=5e-4, epochs=30, weight_decay=1e-2, seed=0):
        # settings chosen on the 2024 validation season among 4 tried: (16, 2e-3, 1e-3), (8, 5e-4, 1e-2),
        # (16, 3e-4, 5e-2), (4, 1e-3, 1e-1)
        self.dim, self.hidden, self.lr, self.epochs, self.wd, self.seed = dim, hidden, lr, epochs, weight_decay, seed

    def _tensors(self, M, XI):
        import torch
        H = np.array([XI.get((m, h), []) for m, h in zip(M.match_id, M.home_team_id)], dtype=object)
        A = np.array([XI.get((m, a), []) for m, a in zip(M.match_id, M.away_team_id)], dtype=object)

        def pad(lists):
            out = np.zeros((len(lists), 11), dtype=np.int64)
            for i, l in enumerate(lists):
                ids = [self.vocab.get(p, 1) for p in l][:11]
                out[i, :len(ids)] = ids
            return torch.tensor(out)
        f = M[self.FORM].astype(float).values.copy()
        f[:, 0] /= 400.0
        el = torch.tensor(np.nan_to_num(f), dtype=torch.float32)
        return pad(H), pad(A), el

    def fit(self, M_tr, y_tr, M_va, y_va, XI):
        import torch
        import torch.nn as nn
        torch.manual_seed(self.seed)
        seen = pd.Series([p for m, h, a in zip(M_tr.match_id, M_tr.home_team_id, M_tr.away_team_id)
                          for p in XI.get((m, h), []) + XI.get((m, a), [])]).value_counts()
        self.vocab = {p: i + 2 for i, p in enumerate(seen[seen >= 5].index)}      # 0 = padding, 1 = unknown
        n = len(self.vocab) + 2
        dim, hid = self.dim, self.hidden

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.emb = nn.Embedding(n, dim, padding_idx=0)
                s.mlp = nn.Sequential(nn.Linear(3 * dim + len(LineupNet.FORM), hid), nn.ReLU(), nn.Dropout(0.3),
                                      nn.Linear(hid, 3))

            def team(s, ids):
                e = s.emb(ids)
                mask = (ids > 0).float().unsqueeze(-1)
                return (e * mask).sum(1) / mask.sum(1).clamp(min=1)

            def forward(s, h, a, el):
                th, ta = s.team(h), s.team(a)
                return s.mlp(torch.cat([th, ta, th - ta, el], 1))
        self.net = Net()
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        h, a, el = self._tensors(M_tr, XI)
        yt = torch.tensor(y_tr)
        lossf = nn.CrossEntropyLoss()
        best, best_state, self.history, bad = 1e9, None, [], 0
        if M_va is not None:
            hv, av, ev = self._tensors(M_va, XI)
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(yt))
            for i in range(0, len(perm), 512):
                b = perm[i:i + 512]
                opt.zero_grad()
                loss = lossf(self.net(h[b], a[b], el[b]), yt[b])
                loss.backward()
                opt.step()
            if M_va is None:
                continue
            self.net.eval()
            with torch.no_grad():
                vl = float(lossf(self.net(hv, av, ev), torch.tensor(y_va)))
            self.history.append(vl)
            if vl < best - 1e-4:
                best, best_state, bad = vl, {k: v.clone() for k, v in self.net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 5:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    def predict_proba(self, M, XI):
        import torch
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(*self._tensors(M, XI)), 1).numpy()


def outcome_models(F: pd.DataFrame, XI: dict, seed: int = 0) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    y = F.result.map({"H": 0, "D": 1, "A": 2}).values
    tr = F.season_start.between(2017, TRAIN_MAX).values & F.home_r_xf.notna().values
    va = (F.season_start == VAL).values
    te = (F.season_start == TEST).values
    trva = tr | va                               # final models are refitted on train + validation before the test
    res, preds = {}, {}

    def evaluate(name, fit_pred):
        Pv, Pt = fit_pred()
        res[name] = {"validation": scores(y[va], Pv), "test": scores(y[te], Pt)}
        preds[name] = Pt

    freq = np.bincount(y[tr], minlength=3) / tr.sum()
    freq_f = np.bincount(y[trva], minlength=3) / trva.sum()
    evaluate("class frequencies", lambda: (np.tile(freq, (va.sum(), 1)), np.tile(freq_f, (te.sum(), 1))))
    Xe = F[["elo_diff"]].values / 400

    def elo_fit():
        m = LogisticRegression(max_iter=1000).fit(Xe[tr], y[tr])
        mf = LogisticRegression(max_iter=1000).fit(Xe[trva], y[trva])
        return m.predict_proba(Xe[va]), mf.predict_proba(Xe[te])
    evaluate("Elo (logistic)", elo_fit)
    X = F[FEATURES].astype(float)

    models = {}

    def gb_fit(cols):
        def f():
            kw = dict(max_iter=300, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)
            m = HistGradientBoostingClassifier(**kw).fit(X[cols][tr], y[tr])
            mf = HistGradientBoostingClassifier(**kw).fit(X[cols][trva], y[trva])
            models[len(cols)] = mf
            return m.predict_proba(X[cols][va]), mf.predict_proba(X[cols][te])
        return f
    no_lineup = [c for c in FEATURES if "xi_" not in c and "continuity" not in c]
    evaluate("gradient boosting: Elo + form", gb_fit(no_lineup))
    evaluate("gradient boosting: + lineup (ratings, values)", gb_fit(FEATURES))

    def nn_fit():
        net = LineupNet(seed=seed).fit(F[tr], y[tr], F[va], y[va], XI)
        best_ep = int(np.argmin(net.history)) + 1
        res["_nn_epochs"] = best_ep
        Pv = net.predict_proba(F[va], XI)
        final = LineupNet(seed=seed, epochs=best_ep).fit(F[trva], y[trva], None, None, XI)
        return Pv, final.predict_proba(F[te], XI)
    evaluate("neural lineup model (player embeddings)", nn_fit)
    out = {"table": {k: v for k, v in res.items() if not k.startswith("_")}, "test_preds": preds, "y_test": y[te],
           "test_index": np.where(te)[0], "nn_epochs": res.get("_nn_epochs"), "gb_lineup": models[len(FEATURES)]}
    # paired bootstrap of log-loss differences on the test season
    rng = np.random.default_rng(0)
    from sklearn.metrics import log_loss
    yt = y[te]
    ll = {k: -np.log(np.clip(P[np.arange(len(yt)), yt], 1e-12, 1)) for k, P in preds.items()}
    comp = {}
    ref = ll["Elo (logistic)"]
    for k, v in ll.items():
        if k == "Elo (logistic)":
            continue
        d = v - ref
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        comp[k] = (float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    out["vs_elo"] = comp
    return out


def swap_test(F: pd.DataFrame, model, idx: np.ndarray) -> pd.DataFrame:
    """How much does ONE player change a match? In every test-season match, the home team's highest-rated starter
    (by adjusted plus-minus fitted on earlier seasons) is replaced by an average player: rating 0 and the mean
    log-value of the other ten starters. Recompute the lineup gradient-boosting model's probabilities and the
    expected points (3 x P(win) + P(draw)) for the home team."""
    M = F.iloc[idx].copy()
    X0 = M[FEATURES].astype(float)
    X1 = X0.copy()
    r = M.home_best_rating.fillna(0)
    v = M.home_best_log_value
    X1["home_xi_rating"] = X0.home_xi_rating - r
    X1["xi_rating_diff"] = X1.home_xi_rating - X0.away_xi_rating
    n = M.home_xi_n.fillna(11)
    others = (X0.home_xi_value * n - v) / (n - 1)
    X1["home_xi_value"] = np.where(v.notna(), others, X0.home_xi_value)       # replacement = mean of the other ten
    X1["xi_value_diff"] = X1.home_xi_value - X0.away_xi_value
    X1["home_xi_value_max"] = np.where(v.notna() & (v >= X0.home_xi_value_max - 1e-9), np.nan, X0.home_xi_value_max)
    P0, P1 = model.predict_proba(X0), model.predict_proba(X1)
    M["xpts_with"] = 3 * P0[:, 0] + P0[:, 1]
    M["xpts_without"] = 3 * P1[:, 0] + P1[:, 1]
    M["delta_xpts"] = M.xpts_with - M.xpts_without
    M["delta_pwin"] = P0[:, 0] - P1[:, 0]
    return M[["match_id", "date", "competition", "home_team", "away_team", "home_best_player_id", "home_best_rating",
              "delta_pwin", "delta_xpts"]]


STAGE1 = os.path.join(CACHE, "processed", "matches_stage1.pkl")


def run() -> dict:
    import pickle
    t0 = time.time()
    S = extract_shots()
    if os.path.exists(STAGE1):
        xg_res, F, L, n_shots = pickle.load(open(STAGE1, "rb"))
    else:
        xg = xg_model(S)
        F = match_table(xg["shots"], S)
        L = lineups_all()
        L = L[L.match_id.isin(F.match_id)]
        F = F[F.match_id.isin(L.match_id)].reset_index(drop=True)
        E = elo(F)
        F["home_elo"], F["away_elo"] = E.home_elo.values, E.away_elo.values
        F["elo_diff"] = F.home_elo - F.away_elo
        F = F.join(rolling_form(F))
        xg_res = {k: v for k, v in xg.items() if k not in ("shots", "model")}
        n_shots = len(S)
        pickle.dump((xg_res, F, L, n_shots), open(STAGE1, "wb"))
    print(f"  stage 1 ready: {len(F):,} matches ({time.time() - t0:.0f} s)", flush=True)
    # player ratings for lineup features: the ratings used in season s are fitted on seasons < s only (no match is
    # ever described by ratings that were fitted on its own result). 2016 has no earlier data -> rating 0.
    ratings = {}
    for yr in range(2017, TEST + 1):
        ratings[yr], _ = rapm(F, L, (F.season_start < yr).values)
        ratings[yr] = ratings[yr].rating
        print(f"  ratings for {yr} fitted on earlier seasons", flush=True)
    R_train, home_adv = rapm(F, L, (F.season_start <= TRAIN_MAX).values)
    F["date"] = pd.to_datetime(F.date)
    Lm = L.merge(F[["match_id", "date"]], on="match_id")
    vl = value_lookup_factory()
    LF = lineup_features(F, Lm, ratings, vl)
    F = F.merge(LF, left_on="match_id", right_index=True, how="left")
    F["xi_rating_diff"] = F.home_xi_rating - F.away_xi_rating
    F["xi_value_diff"] = F.home_xi_value - F.away_xi_value
    XI = Lm[Lm.is_starter].groupby(["match_id", "team_id"]).player_id.agg(list).to_dict()
    om = outcome_models(F, XI)
    # player impact (final ratings use every season up to the validation year, never the test season)
    R_all, _ = rapm(F, L, (F.season_start <= VAL).values)
    R_goals, _ = rapm(F, L, (F.season_start <= VAL).values, target="goals")
    sw = swap_test(F, om["gb_lineup"], om["test_index"])
    names = pd.read_parquet(fetch("opta_players.parquet", quiet=True), columns=["player_id", "player_name"]).drop_duplicates("player_id").set_index("player_id").player_name
    sw["player"] = sw.home_best_player_id.map(names)
    for R in (R_all,):
        R["player"] = R.index.map(names)
    om = {k: v for k, v in om.items() if k != "gb_lineup"}
    out = {"xg": xg_res, "matches": F, "outcome": om, "swap": sw,
           "rapm_train": R_train, "rapm": R_all, "rapm_goals": R_goals, "home_adv_xg": home_adv,
           "counts": {"shots": n_shots, "matches": len(F), "lineup_rows": len(L), "runtime_s": round(time.time() - t0)}}
    return out


if __name__ == "__main__":
    import pickle
    if len(sys.argv) > 1 and sys.argv[1] == "shots":
        S = extract_shots(force=True)
        print(len(S), "shots;", S.goal.mean().round(3), "goal rate")
    else:
        r = run()
        pickle.dump({k: v for k, v in r.items()}, open(os.path.join(PROCESSED, "match_results.pkl"), "wb"))
        print(r["counts"])
        print(r["xg"]["table"].round(4))
        print(pd.DataFrame({k: v["test"] for k, v in r["outcome"]["table"].items()}).T.round(4))
        print(r["outcome"]["vs_elo"])
