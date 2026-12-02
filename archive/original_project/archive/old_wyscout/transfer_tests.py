"""Moneyball and replacement tests on the 2018-19 transfers, using the full player profile.

    from transfer_tests import load_all, cheaper_alternatives, value_model, replacement_test
    D = load_all()                                # profiles, similarity matrix, market values, transfer links
    cheaper_alternatives(D, player_id, max_share=0.25, k=5)
    V = value_model(D)                            # expected market value from style + context; residual = under/over-valued
    R = replacement_test(D)                       # did clubs buy players similar to the ones they sold?
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from features import load_features
from market_values import load_market_values
from networks import load_network_features
from similarity import standardise
from transfers import load_links
from xt import load_xt


@dataclass
class Data:
    players: pd.DataFrame
    Z: pd.DataFrame            # standardised full profile (per-90 + tokens + network + xT)
    sim: np.ndarray            # cosine similarity between players (diagonal = -inf)
    mv: pd.DataFrame           # market values (2017-2020)
    links: pd.DataFrame        # transfers 2018-19 matched to Wyscout players
    age: pd.Series             # age on 1 July 2018

    def pct_rank(self, a: int, b: int) -> float:
        """Share of all players more similar to a than b is (0 = b is a's closest match)."""
        i = self.Z.index.get_loc(a)
        return float((self.sim[i] > self.sim[i, self.Z.index.get_loc(b)]).mean())


def load_all() -> Data:
    F = load_features()
    NF, _ = load_network_features()
    _, XF, _ = load_xt()
    P = F.players
    X = pd.concat([F.summary, F.tokens, NF, XF], axis=1).loc[P.index].fillna(0)
    Z = standardise(X)
    U = Z.values / np.linalg.norm(Z.values, axis=1, keepdims=True)
    sim = U @ U.T
    np.fill_diagonal(sim, -np.inf)
    age = (pd.Timestamp("2018-07-01") - pd.to_datetime(P.birth_date)).dt.days / 365.25
    return Data(P, Z, sim, load_market_values().reindex(P.index), load_links(), age)


# ---------------------------------------------------------------- moneyball
def cheaper_alternatives(D: Data, pid: int, price: float | None = None, max_share: float = 0.25, k: int = 5,
                         same_role: bool = True) -> pd.DataFrame:
    """The k most similar players whose 2018 market value is at most max_share of `price`
    (default price: the player's own 2018 market value)."""
    price = price if price is not None else D.mv.market_value_2018.get(pid)
    i = D.Z.index.get_loc(pid)
    s = pd.Series(D.sim[i], index=D.Z.index)
    ok = D.mv.market_value_2018 <= max_share * price
    if same_role:
        ok &= D.players.role == D.players.role[pid]
    top = s[ok].nlargest(k).index
    return pd.DataFrame({"player": D.players.short_name[top], "team": D.players.team[top],
                         "age": D.age[top].round(0).astype(int),
                         "market_value_2018_m": (D.mv.market_value_2018[top] / 1e6).round(1),
                         "similarity": s[top].round(3)})


def value_model(D: Data, k: int = 10) -> pd.DataFrame:
    """Expected log10 market value (2018) from:
         style  = mean log value of the k most similar players (by full profile)
         context = mean log value of players in the same league x role x age band, plus age, age^2 and log minutes
    fitted by least squares. Also fits a context-only model, so we can see what style adds.
    Returns per player: actual, expected (both models), residuals and later growth."""
    lmv = np.log10(D.mv.market_value_2018)
    nn = np.argsort(-D.sim, axis=1)[:, :k]
    style = pd.Series(np.nanmean(lmv.values[nn], axis=1), index=D.Z.index)
    band = pd.cut(D.age, [0, 21, 24, 27, 30, 45])
    grp = lmv.groupby([D.players.league, D.players.role, band], observed=True).transform("mean")
    d = pd.DataFrame({"y": lmv, "style": style, "group": grp, "age": D.age, "log_min": np.log(D.players.minutes)}).dropna()

    def fit(cols):
        A = np.c_[np.ones(len(d)), d[cols].values, d.age.values ** 2]
        b, *_ = np.linalg.lstsq(A, d.y.values, rcond=None)
        pred = A @ b
        return pred, 1 - np.var(d.y.values - pred) / np.var(d.y.values)

    pred_full, r2_full = fit(["style", "group", "age", "log_min"])
    pred_ctx, r2_ctx = fit(["group", "age", "log_min"])
    out = d.assign(expected=pred_full, expected_context_only=pred_ctx,
                   residual=d.y - pred_full, residual_context_only=d.y - pred_ctx)
    for y in (2019, 2020):
        out[f"growth_{y}"] = np.log10(D.mv[f"market_value_{y}"].reindex(out.index) / D.mv.market_value_2018.reindex(out.index))
    out.attrs.update(r2_full=r2_full, r2_context=r2_ctx,
                     r2_style_only=1 - np.var(d.y - d["style"]) / np.var(d.y))
    return out


# ---------------------------------------------------------------- replacement test
def replacement_test(D: Data, n_sim: int = 500, seed: int = 0, min_fee: float = 0.0) -> pd.DataFrame:
    """For every player a club sold (fee >= min_fee) in a window where the same club also bought players:
       real   = percentile rank of the club's most similar purchase (0 = the closest player of all 1,513)
       random = the same, for the same number of purchases drawn at random from *other* clubs' purchases
    Returns one row per sold player, with the club's best match and n_sim random draws (column 'random_draws')."""
    rng = np.random.default_rng(seed)
    L = D.links
    rows = []
    for (season, club), sold in L.groupby(["season", "from_club"]):
        buys = L[(L.season == season) & (L.to_club == club)].player_id.unique()
        others = L[(L.season == season) & (L.to_club != club)].player_id.unique()
        for _, s in sold[sold.fee_eur.fillna(0) >= min_fee].drop_duplicates("player_id").iterrows():
            b = [x for x in buys if x != s.player_id]
            if not b:
                continue
            ranks = {x: D.pct_rank(s.player_id, x) for x in b}
            best = min(ranks, key=ranks.get)
            o = np.array([x for x in others if x != s.player_id])
            draws = [min(D.pct_rank(s.player_id, x) for x in rng.choice(o, len(b), replace=False)) for _ in range(n_sim)]
            rows.append({"season": season, "club": club, "sold": D.players.short_name[s.player_id],
                         "fee_m": s.fee_eur / 1e6, "n_buys": len(b), "best_buy": D.players.short_name[best],
                         "best_buy_pct": ranks[best], "random_draws": np.array(draws)})
    return pd.DataFrame(rows)
