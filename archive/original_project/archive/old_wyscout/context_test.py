"""How much of a player's style is the player, and how much is the team?

Test: the same players in a different team. For every club player who played enough minutes at the
World Cup 2018 (or Euro 2016) for his national team, his club matches are split at random into
    S = a small club sample with (at least) the same minutes as his tournament
    R = the rest of his club season (the "target" profile)
and two queries try to find R among all 1,513 club profiles (everyone else's full season + his own R):
    club sample  : S        -> same team, same small sample size        (baseline)
    tournament   : World Cup -> different team, different opponents, same small sample size
The gap between the two is what changes when the team around the player changes. It's computed separately
for each feature group (per-90 summary, zone tokens, passing-network features, xT), so we can see which parts
of the profile belong to the player and which to the team.

    python3 context_test.py
    from context_test import run, feature_retention
    ranks = run()                       # one row per (competition, player, seed, group, query) with the rank of R
    summarise(ranks)                    # top-1 / top-5 / median rank per group and query
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

from features import LEAGUES, OUT, RAW, _to_profiles, event_rows, load_features, minutes_played
from networks import infer_receivers, load_network_features, player_network_features, team_graph
from similarity import standardise
from xt import _per90, actions_from_events, load_xt, per_match_xt

CACHE = os.path.join(OUT, "context")
TOURNAMENTS = {"World_Cup": "World Cup 2018", "European_Championship": "Euro 2016"}
SHORT_NODE_MIN = 90          # network thresholds for short samples (tournament or club sample S)
SHORT_COMIN = 90
MIN_REST = 450               # R must keep at least this many club minutes


# ---------------------------------------------------------------- per-match tables
def tables(name: str, competitions) -> dict:
    """Per (player, match) event counts and xT totals, minutes and pass edges for a set of competitions (cached)."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{name}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    grid = load_xt()[0]                    # the xT grid is always the one fitted on the club data
    mins, counts, xts, edges = [], [], [], []
    for c in competitions:
        matches = json.load(open(os.path.join(RAW, "matches", f"matches_{c}.json")))
        mins.append(minutes_played(matches))
        events = json.load(open(os.path.join(RAW, "events", f"events_{c}.json")))
        agg = defaultdict(float)
        for pid, mid, k, v in event_rows(events):
            agg[(pid, mid, k)] += v
        counts.append(pd.Series(agg))
        edges.append(infer_receivers(events))
        xts.append(per_match_xt(actions_from_events(events), grid))
        print(f"  {c}: {len(matches)} matches, {len(events):,} events")
        del events
    cnt = pd.concat(counts)
    cnt.index.names = ["player_id", "match_id", "feature"]
    T = {"minutes": pd.concat(mins, ignore_index=True), "counts": cnt.unstack("feature").fillna(0),
         "xt": pd.concat(xts), "passes": pd.concat(edges, ignore_index=True)}
    pd.to_pickle(T, path)
    return T


# ---------------------------------------------------------------- one profile from a set of matches
class Profiler:
    def __init__(self):
        F = load_features()
        NF, _ = load_network_features()
        _, XF, _ = load_xt()
        self.P = F.players
        self.summary_cols, self.token_cols = list(F.summary.columns), list(F.tokens.columns)
        self.net_cols, self.xt_cols = list(NF.columns), list(XF.columns)
        self.X = pd.concat([F.summary, F.tokens, NF, XF], axis=1).loc[self.P.index].fillna(0)
        self.groups = {"summary": self.summary_cols, "tokens": self.token_cols, "network": self.net_cols,
                       "xT": self.xt_cols, "summary + tokens": self.summary_cols + self.token_cols,
                       "network + xT": self.net_cols + self.xt_cols, "full profile": list(self.X.columns)}

    def profile(self, T: dict, pid: int, team_id: int, match_ids, short: bool) -> pd.Series:
        match_ids = list(match_ids)
        m = T["minutes"][T["minutes"].match_id.isin(match_ids)]
        minutes = pd.Series({pid: m[m.player_id == pid].minutes.sum()})
        idx = pd.MultiIndex.from_product([[pid], match_ids], names=["player_id", "match_id"])
        c = T["counts"].reindex(idx).fillna(0).groupby(level="player_id").sum()
        s, tok = _to_profiles(c, minutes)
        x = _per90(T["xt"].reindex(idx).fillna(0).groupby(level="player_id").sum(), minutes)
        E = T["passes"][T["passes"].match_id.isin(match_ids)]
        kw = dict(min_minutes=SHORT_NODE_MIN, min_cominutes=SHORT_COMIN) if short else {}
        G = team_graph(E, m, team_id, **kw)
        Gd = team_graph(E, m, team_id, directed=True, **kw)
        nf = player_network_features(G, Gd)
        net = nf.loc[pid] if pid in nf.index else pd.Series(0.0, index=self.net_cols)
        row = pd.concat([s.loc[pid], tok.loc[pid].reindex(self.token_cols).fillna(0), net, x.loc[pid]])
        return row.reindex(self.X.columns).fillna(0)


# ---------------------------------------------------------------- the test
def _rank(query: np.ndarray, target: np.ndarray, others: np.ndarray) -> int:
    """Rank of target among target + others by cosine similarity to query (1 = closest)."""
    u = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    q = u(query)
    return int((u(others) @ q > u(target) @ q).sum() + 1)


def run(min_minutes: float = 180, seeds=(0, 1, 2), tournaments=tuple(TOURNAMENTS)) -> pd.DataFrame:
    pr = Profiler()
    club = tables("club", LEAGUES)
    mean, std = pr.X.mean(), pr.X.std().replace(0, 1)
    Zall = (pr.X - mean) / std
    cm = club["minutes"]
    rows, profiles = [], []
    for comp in tournaments:
        T = tables(comp, [comp])
        tm = T["minutes"][T["minutes"].player_id.isin(pr.P.index)]
        by = tm.groupby(["player_id", "team_id"]).agg(minutes=("minutes", "sum"), matches=("match_id", list))
        by = by.reset_index().sort_values("minutes").drop_duplicates("player_id", keep="last")
        by = by[by.minutes >= min_minutes]
        for _, b in by.iterrows():
            pid = int(b.player_id)
            q_t = pr.profile(T, pid, int(b.team_id), b.matches, short=True)
            team = int(pr.P.team_id[pid])
            mine = cm[(cm.player_id == pid) & (cm.team_id == team)]
            for seed in seeds:
                order = mine.sample(frac=1, random_state=seed)
                take = order.minutes.cumsum().shift(fill_value=0) < b.minutes     # add matches until >= tournament minutes
                S, R = order[take], order[~take]
                if R.minutes.sum() < MIN_REST:
                    continue
                q_s = pr.profile(club, pid, team, S.match_id, short=True)
                tgt = pr.profile(club, pid, team, R.match_id, short=False)
                z = {k: ((v - mean) / std) for k, v in {"tournament": q_t, "club sample": q_s, "target": tgt}.items()}
                if seed == seeds[0]:
                    profiles.append({"competition": comp, "player_id": pid, "tournament_minutes": b.minutes,
                                     "club_sample_minutes": S.minutes.sum(), **{f"{k}": v for k, v in
                                                                                  {"tournament": q_t, "club sample": q_s, "target": tgt}.items()}})
                others = Zall.drop(index=pid)
                for g, cols in pr.groups.items():
                    for q in ("club sample", "tournament"):
                        rows.append({"competition": comp, "player_id": pid, "seed": seed, "group": g, "query": q,
                                     "rank": _rank(z[q][cols].values, z["target"][cols].values, others[cols].values)})
        print(f"  {comp}: {by.player_id.nunique()} players with >= {min_minutes:.0f} min")
    out = pd.DataFrame(rows)
    out.attrs["profiles"] = profiles
    out.attrs["n_candidates"] = len(pr.X)
    return out


def summarise(ranks: pd.DataFrame) -> pd.DataFrame:
    """Top-1 / top-5 rates and median rank per competition x feature group x query (averaged over seeds)."""
    g = ranks.groupby(["competition", "group", "query"])["rank"]
    s = pd.DataFrame({"top1": g.apply(lambda r: (r == 1).mean()), "top5": g.apply(lambda r: (r <= 5).mean()),
                      "median_rank": g.median(), "n_players": ranks.groupby(["competition", "group", "query"]).player_id.nunique()})
    return s.unstack("query")


def feature_retention(ranks: pd.DataFrame, competition: str = "World_Cup") -> pd.DataFrame:
    """Per feature: correlation (across players) between the target R and each query.
    retention = corr(target, tournament) / corr(target, club sample): ~1 = belongs to the player, ~0 = to the team."""
    P = [p for p in ranks.attrs["profiles"] if p["competition"] == competition]
    tgt = pd.DataFrame([p["target"] for p in P])
    rows = {}
    for q in ("club sample", "tournament"):
        Q = pd.DataFrame([p[q] for p in P])
        rows[q] = pd.Series({c: np.corrcoef(tgt[c], Q[c])[0, 1] if tgt[c].std() > 0 and Q[c].std() > 0 else np.nan
                             for c in tgt.columns})
    out = pd.DataFrame(rows).rename(columns={"club sample": "corr_club_sample", "tournament": "corr_tournament"})
    out["retention"] = out.corr_tournament / out.corr_club_sample
    return out


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 200)
    print(summarise(r).round(3))
