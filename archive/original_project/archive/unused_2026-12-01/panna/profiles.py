"""Staged competition-seasons -> one profile per player x club x competition x season ("spell").

    from panna.profiles import build_profiles
    P = build_profiles([("League_Two", "2023-2024")], grid)

Columns
    ids/meta : player_id, player_name, dob, nationality, team_id, team_name, competition, country, tier, season,
               season_start, calendar_year, window (history / main / partial)
    playing time: lineup_minutes (all matches with lineups), event_minutes (usable-event matches only), matches,
               starts, first_date, last_date, main_club (the spell with most minutes of that player's season)
    role     : listed_position / listed_side (minutes-weighted mode over *starts*; '' = never listed), is_gk
    features : *_p90 and ratio stats, action@zone tokens per 90 ("tok:..."), net_* passing-network features, xt_*
               All features are NaN when event_minutes == 0 (no usable events), never 0.
    reliable : outfield, event_minutes >= 900
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from panna.methods import player_network_features, team_graph
from panna.download import fetch
from panna.events import STAGE
from panna.methods import action_values

RELIABLE_MIN = 900
COUNT_COLS = ["actions", "passes", "progressive_passes", "passes_into_final_third", "passes_into_box", "crosses",
              "through_balls", "long_balls", "head_passes", "key_passes", "assists", "shots", "goals", "dribbles",
              "tackles", "aerials", "recoveries", "clearances", "interceptions", "blocks", "fouls", "dispossessed",
              "challenges_lost", "carries", "progressive_carries"]
RATIOS = {"pass_accuracy": ("passes_accurate", "passes"), "avg_pass_length_m": ("pass_length_m_sum", "passes_accurate"),
          "shots_on_target_share": ("shots_on_target", "shots"), "avg_shot_distance_m": ("shot_distance_m_sum", "shots"),
          "dribbles_won_share": ("dribbles_won", "dribbles"), "tackles_won_share": ("tackles_won", "tackles"),
          "aerials_won_share": ("aerials_won", "aerials"), "avg_carry_length_m": ("carry_length_m_sum", "carries"),
          "avg_x": ("x_sum", "actions"), "avg_y": ("y_sum", "actions")}
SUMMARY_COLS = [c + "_p90" for c in COUNT_COLS] + list(RATIOS)
XT_COLS = ["xt_pass_p90", "xt_carry_p90", "xt_received_p90", "xt_positive_moves_p90", "xt_per_move"]


def season_meta(season: str) -> dict:
    start = int(season[:4])
    return {"season_start": start, "calendar_year": "-" not in season,
            "window": "partial" if start >= 2026 else ("main" if start >= 2016 else ("history" if start >= 2010 else "old"))}


def catalog() -> pd.DataFrame:
    c = json.load(open(fetch("opta-catalog.json", quiet=True)))["competitions"]
    return pd.DataFrame([{"competition": k, "name": v["name"], "country": v["country"], "type": v["type"], "tier": v["tier"]}
                         for k, v in c.items()]).set_index("competition")


def xt_per_match(act: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """xT totals per (player, match) from staged actions (string ids; '' = no receiver)."""
    act = act.assign(xt=action_values(act, grid))
    mv = act[act.kind != "shot"]
    by = lambda d: d.groupby(["player_id", "match_id"]).xt.sum()
    out = pd.DataFrame({"xt_pass": by(mv[mv.kind == "pass"]), "xt_carry": by(mv[mv.kind == "carry"]),
                        "xt_positive_moves": (mv.assign(xt=mv.xt > 0)).groupby(["player_id", "match_id"]).xt.sum(),
                        "n_moves": mv.groupby(["player_id", "match_id"]).size()})
    rec = mv[(mv.kind == "pass") & mv.success & (mv.receiver_id != "")]
    rec = rec.assign(player_id=rec.receiver_id).groupby(["player_id", "match_id"]).xt.sum().rename("xt_received")
    return out.join(rec, how="outer").fillna(0)


def _mode_weighted(df: pd.DataFrame, col: str) -> pd.Series:
    d = df[df[col] != ""].groupby(["player_id", "team_id", col]).minutes.sum().reset_index()
    d = d.sort_values("minutes").drop_duplicates(["player_id", "team_id"], keep="last")
    return d.set_index(["player_id", "team_id"])[col]


def comp_season_profiles(comp: str, season: str, grid: np.ndarray | None, networks: bool = True,
                         keep: pd.DataFrame | None = None, net_min: tuple | None = None) -> pd.DataFrame:
    """keep: optional (team_id, match_id) rows; only those team-matches are used (e.g. one half of a season).
    net_min: optional (min_minutes, min_cominutes) for the passing networks (default: the full-season thresholds)."""
    folder = os.path.join(STAGE, comp, season)
    M = pd.read_parquet(os.path.join(folder, "lineups.parquet"))
    if keep is not None:
        M = M.merge(keep[["team_id", "match_id"]].drop_duplicates(), on=["team_id", "match_id"])
    played = M[M.minutes > 0]
    if played.empty:
        return pd.DataFrame()
    has_pm = os.path.exists(os.path.join(folder, "pm.parquet"))
    pm = pd.read_parquet(os.path.join(folder, "pm.parquet")) if has_pm else None
    usable = set(pm.index.get_level_values("match_id")) if has_pm else set()

    g = played.groupby(["player_id", "team_id"])
    S = pd.DataFrame({"player_name": g.player_name.first(), "team_name": g.team_name.first(),
                      "lineup_minutes": g.minutes.sum(), "matches": g.match_id.nunique(), "starts": g.is_starter.sum(),
                      "first_date": g.match_date.min(), "last_date": g.match_date.max()})
    S["event_minutes"] = played[played.match_id.isin(usable)].groupby(["player_id", "team_id"]).minutes.sum()
    S["event_minutes"] = S.event_minutes.fillna(0)
    starts = played[played.is_starter.astype(bool)]
    S["listed_position"] = _mode_weighted(starts, "position")
    S["listed_side"] = _mode_weighted(starts, "position_side")
    S[["listed_position", "listed_side"]] = S[["listed_position", "listed_side"]].fillna("")
    gk = starts.assign(gk=starts.position == "Goalkeeper").groupby(["player_id", "team_id"]).gk.mean()
    S["is_gk"] = (gk.reindex(S.index).fillna(0) >= 0.5) | (S.listed_position == "Goalkeeper")

    if has_pm:
        team_of = played.set_index(["player_id", "match_id"]).team_id
        p = pm.join(team_of, how="inner").groupby(["player_id", "team_id"]).sum()
        p = p.reindex(S.index)
        mins = S.event_minutes.where(S.event_minutes > 0)
        per90 = p.div(mins, axis=0) * 90
        for c in COUNT_COLS:
            S[c + "_p90"] = per90[c] if c in per90 else np.where(mins.notna(), 0.0, np.nan)
        for name, (a, b) in RATIOS.items():
            S[name] = p[a] / p[b].where(p[b] > 0)
        tok = [c for c in p.columns if c.startswith("tok:")]
        S = S.join(per90[tok])
        if grid is not None:
            xm = xt_per_match(pd.read_parquet(os.path.join(folder, "actions.parquet")), grid)
            x = xm.join(team_of, how="inner").groupby(["player_id", "team_id"]).sum().reindex(S.index)
            for c in ["xt_pass", "xt_carry", "xt_received", "xt_positive_moves"]:
                S[c + "_p90"] = 90 * x[c] / mins
            S["xt_per_move"] = (x.xt_pass + x.xt_carry) / x.n_moves.where(x.n_moves > 0)
        if networks:
            E = pd.read_parquet(os.path.join(folder, "edges.parquet"))
            if keep is not None:
                E = E.merge(keep[["team_id", "match_id"]].drop_duplicates(), on=["team_id", "match_id"])
            mu = played[played.match_id.isin(usable)]
            kw = {} if net_min is None else {"min_minutes": net_min[0], "min_cominutes": net_min[1]}
            nets = []
            for t in mu.team_id.unique():
                G, Gd = team_graph(E, mu, t, **kw), team_graph(E, mu, t, directed=True, **kw)
                if G.number_of_edges():
                    nets.append(player_network_features(G, Gd).assign(team_id=t))
            if nets:
                N = pd.concat(nets).rename_axis("player_id").reset_index().set_index(["player_id", "team_id"])
                S = S.join(N)
    S = S.reset_index()
    S["competition"], S["season"] = comp, season
    for k, v in season_meta(season).items():
        S[k] = v
    return S


def finalize(P: pd.DataFrame) -> pd.DataFrame:
    """Add player info, competition info, main club per player-season and the reliability flag."""
    info = pd.read_parquet(fetch("opta_players.parquet", quiet=True), columns=["player_id", "dob", "nationality"])
    P = P.merge(info.drop_duplicates("player_id"), on="player_id", how="left")
    cat = catalog()
    P["country"] = P.competition.map(cat.country)
    P["tier"] = P.competition.map(cat.tier)
    # main club: the player's spell with most lineup minutes in that season (across competitions of the same
    # season label). Calendar-year and split-season labels are kept apart.
    P = P.sort_values(["player_id", "season", "lineup_minutes"], ascending=[True, True, False])
    P["main_club"] = ~P.duplicated(["player_id", "season"])
    P["reliable"] = ~P.is_gk & (P.event_minutes >= RELIABLE_MIN)
    # a token column that nobody produced in some competition-season comes out of the concat as NaN; for a player
    # with usable events that is a true zero count. Players without usable events keep NaN.
    tok = [c for c in P.columns if c.startswith("tok:")]
    has_ev = P.event_minutes > 0
    P.loc[has_ev, tok] = P.loc[has_ev, tok].fillna(0)
    front = ["player_id", "player_name", "dob", "nationality", "team_id", "team_name", "competition", "country", "tier",
             "season", "season_start", "calendar_year", "window", "first_date", "last_date", "lineup_minutes",
             "event_minutes", "matches", "starts", "main_club", "listed_position", "listed_side", "is_gk", "reliable"]
    rest = [c for c in P.columns if c not in front]
    feats = [c for c in SUMMARY_COLS + XT_COLS if c in rest] + sorted(c for c in rest if c.startswith("net_")) \
        + sorted(c for c in rest if c.startswith("tok:"))
    return P[front + feats].reset_index(drop=True)
