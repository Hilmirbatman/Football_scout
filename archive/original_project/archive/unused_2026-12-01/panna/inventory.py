"""What each league-season actually contains.

One row per competition x season (2010 on), combining
    the release index (opta-manifest): matches indexed, matches flagged as having events / lineups
    the staged lineups and events (qc.json): matches with lineups, with any events, with *usable* events
        (both teams >= 100 player-attributed passes with valid start and end), players with minutes and with a
        listed position, pitch-orientation checks, receiver and carry checks
    the profiles: reliable outfield spells (>= 900 event minutes) and distinct reliable players
and a 'features' column saying what can actually be built.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from panna.download import fetch
from panna.events import STAGE
from panna.profiles import catalog, season_meta


def coverage_table(comps: list[str], P: pd.DataFrame | None = None) -> pd.DataFrame:
    man = pd.read_parquet(fetch("opta-manifest.parquet", quiet=True))
    man = man[man.competition.isin(comps)]
    m = man.groupby(["competition", "season"]).agg(indexed_matches=("match_id", "nunique"),
                                                   flagged_events=("has_match_events", "sum"),
                                                   flagged_lineups=("has_lineups", "sum")).reset_index()
    qcs = []
    for c in comps:
        d = os.path.join(STAGE, c)
        if os.path.isdir(d):
            for s in os.listdir(d):
                f = os.path.join(d, s, "qc.json")
                if os.path.exists(f):
                    qcs.append(json.load(open(f)))
    q = pd.DataFrame(qcs)
    cov = m.merge(q, on=["competition", "season"], how="outer")
    cov = cov[cov.season.str[:4].str.isdigit() & (cov.season.str[:4].astype(int) >= 2010)]
    meta = pd.DataFrame([season_meta(s) for s in cov.season], index=cov.index)
    cov = pd.concat([cov, meta], axis=1)
    cat = catalog()
    cov.insert(0, "country", cov.competition.map(cat.country))
    if P is not None and len(P):
        r = P[P.reliable].groupby(["competition", "season"]).agg(reliable_spells=("player_id", "size"),
                                                                  reliable_players=("player_id", "nunique"))
        cov = cov.merge(r.reset_index(), on=["competition", "season"], how="left")
    for c in ["indexed_matches", "flagged_events", "flagged_lineups", "lineup_matches", "event_matches", "usable_matches",
              "players_with_minutes", "players_with_listed_position", "reliable_spells", "reliable_players", "duplicate_matches"]:
        if c in cov:
            cov[c] = cov[c].fillna(0).astype(int)
    cov["usable_share_of_lineup_matches"] = (cov.usable_matches / cov.lineup_matches.replace(0, np.nan)).round(3)

    def features(r):
        if r.usable_matches == 0:
            return "lineups only (minutes, listed positions)" if r.lineup_matches > 0 else "index only"
        f = ["per-90 summary", "zone tokens", "xT", "passing network"]
        if r.get("y_status", "") != "checked":
            f.append("(left/right assumed)")
        return ", ".join(f)
    cov["features"] = cov.apply(features, axis=1)
    cols = ["country", "competition", "season", "season_start", "calendar_year", "window", "indexed_matches",
            "flagged_events", "lineup_matches", "event_matches", "usable_matches", "usable_share_of_lineup_matches",
            "duplicate_matches", "players_with_minutes", "players_with_listed_position", "reliable_spells",
            "reliable_players", "share_passes_valid_start_end", "share_shots_x_gt_50", "raw_mean_y_left_minus_right",
            "y_status", "share_completed_passes_with_receiver", "median_gap_pass_end_to_receiver_m", "events_note", "features"]
    return cov[[c for c in cols if c in cov]].sort_values(["country", "competition", "season"]).reset_index(drop=True)
