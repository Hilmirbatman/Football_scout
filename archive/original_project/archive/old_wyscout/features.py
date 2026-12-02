"""Wyscout 2017/18 events -> per-player playing-style features.

    python3 features.py          # builds data/processed/ (~2-3 min), then loads in seconds

    from features import load_features
    F = load_features()
    F.players      # one row per player: name, team, league, role, foot, height, minutes
    F.summary      # dense, interpretable per-90 stats (passes, progressive passes, dribbles, ...)
    F.tokens       # sparse per-90 counts of "<action>@<zone>" (e.g. "Cross@att_left"); also usable as sets for MinHash
    F.halves       # the same features computed separately on the team's odd- and even-numbered matches
                   #   (index = (player_id, half), half in {"A", "B"}): for the stability test

Design choices (argue for these in the report):
- Only the five domestic leagues (1,826 matches); the World Cup and Euro are left out so each profile is one club season.
- Everything is per 90 minutes, so substitutes and starters are comparable.
- Minutes come from line-ups and substitutions (base 90 minutes per match; red cards are not subtracted).
- Players need >= MIN_MINUTES in total (and per half for the halves) to get a profile.
- Wyscout coordinates are already in the attacking direction of the acting team (x: own goal 0 -> opponent goal 100).
  y: 0 -> 100 is taken as left -> right of the attacking team (checked in the notebook with known left-backs).
"""
from __future__ import annotations

import codecs
import json
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "wyscout")
OUT = os.path.join(HERE, "data", "processed")
LEAGUES = ["England", "Spain", "Italy", "Germany", "France"]
MIN_MINUTES = 900          # ~10 full matches
MIN_MINUTES_HALF = 450

# Wyscout tag ids used below
GOAL, ASSIST, KEY_PASS, ACCURATE, NOT_ACCURATE, WON, INTERCEPTION, SLIDING = 101, 301, 302, 1801, 1802, 703, 1401, 2101

# Actions kept for the zone tokens (event subtypes that describe *style*; set pieces and fouls are dropped)
TOKEN_ACTIONS = {
    "Simple pass", "High pass", "Head pass", "Smart pass", "Cross", "Launch",
    "Ground attacking duel", "Ground defending duel", "Ground loose ball duel", "Air duel",
    "Touch", "Clearance", "Acceleration", "Shot",
}


def fix_text(s: str) -> str:
    """Wyscout names contain literal '\\u00e9'-style escapes."""
    return codecs.decode(s, "unicode_escape") if "\\u" in s else s


def zone(x: float, y: float) -> str:
    third = "def" if x < 100 / 3 else ("mid" if x < 200 / 3 else "att")
    lane = "left" if y < 100 / 3 else ("centre" if y < 200 / 3 else "right")
    return f"{third}_{lane}"


def dist_to_goal(x, y):
    """Distance in metres to the centre of the opponent goal (pitch ~105 x 68 m)."""
    return np.hypot((100 - x) * 1.05, (50 - y) * 0.68)


# ---------------------------------------------------------------- minutes
def minutes_played(matches: list[dict]) -> pd.DataFrame:
    rows = []
    for m in matches:
        for team_id, td in m["teamsData"].items():
            f = td["formation"]
            on = {p["playerId"]: 0 for p in f["lineup"]}
            off = {}
            for s in f.get("substitutions") or []:
                if not isinstance(s, dict):
                    continue
                minute = min(max(int(s["minute"]), 0), 90)
                off[s["playerOut"]] = minute
                on[s["playerIn"]] = minute
            for pid, start in on.items():
                end = off.get(pid, 90)
                rows.append((m["wyId"], int(team_id), pid, start, end, end - start))
    df = pd.DataFrame(rows, columns=["match_id", "team_id", "player_id", "on", "off", "minutes"])
    df = df[df.minutes > 0].copy()
    # half of the season, by team: the team's 1st, 3rd, 5th ... match is half A, the 2nd, 4th ... half B.
    # (Defined per team, so the per-player features and the team passing networks use the same matches.)
    k = df.groupby("team_id").match_id.rank(method="dense").astype(int)
    df["half"] = np.where(k % 2 == 1, "A", "B")
    return df


# ---------------------------------------------------------------- per-event features
def event_rows(events: list[dict]):
    """Yield (player_id, match_id, feature_name, value) for every event."""
    for e in events:
        pid = e["playerId"]
        if not pid:
            continue
        tags = {t["id"] for t in e["tags"]}
        sub = e["subEventName"]
        pos = e["positions"]
        x0, y0 = pos[0]["x"], pos[0]["y"]
        mid = e["matchId"]
        ok = ACCURATE in tags

        if sub in TOKEN_ACTIONS:
            yield pid, mid, f"tok:{sub}@{zone(x0, y0)}", 1.0

        name = e["eventName"]
        if name == "Pass":
            yield pid, mid, "passes", 1.0
            yield pid, mid, "passes_accurate", float(ok)
            if len(pos) > 1 and ok:
                x1, y1 = pos[1]["x"], pos[1]["y"]
                if dist_to_goal(x1, y1) <= 0.75 * dist_to_goal(x0, y0) and x1 > 50:
                    yield pid, mid, "progressive_passes", 1.0
                if x0 < 200 / 3 <= x1:
                    yield pid, mid, "passes_into_final_third", 1.0
                if x1 >= 84 and 19 <= y1 <= 81:
                    yield pid, mid, "passes_into_box", 1.0
                yield pid, mid, "pass_length_m_sum", float(np.hypot((x1 - x0) * 1.05, (y1 - y0) * 0.68))
            if sub == "Cross":
                yield pid, mid, "crosses", 1.0
            if sub == "Smart pass":
                yield pid, mid, "smart_passes", 1.0
            if sub in ("Launch", "High pass"):
                yield pid, mid, "long_balls", 1.0
            if KEY_PASS in tags:
                yield pid, mid, "key_passes", 1.0
            if ASSIST in tags:
                yield pid, mid, "assists", 1.0
        elif name == "Shot" or sub in ("Free kick shot", "Penalty"):
            yield pid, mid, "shots", 1.0
            yield pid, mid, "shots_on_target", float(ok)
            yield pid, mid, "shot_distance_m_sum", float(dist_to_goal(x0, y0))
            if GOAL in tags:
                yield pid, mid, "goals", 1.0
        elif name == "Duel":
            kind = {"Ground attacking duel": "dribbles", "Ground defending duel": "tackles",
                    "Air duel": "aerials", "Ground loose ball duel": "loose_ball_duels"}[sub]
            yield pid, mid, kind, 1.0
            yield pid, mid, kind + "_won", float(WON in tags)
            if SLIDING in tags:
                yield pid, mid, "sliding_tackles", 1.0
        elif sub == "Clearance":
            yield pid, mid, "clearances", 1.0
        elif sub == "Acceleration":
            yield pid, mid, "accelerations", 1.0
        elif name == "Foul":
            yield pid, mid, "fouls", 1.0
        if INTERCEPTION in tags:
            yield pid, mid, "interceptions", 1.0
        yield pid, mid, "actions", 1.0
        yield pid, mid, "x_sum", float(x0)
        yield pid, mid, "y_sum", float(y0)


def _to_profiles(counts: pd.DataFrame, minutes: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """counts: index player_id, columns feature names (raw totals). Returns (summary, tokens) per 90."""
    c = counts.fillna(0)
    per90 = c.div(minutes.loc[c.index], axis=0) * 90
    tok_cols = [k for k in c.columns if k.startswith("tok:")]
    tokens = per90[tok_cols].rename(columns=lambda k: k[4:])

    s = pd.DataFrame(index=c.index)
    for col in ["actions", "passes", "progressive_passes", "passes_into_final_third", "passes_into_box", "crosses",
                "smart_passes", "long_balls", "key_passes", "assists", "shots", "goals", "dribbles", "tackles",
                "aerials", "loose_ball_duels", "sliding_tackles", "clearances", "interceptions", "accelerations", "fouls"]:
        s[col + "_p90"] = per90.get(col, 0.0)

    def ratio(a, b):
        return (c.get(a, 0) / c.get(b, 0).replace(0, np.nan)).fillna(0)
    s["pass_accuracy"] = ratio("passes_accurate", "passes")
    s["avg_pass_length_m"] = ratio("pass_length_m_sum", "passes_accurate")
    s["shots_on_target_share"] = ratio("shots_on_target", "shots")
    s["avg_shot_distance_m"] = ratio("shot_distance_m_sum", "shots")
    for d in ["dribbles", "tackles", "aerials"]:
        s[d + "_won_share"] = ratio(d + "_won", d)
    s["avg_x"] = ratio("x_sum", "actions")      # where on the pitch the player acts (0 own goal, 100 opponent goal)
    s["avg_y"] = ratio("y_sum", "actions")      # 0 left, 100 right
    return s, tokens


def build():
    os.makedirs(OUT, exist_ok=True)
    players = pd.DataFrame(json.load(open(os.path.join(RAW, "players.json"))))
    teams = pd.DataFrame(json.load(open(os.path.join(RAW, "teams.json"))))
    team_name = dict(zip(teams.wyId, teams.name.map(fix_text)))

    mins, ev_rows, match_league = [], [], {}
    for lg in LEAGUES:
        matches = json.load(open(os.path.join(RAW, "matches", f"matches_{lg}.json")))
        for m in matches:
            match_league[m["wyId"]] = lg
        mins.append(minutes_played(matches))
        events = json.load(open(os.path.join(RAW, "events", f"events_{lg}.json")))
        agg = defaultdict(float)
        for pid, mid, k, v in event_rows(events):
            agg[(pid, mid, k)] += v
        ev_rows.append(pd.Series(agg))
        print(f"  {lg}: {len(matches)} matches, {len(events):,} events")
        del events

    minutes = pd.concat(mins, ignore_index=True)
    long = pd.concat(ev_rows)
    long.index.names = ["player_id", "match_id", "feature"]
    per_match = long.unstack("feature").fillna(0)          # (player, match) x feature

    # main team / league per player = where they played the most minutes
    minutes["league"] = minutes.match_id.map(match_league)
    tot = minutes.groupby("player_id").minutes.sum()
    main = minutes.groupby(["player_id", "team_id", "league"]).minutes.sum().reset_index() \
        .sort_values("minutes").drop_duplicates("player_id", keep="last").set_index("player_id")

    p = players.set_index("wyId")
    info = pd.DataFrame({
        "name": (p.firstName.map(fix_text) + " " + p.lastName.map(fix_text)).str.strip(),
        "short_name": p.shortName.map(fix_text),
        "role": p.role.map(lambda r: r["code2"]),
        "foot": p.foot,
        "height": p.height,
        "birth_date": p.birthDate,
    })
    info = info.join(main[["team_id", "league"]], how="inner")
    info["team"] = info.team_id.map(team_name)
    info["minutes"] = tot
    info["matches"] = minutes.groupby("player_id").match_id.nunique()
    info = info[(info.minutes >= MIN_MINUTES) & (info.role != "GK")]   # goalkeepers need their own features
    info.index.name = "player_id"

    # full-season profiles
    counts = per_match.groupby(level="player_id").sum().reindex(info.index)
    summary, tokens = _to_profiles(counts, info.minutes)

    # split-half profiles: the team's odd- vs even-numbered matches (see minutes_played)
    mm = minutes[minutes.player_id.isin(info.index)].copy()
    half_of = dict(zip(zip(mm.player_id, mm.match_id), mm.half))
    pm = per_match[per_match.index.get_level_values("player_id").isin(info.index)]
    halves_key = [half_of.get(ix, None) for ix in pm.index]
    pm = pm.assign(_half=halves_key).dropna(subset=["_half"])
    h_counts = pm.groupby([pm.index.get_level_values("player_id"), "_half"]).sum()
    h_counts.index.names = ["player_id", "half"]
    h_min = mm.groupby(["player_id", "half"]).minutes.sum()
    keep = h_min.groupby("player_id").min() >= MIN_MINUTES_HALF
    h_min = h_min[h_min.index.get_level_values("player_id").isin(keep[keep].index)]
    h_counts = h_counts.reindex(h_min.index)
    hs, ht = _to_profiles(h_counts, h_min)
    halves = hs.join(ht)

    # average action position and name of *every* player with events (incl. goalkeepers and short-minute players),
    # used to draw passing networks
    tot_all = per_match.groupby(level="player_id")[["x_sum", "y_sum", "actions"]].sum()
    positions = pd.DataFrame({"avg_x": tot_all.x_sum / tot_all.actions, "avg_y": tot_all.y_sum / tot_all.actions})
    positions["short_name"] = p.shortName.map(fix_text).reindex(positions.index)
    positions["role"] = p.role.map(lambda r: r["code2"]).reindex(positions.index)
    positions.index.name = "player_id"
    positions.to_parquet(os.path.join(OUT, "positions.parquet"))

    info.to_parquet(os.path.join(OUT, "players.parquet"))
    summary.to_parquet(os.path.join(OUT, "summary.parquet"))
    tokens.to_parquet(os.path.join(OUT, "tokens.parquet"))
    halves.to_parquet(os.path.join(OUT, "halves.parquet"))
    minutes.to_parquet(os.path.join(OUT, "minutes.parquet"))
    print(f"done: {len(info):,} outfield players with >= {MIN_MINUTES} min; "
          f"{summary.shape[1]} summary features, {tokens.shape[1]} zone tokens; "
          f"{len(keep[keep]):,} players with both halves >= {MIN_MINUTES_HALF} min")


@dataclass
class Features:
    players: pd.DataFrame
    summary: pd.DataFrame
    tokens: pd.DataFrame
    halves: pd.DataFrame
    minutes: pd.DataFrame

    def find(self, text: str) -> pd.DataFrame:
        """Look up players by (part of) their name."""
        m = self.players.name.str.contains(text, case=False) | self.players.short_name.str.contains(text, case=False)
        return self.players[m]


def load_features() -> Features:
    if not os.path.exists(os.path.join(OUT, "halves.parquet")):
        build()
    r = lambda n: pd.read_parquet(os.path.join(OUT, n + ".parquet"))
    return Features(r("players"), r("summary"), r("tokens"), r("halves"), r("minutes"))


if __name__ == "__main__":
    build()
