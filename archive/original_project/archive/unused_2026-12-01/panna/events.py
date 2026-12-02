"""Opta-style events from the pannadata release -> per (player, match) tables for one competition-season.

    from panna.events import stage_season
    qc = stage_season("League_Two", "2023-2024")      # writes data/pannadata/stage/League_Two/2023-2024/*.parquet

What is written (one folder per competition-season, under $PANNA_CACHE/stage/):
    lineups.parquet   one row per (match, player): team, listed position/side, starter, on/off minute, minutes
    pm.parquet        per (player, match) event counts (summary counts + action@zone tokens), usable matches only
    edges.parquet     completed open-play passes per (match, team, passer, receiver)
    actions.parquet   passes, carries and shots with start/end (for fitting / applying the xT grid)
    qc.json           what the season actually contains (see inventory.py)

Conventions (checked per competition-season, never assumed silently):
    x: 0 = own goal line, 100 = opponent goal line, in the acting team's attacking direction.
       Checked with shots: the share of shots with x > 50 must be high; otherwise x is flipped (and flagged).
    y: 0 = left touchline, 100 = right (from the attacking team's view), the convention of the Wyscout pipeline.
       Opta's raw y runs the other way; the direction is decided from the data: players listed on the Left side
       must have a smaller mean y than players listed on the Right.
    Units: 0-100 on both axes; metres use a 105 x 68 m pitch (features.dist_to_goal).
A match is *usable* for features only if both teams have >= MIN_PASSES_TEAM player-attributed passes with valid
start and end coordinates. Events from other matches are not used, and their minutes are not counted in the per-90
denominators, so missing events never become zeros.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from panna.methods import dist_to_goal
from panna.download import CACHE, fetch

STAGE = os.path.join(CACHE, "stage")
MIN_PASSES_TEAM = 100
MAX_GAP_S = 10

# Opta F24 event type names, as listed in socceraction (Decroos et al., KDD 2019):
# https://github.com/ML-KULeuven/socceraction/blob/master/socceraction/data/opta/loader.py (_eventtypesdf)
OPTA_TYPES = {
    1: "pass", 2: "offside pass", 3: "take on", 4: "foul", 5: "out", 6: "corner awarded", 7: "tackle",
    8: "interception", 9: "turnover", 10: "save", 11: "claim", 12: "clearance", 13: "miss", 14: "post",
    15: "attempt saved", 16: "goal", 17: "card", 18: "player off", 19: "player on", 20: "player retired",
    21: "player returns", 22: "player becomes goalkeeper", 23: "goalkeeper becomes player", 24: "condition change",
    25: "official change", 27: "start delay", 28: "end delay", 30: "end", 32: "start", 34: "team set up",
    35: "player changed position", 36: "player changed jersey number", 37: "collection end", 38: "temp_goal",
    39: "temp_attempt", 40: "formation change", 41: "punch", 42: "good skill", 43: "deleted event", 44: "aerial",
    45: "challenge", 47: "rescinded card", 49: "ball recovery", 50: "dispossessed", 51: "error",
    52: "keeper pick-up", 53: "cross not claimed", 54: "smother", 55: "offside provoked", 56: "shield ball opp",
    57: "foul throw in", 58: "penalty faced", 59: "keeper sweeper", 60: "chance missed", 61: "ball touch",
    63: "temp_save", 64: "resume", 65: "contentious referee decision", 66: "possession data", 67: "50/50",
    68: "referee drop ball", 69: "failed to block", 70: "injury time announcement", 71: "coach setup",
    72: "caught offside", 73: "other ball contact", 74: "blocked pass", 75: "delayed start", 76: "early end",
    77: "player off pitch", 78: "temp card", 79: "coverage interruption", 80: "drop of ball", 81: "obstacle",
    83: "attempted tackle", 84: "deleted after review"}

ACTION_TYPES = {1, 2, 3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 41, 42, 44, 45, 49, 50, 51, 52, 54, 61, 74}
SHOT_TYPES = {13, 14, 15, 16}
SETPIECE_Q = ("5", "6", "107", "124", "279")       # free kick, corner, throw-in, goal kick, kick-off
TOKEN_KINDS = ["Pass", "LongBall", "Cross", "HeadPass", "ThroughBall", "Carry", "TakeOn", "Shot", "Tackle",
               "Interception", "Clearance", "Aerial", "Recovery", "Block"]
EVENT_COLS = ["match_id", "type_id", "player_id", "team_id", "minute", "second", "x", "y", "end_x", "end_y",
              "outcome", "period_id", "qualifier_json"]
LINEUP_COLS = ["match_id", "match_date", "player_id", "player_name", "team_id", "team_name", "position",
               "position_side", "is_starter", "minutes_played", "sub_on_minute", "sub_off_minute"]


def has_q(q: pd.Series, key: str) -> np.ndarray:
    """Qualifier present (keys are written as "key": in the JSON string)."""
    return q.str.contains(f'"{key}":', regex=False).to_numpy()


def zone(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    third = np.where(x < 100 / 3, "def", np.where(x < 200 / 3, "mid", "att"))
    lane = np.where(y < 100 / 3, "left", np.where(y < 200 / 3, "centre", "right"))
    return np.char.add(np.char.add(third.astype(str), "_"), lane.astype(str))


# ---------------------------------------------------------------- reading
def read_events(comp: str, season: str) -> pd.DataFrame:
    path = fetch(f"events_{comp}.parquet", quiet=True)
    t = ds.dataset(path).to_table(filter=pc.field("season") == season, columns=EVENT_COLS)
    return t.to_pandas()


_LINEUPS = None


def read_lineups(comp: str, season: str) -> pd.DataFrame:
    global _LINEUPS
    path = fetch("opta_lineups.parquet", quiet=True)
    if _LINEUPS is None or _LINEUPS[0] != comp:
        t = ds.dataset(path).to_table(filter=pc.field("competition") == comp, columns=LINEUP_COLS + ["season"])
        _LINEUPS = (comp, t.to_pandas())
    L = _LINEUPS[1]
    return L[L.season == season].drop(columns="season").copy()


def minutes_table(L: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, player): on/off minute and minutes (0 for unused substitutes), deduplicated."""
    L = L.copy()
    L["minutes"] = L.minutes_played.fillna(0)
    L["on"] = np.where(L.is_starter, 0.0, L.sub_on_minute.fillna(0))
    L["off"] = np.where(L.sub_off_minute.fillna(0) > 0, L.sub_off_minute, L.on + L.minutes)
    L["position"] = L.position.fillna("").replace({"Substitute": ""})
    L["position_side"] = L.position_side.fillna("")
    L.loc[~L.is_starter.astype(bool), ["position", "position_side"]] = ""   # a substitute's role is not listed
    L["match_date"] = pd.to_datetime(L.match_date.str.rstrip("Z"), errors="coerce")
    L = L.sort_values("minutes", ascending=False).drop_duplicates(["match_id", "player_id"])
    return L[["match_id", "match_date", "team_id", "team_name", "player_id", "player_name", "is_starter", "position",
              "position_side", "on", "off", "minutes"]].reset_index(drop=True)


# ---------------------------------------------------------------- orientation
def orientation(E: pd.DataFrame, M: pd.DataFrame) -> dict:
    """Decide x and y direction from the data (see module docstring)."""
    valid = E.x.notna() & ~((E.x == 0) & (E.y == 0))
    shots = E[valid & E.type_id.isin(SHOT_TYPES)]
    x_share = float((shots.x > 50).mean()) if len(shots) else np.nan
    side = M[M.is_starter.astype(bool) & M.position_side.isin(["Left", "Right"]) & (M.position != "Goalkeeper")]
    ev = E[valid & (E.player_id.fillna("") != "")][["match_id", "player_id", "y"]]
    j = ev.merge(side[["match_id", "player_id", "position_side"]], on=["match_id", "player_id"])
    m = j.groupby("position_side").y.mean()
    diff = float(m.get("Left", np.nan) - m.get("Right", np.nan))
    if np.isnan(diff) or abs(diff) < 5:
        y_flip, y_status = True, "assumed (Opta convention; too few wide players to check)"
    else:
        y_flip, y_status = diff > 0, "checked"
    return {"shots_checked": int(len(shots)), "share_shots_x_gt_50": x_share, "x_flip": bool(x_share < 0.5) if len(shots) else False,
            "raw_mean_y_left_minus_right": diff, "y_flip": bool(y_flip), "y_status": y_status}


# ---------------------------------------------------------------- core
def season_tables(E: pd.DataFrame, M: pd.DataFrame) -> tuple[dict, dict]:
    """E: raw events of one competition-season, M: minutes_table. Returns (tables, qc)."""
    qc = {"event_rows": int(len(E)), "event_matches": int(E.match_id.nunique())}
    E = E.copy()
    E["player_id"] = E.player_id.fillna("")
    E["qualifier_json"] = E.qualifier_json.fillna("")
    E["valid"] = E.x.notna() & E.y.notna() & ~((E.x == 0) & (E.y == 0))
    E["end_valid"] = E.end_x.notna() & E.end_y.notna() & ~((E.end_x == 0) & (E.end_y == 0))
    o = orientation(E, M)
    qc.update(o)
    if o["x_flip"]:
        E["x"], E["end_x"] = 100 - E.x, 100 - E.end_x
    if o["y_flip"]:
        E["y"], E["end_y"] = 100 - E.y, 100 - E.end_y

    # usable matches: both teams have enough player-attributed passes with valid start and end
    P = E[(E.type_id == 1) & (E.player_id != "")]
    qc["passes_player_attributed"] = int(len(P))
    qc["share_passes_valid_start_end"] = float((P.valid & P.end_valid).mean()) if len(P) else np.nan
    ok = P[P.valid & P.end_valid].groupby(["match_id", "team_id"]).size().groupby("match_id").agg(["min", "size"])
    usable = set(ok.index[(ok["min"] >= MIN_PASSES_TEAM) & (ok["size"] == 2)])
    usable &= set(M.match_id)                                  # need lineups for minutes
    qc["usable_matches"] = len(usable)
    if not usable:
        return {}, qc

    E = E[E.match_id.isin(usable)]
    E["t"] = E.minute * 60 + E.second
    E = E.sort_values(["match_id", "period_id", "t"], kind="stable")
    A = E[E.type_id.isin(ACTION_TYPES) & (E.player_id != "") & E.valid].reset_index(drop=True)
    q = A.qualifier_json
    is_pass = (A.type_id == 1).to_numpy()
    setpiece = np.zeros(len(A), bool)
    for k in SETPIECE_Q:
        setpiece |= has_q(q, k)
    open_pass = is_pass & ~setpiece
    success = (A.outcome == 1).to_numpy()
    own_goal = has_q(q, "28")
    is_shot = A.type_id.isin(SHOT_TYPES).to_numpy() & ~own_goal
    goal = is_shot & (A.type_id == 16).to_numpy()

    # next action in the same match period (any team)
    g = A.groupby(["match_id", "period_id"], sort=False)
    nxt = {c: g[c].shift(-1) for c in ["team_id", "player_id", "t", "x", "y", "type_id"]}
    nxt_setpiece = pd.Series(setpiece).groupby([A.match_id, A.period_id], sort=False).shift(-1).fillna(False).to_numpy(bool)
    dt = (nxt["t"] - A.t).to_numpy()
    same_team = (nxt["team_id"] == A.team_id).to_numpy()
    close = same_team & (dt <= MAX_GAP_S)

    # receiver of a completed pass = player of the team's next action, if it's a different player
    receiver = np.where(is_pass & success & close & (nxt["player_id"] != A.player_id).to_numpy() & nxt["player_id"].notna().to_numpy(),
                        nxt["player_id"].fillna("").to_numpy(), "")
    A["receiver_id"] = receiver
    # sanity: how close is a completed pass's end to the receiver's next action start?
    rec = receiver != ""
    gap = np.hypot((A.end_x.to_numpy() - nxt["x"].to_numpy()) * 1.05, (A.end_y.to_numpy() - nxt["y"].to_numpy()) * 0.68)
    qc["share_completed_passes_with_receiver"] = float(rec[is_pass & success].mean()) if (is_pass & success).any() else np.nan
    qc["median_gap_pass_end_to_receiver_m"] = float(np.nanmedian(gap[rec])) if rec.any() else np.nan

    # carries (SPADL rule): between consecutive actions of the same team within 10 s, the next actor moved the ball
    # from where the previous action ended to where his action starts (3-60 m)
    end_x = np.where(is_pass, A.end_x, A.x)
    end_y = np.where(is_pass, A.end_y, A.y)
    prev_ok = (~is_pass | success) & ~A.type_id.isin(SHOT_TYPES).to_numpy()
    cd = np.hypot((nxt["x"].to_numpy() - end_x) * 1.05, (nxt["y"].to_numpy() - end_y) * 0.68)
    carry = close & prev_ok & ~nxt_setpiece & (cd >= 3) & (cd <= 60) & nxt["player_id"].notna().to_numpy()
    C = pd.DataFrame({"match_id": A.match_id[carry].to_numpy(), "player_id": nxt["player_id"][carry].to_numpy(),
                      "team_id": A.team_id[carry].to_numpy(),
                      "x0": end_x[carry], "y0": end_y[carry], "x1": nxt["x"][carry].to_numpy(), "y1": nxt["y"][carry].to_numpy()})

    # ---------------- per-event features
    x0, y0, x1, y1 = A.x.to_numpy(), A.y.to_numpy(), A.end_x.to_numpy(), A.end_y.to_numpy()
    acc = open_pass & success
    d0, d1 = dist_to_goal(x0, y0), dist_to_goal(x1, y1)
    plen = np.hypot((x1 - x0) * 1.05, (y1 - y0) * 0.68)
    t = A.type_id.to_numpy()
    keyp = is_pass & has_q(q, "210")                  # Opta key pass (pass leading to a shot), incl. set pieces
    # assist: key pass whose team's next shot (within 10 s) is a goal
    shot_rows = np.flatnonzero(is_shot)
    nxt_shot = np.searchsorted(shot_rows, np.arange(len(A)), side="right")
    nxt_shot_idx = np.where(nxt_shot < len(shot_rows), shot_rows[np.minimum(nxt_shot, len(shot_rows) - 1)], -1)
    valid_ns = nxt_shot_idx >= 0
    ns = np.where(valid_ns, nxt_shot_idx, 0)
    assist = keyp & valid_ns & goal[ns] & (A.match_id.to_numpy()[ns] == A.match_id.to_numpy()) \
        & (A.team_id.to_numpy()[ns] == A.team_id.to_numpy()) & (A.t.to_numpy()[ns] - A.t.to_numpy() <= MAX_GAP_S)
    on_target = is_shot & ((t == 16) | ((t == 15) & ~has_q(q, "82")))
    F = pd.DataFrame({
        "player_id": A.player_id, "match_id": A.match_id,
        "actions": 1.0, "x_sum": x0, "y_sum": y0,
        "passes": open_pass, "passes_accurate": acc,
        "progressive_passes": acc & (d1 <= 0.75 * d0) & (x1 > 50),
        "passes_into_final_third": acc & (x0 < 200 / 3) & (x1 >= 200 / 3),
        "passes_into_box": acc & (x1 >= 83) & (y1 >= 21.1) & (y1 <= 78.9),
        "pass_length_m_sum": np.where(acc, plen, 0.0),
        "crosses": open_pass & has_q(q, "2"), "through_balls": open_pass & has_q(q, "4"),
        "long_balls": open_pass & has_q(q, "1"), "head_passes": open_pass & has_q(q, "3"),
        "key_passes": keyp, "assists": assist,
        "shots": is_shot, "shots_on_target": on_target, "goals": goal,
        "shot_distance_m_sum": np.where(is_shot, d0, 0.0),
        "dribbles": t == 3, "dribbles_won": (t == 3) & success,
        "tackles": t == 7, "tackles_won": (t == 7) & success,
        "aerials": t == 44, "aerials_won": (t == 44) & success,
        "recoveries": t == 49, "clearances": t == 12, "interceptions": t == 8, "blocks": t == 74,
        "dispossessed": t == 50, "challenges_lost": t == 45,
    })
    num = F.columns.drop(["player_id", "match_id"])
    F[num] = F[num].astype(float)
    pm = F.groupby(["player_id", "match_id"])[list(num)].sum()

    # fouls committed (type 4, outcome 0) are not ball actions, count them separately
    fo = E[(E.type_id == 4) & (E.outcome == 0) & (E.player_id != "")].groupby(["player_id", "match_id"]).size().rename("fouls")
    # carries
    clen = np.hypot((C.x1 - C.x0) * 1.05, (C.y1 - C.y0) * 0.68)
    cprog = (dist_to_goal(C.x1.to_numpy(), C.y1.to_numpy()) <= 0.75 * dist_to_goal(C.x0.to_numpy(), C.y0.to_numpy())) & (C.x1 > 50)
    cf = pd.DataFrame({"player_id": C.player_id, "match_id": C.match_id, "carries": 1.0,
                       "progressive_carries": cprog.astype(float), "carry_length_m_sum": clen})
    cf = cf.groupby(["player_id", "match_id"]).sum()
    pm = pm.join(cf, how="outer").join(fo, how="outer").fillna(0)

    # zone tokens
    kind = np.select([open_pass & has_q(q, "2"), open_pass & has_q(q, "4"), open_pass & has_q(q, "3"),
                      open_pass & has_q(q, "1"), open_pass, t == 3, is_shot, t == 7, t == 8, t == 12, t == 44, t == 49, t == 74],
                     ["Cross", "ThroughBall", "HeadPass", "LongBall", "Pass", "TakeOn", "Shot", "Tackle", "Interception",
                      "Clearance", "Aerial", "Recovery", "Block"], "")
    keep = kind != ""
    tok = pd.DataFrame({"player_id": A.player_id[keep].to_numpy(), "match_id": A.match_id[keep].to_numpy(),
                        "tok": np.char.add(np.char.add(kind[keep].astype(str), "@"), zone(x0[keep], y0[keep]))})
    ctok = pd.DataFrame({"player_id": C.player_id, "match_id": C.match_id,
                         "tok": np.char.add("Carry@", zone(C.x0.to_numpy(), C.y0.to_numpy()))})
    tok = pd.concat([tok, ctok]).groupby(["player_id", "match_id", "tok"]).size().unstack("tok", fill_value=0)
    tok.columns = ["tok:" + c for c in tok.columns]
    pm = pm.join(tok, how="outer").fillna(0).astype("float32")

    # pass edges
    ed = A[(receiver != "") & open_pass].groupby(["match_id", "team_id", "player_id", "receiver_id"]).size().rename("passes").reset_index()

    # actions for xT: open-play passes, carries, non-penalty shots
    pen = has_q(q, "9")
    mv = open_pass & A.end_valid.to_numpy()
    sh = is_shot & ~pen
    act = pd.concat([
        pd.DataFrame({"match_id": A.match_id[mv], "player_id": A.player_id[mv], "receiver_id": A.receiver_id[mv],
                      "team_id": A.team_id[mv], "kind": "pass", "success": success[mv], "goal": False,
                      "x0": x0[mv], "y0": y0[mv], "x1": x1[mv], "y1": y1[mv]}),
        C.assign(receiver_id="", kind="carry", success=True, goal=False),
        pd.DataFrame({"match_id": A.match_id[sh], "player_id": A.player_id[sh], "receiver_id": "",
                      "team_id": A.team_id[sh], "kind": "shot", "success": False, "goal": goal[sh],
                      "x0": x0[sh], "y0": y0[sh], "x1": x0[sh], "y1": y0[sh]}),
    ], ignore_index=True)
    for c in ["x0", "y0", "x1", "y1"]:
        act[c] = act[c].astype("float32")
    qc["carries"] = int(len(C))
    return {"pm": pm, "edges": ed, "actions": act}, qc


def duplicate_matches(M: pd.DataFrame) -> int:
    """Matches that appear twice under different ids (same date and the same two teams)."""
    pairs = M.groupby("match_id").agg(date=("match_date", "first"), teams=("team_id", lambda s: tuple(sorted(set(s)))))
    return int(pairs.duplicated(["date", "teams"]).sum())


def stage_season(comp: str, season: str, force: bool = False, has_events_file: bool = True, note: str = "") -> dict:
    out = os.path.join(STAGE, comp, season)
    qc_path = os.path.join(out, "qc.json")
    if os.path.exists(qc_path) and not force:
        return json.load(open(qc_path))
    os.makedirs(out, exist_ok=True)
    M = minutes_table(read_lineups(comp, season))
    M.to_parquet(os.path.join(out, "lineups.parquet"))
    qc = {"competition": comp, "season": season, "lineup_matches": int(M.match_id.nunique()),
          "duplicate_matches": duplicate_matches(M) if len(M) else 0,
          "players_with_minutes": int(M[M.minutes > 0].player_id.nunique()),
          "players_with_listed_position": int(M[(M.minutes > 0) & (M.position != "")].player_id.nunique())}
    if has_events_file:
        E = read_events(comp, season)
        T, q = season_tables(E, M) if len(E) else ({}, {"event_rows": 0, "event_matches": 0, "usable_matches": 0})
        qc.update(q)
        for k, v in T.items():
            v.to_parquet(os.path.join(out, f"{k}.parquet"))
    else:
        qc.update({"event_rows": 0, "event_matches": 0, "usable_matches": 0})
    if note:
        qc["events_note"] = note
    json.dump(qc, open(qc_path, "w"), indent=1, default=float)
    return qc
