"""Expected threat (xT), a method from outside the course (Karun Singh, 2018).

xT(z) = how likely it is that the team scores from a possession that currently has the ball in pitch cell z.
It's learned from the data with a small Markov model on a grid:

    xT(z) = s(z) * g(z)  +  m(z) * sum_z' T(z -> z') * xT(z')

    s(z): share of actions in z that are shots      g(z): share of shots from z that are goals
    m(z): share of actions in z that are moves      T(z -> z'): share of moves from z that *succeed* and end in z'

Iterating the equation (starting from xT = 0) converges in a few dozen steps. A successful pass or carry from
z to z' is then worth xT(z') - xT(z): how much it moved the team closer to scoring.

    python3 xt.py                       # fits the grid and builds data/processed/xt_features*.parquet
    from xt import load_xt
    grid, XF, XH = load_xt()            # grid (rows = y cells, cols = x cells), player features, split-half features
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from features import LEAGUES, OUT, RAW, load_features
from networks import with_receivers

NX, NY = 16, 12          # grid cells along the pitch length and width (Singh uses 16 x 12)
GRID = os.path.join(OUT, "xt_grid.npy")
XT_FEATURES = os.path.join(OUT, "xt_features.parquet")
MOVE_TYPES = {"Simple pass", "High pass", "Smart pass", "Cross", "Head pass", "Launch", "Acceleration"}
ACCURATE = 1801
GOAL = 101


def _cell(x, y):
    cx = np.clip((np.asarray(x) / 100 * NX).astype(int), 0, NX - 1)
    cy = np.clip((np.asarray(y) / 100 * NY).astype(int), 0, NY - 1)
    return cy, cx


def load_actions(competitions=LEAGUES) -> pd.DataFrame:
    """All open-play moves (passes + carries) and shots, with start/end cell, success and receiver."""
    parts = []
    for lg in competitions:
        ev = json.load(open(os.path.join(RAW, "events", f"events_{lg}.json")))
        parts.append(actions_from_events(ev))
        del ev
    return pd.concat(parts, ignore_index=True)


def actions_from_events(ev: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame({
        "match_id": [e["matchId"] for e in ev], "period": [e["matchPeriod"] for e in ev],
        "t": [e["eventSec"] for e in ev], "team_id": [e["teamId"] for e in ev],
        "player_id": [e["playerId"] for e in ev], "sub": [e["subEventName"] for e in ev],
        "tags": [{t["id"] for t in e["tags"]} for e in ev],
        "x0": [e["positions"][0]["x"] for e in ev], "y0": [e["positions"][0]["y"] for e in ev],
        "x1": [e["positions"][-1]["x"] for e in ev], "y1": [e["positions"][-1]["y"] for e in ev],
    }).sort_values(["match_id", "period", "t"], kind="stable").reset_index(drop=True)
    df["receiver_id"] = with_receivers(df)
    df = df[df["sub"].isin(MOVE_TYPES | {"Shot"})].copy()
    df["kind"] = np.where(df["sub"] == "Shot", "shot", np.where(df["sub"] == "Acceleration", "carry", "pass"))
    # a carry ("Acceleration": a run with the ball) has no accuracy tag and ends with the player still on the
    # ball, so it counts as successful; passes use Wyscout's accurate tag
    df["success"] = (df.kind == "carry") | df.tags.map(lambda s: ACCURATE in s)
    df["goal"] = df.tags.map(lambda s: GOAL in s) & (df.kind == "shot")
    return df.drop(columns="tags")


def fit_grid(A: pd.DataFrame, n_iter: int = 100, tol: float = 1e-8) -> np.ndarray:
    sy, sx = _cell(A.x0, A.y0)
    ey, ex = _cell(A.x1, A.y1)
    start = sy * NX + sx
    end = ey * NX + ex
    n = NX * NY
    is_shot = (A.kind == "shot").to_numpy()
    shots = np.bincount(start[is_shot], minlength=n)
    goals = np.bincount(start[is_shot & A.goal.to_numpy()], minlength=n)
    moves = np.bincount(start[~is_shot], minlength=n)
    total = shots + moves
    s = np.divide(shots, total, out=np.zeros(n), where=total > 0)
    m = np.divide(moves, total, out=np.zeros(n), where=total > 0)
    g = np.divide(goals, shots, out=np.zeros(n), where=shots > 0)
    ok = (~is_shot) & A.success.to_numpy()
    T = np.zeros((n, n))
    np.add.at(T, (start[ok], end[ok]), 1)
    T = np.divide(T, moves[:, None], out=np.zeros_like(T), where=moves[:, None] > 0)
    xt = np.zeros(n)
    for _ in range(n_iter):
        new = s * g + m * (T @ xt)
        if np.abs(new - xt).max() < tol:
            break
        xt = new
    return xt.reshape(NY, NX)


def action_values(A: pd.DataFrame, grid: np.ndarray) -> pd.Series:
    """xT added by each successful move (0 for shots and failed moves)."""
    sy, sx = _cell(A.x0, A.y0)
    ey, ex = _cell(A.x1, A.y1)
    v = grid[ey, ex] - grid[sy, sx]
    return pd.Series(np.where((A.kind != "shot") & A.success, v, 0.0), index=A.index)


def _per90(counts: pd.DataFrame, minutes: pd.Series) -> pd.DataFrame:
    c = counts.reindex(minutes.index).fillna(0)
    out = pd.DataFrame(index=c.index)
    for col in ["xt_pass", "xt_carry", "xt_received", "xt_positive_moves"]:
        out[col + "_p90"] = 90 * c[col] / minutes
    out["xt_per_move"] = (c.xt_pass + c.xt_carry) / c.n_moves.replace(0, np.nan)
    return out.fillna(0)


def per_match_xt(A: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """xT totals per (player, match): xt_pass, xt_carry, xt_positive_moves, n_moves, xt_received."""
    A = A.assign(xt=action_values(A, grid))
    moves = A[A.kind != "shot"]
    by = lambda d, col: d.groupby(["player_id", "match_id"])[col].sum()
    per = pd.DataFrame({
        "xt_pass": by(moves[moves.kind == "pass"], "xt"),
        "xt_carry": by(moves[moves.kind == "carry"], "xt"),
        "xt_positive_moves": moves.assign(pos=moves.xt > 0).groupby(["player_id", "match_id"]).pos.sum(),
        "n_moves": moves.groupby(["player_id", "match_id"]).size(),
    })
    rec = moves[(moves.kind == "pass") & moves.success & moves.receiver_id.notna()]
    rec = rec.assign(player_id=rec.receiver_id.astype(int)).groupby(["player_id", "match_id"]).xt.sum().rename("xt_received")
    return per.join(rec, how="outer").fillna(0)


def build():
    F = load_features()
    A = load_actions()
    grid = fit_grid(A)
    np.save(GRID, grid)
    per = per_match_xt(A, grid)
    moves = A[A.kind != "shot"]

    mins = F.minutes
    full = per.groupby(level="player_id").sum()
    XF = _per90(full, F.players.minutes)
    half = mins.set_index(["player_id", "match_id"]).half
    per_h = per.join(half, how="inner").reset_index().groupby(["player_id", "half"]).sum(numeric_only=True)
    h_min = F.halves.index.to_frame(index=False).merge(
        mins.groupby(["player_id", "half"]).minutes.sum().reset_index(), on=["player_id", "half"]).set_index(["player_id", "half"]).minutes
    XH = _per90(per_h.drop(columns="match_id", errors="ignore"), h_min)
    XF.index.name = "player_id"
    XF.to_parquet(XT_FEATURES)
    XH.to_parquet(XT_FEATURES.replace(".parquet", "_halves.parquet"))
    print(f"xT grid {NY}x{NX}: max {grid.max():.3f} (in front of goal), min {grid.min():.4f}; "
          f"{len(moves):,} moves valued; features for {len(XF):,} players")


def load_xt():
    if not os.path.exists(XT_FEATURES):
        build()
    return np.load(GRID), pd.read_parquet(XT_FEATURES), pd.read_parquet(XT_FEATURES.replace(".parquet", "_halves.parquet"))


if __name__ == "__main__":
    build()
