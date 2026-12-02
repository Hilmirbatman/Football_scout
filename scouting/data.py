"""Load the data and build one row per player and decision window, with value, outcome and pool flags.

Everything attached to a window uses only information available at its decision date (1 July after the season),
except the outcome columns (value_next, value_next_date, growth, step_up, regular_next), used only for evaluation.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())


def verify_inputs():
    """Check the input files against the fingerprints in data/MANIFEST.json."""
    manifest = json.loads((DATA / "MANIFEST.json").read_text())
    for name, rec in manifest["files"].items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == rec["sha256"], name
    return manifest


def load():
    """Profiles with their Transfermarkt id; returns (profiles, valuations, list of per-90/ratio statistics)."""
    p = pd.read_parquet(DATA / "profiles.parquet")
    links = pd.read_csv(DATA / "player_links.csv", dtype=str)[["player_id", "tm_id"]]
    p = p.merge(links, on="player_id", how="left")
    v = pd.read_parquet(DATA / "valuations.parquet").sort_values("date")
    cols = list(p.columns)
    stats = cols[cols.index("actions_p90"): cols.index("avg_y") + 1]
    return p, v, stats


def _value_on(rows, when, v, newer_than=None):
    """Latest valuation on or before `when` (at most 365 days old, optionally dated after `newer_than`)."""
    q = pd.DataFrame({"tm_id": rows.tm_id.values, "when": when.values, "i": np.arange(len(rows))}).dropna(subset=["tm_id"])
    q = q.sort_values("when")
    m = pd.merge_asof(q, v.rename(columns={"date": "vdate", "market_value_in_eur": "val"}),
                      left_on="when", right_on="vdate", by="tm_id", direction="backward")
    ok = (m.when - m.vdate).dt.days <= 365
    if newer_than is not None:
        ok &= m.vdate.values > newer_than.values[m.i.values]
    out = np.full(len(rows), np.nan)
    out[m.i[ok].values] = m.val[ok].values
    dates = pd.Series(pd.NaT, index=range(len(rows)), dtype="datetime64[ns]")
    dates.iloc[m.i[ok].values] = m.vdate[ok].values
    return out, dates.values


def build_windows(p, v):
    """One row per player-season with decision date, value, next value and the secondary outcomes."""
    d = p.copy()
    d["decision"] = pd.to_datetime((d.season_start + 1).astype(str) + "-07-01")
    d["value"], d["value_date"] = _value_on(d, d.decision, v)
    d["value_next"], d["value_next_date"] = _value_on(d, d.decision + pd.DateOffset(years=1), v, newer_than=d.decision)
    d.loc[d.value <= 0, "value"] = np.nan
    d["growth"] = np.log(d.value_next) - np.log(d.value)

    # observed squad value of each club-season (sum over its profiled players), for "moves to a bigger club"
    squad = d.groupby(["team_id", "season_start"]).value.sum(min_count=1)
    d["squad_value"] = squad.reindex(list(zip(d.team_id, d.season_start))).values
    nxt = d.set_index(["player_id", "season_start"])
    key = list(zip(d.player_id, d.season_start + 1))
    has_next_season = (d.season_start + 1).isin(d.season_start.unique())   # 2019 is not in the data
    seen = set(nxt.index)
    d["regular_next"] = np.where(has_next_season, [float(k in seen) for k in key], np.nan)
    sq_next = nxt.squad_value.reindex(key).values
    d["step_up"] = np.where(~np.isnan(sq_next) & d.squad_value.notna().values,
                            (sq_next >= 1.5 * d.squad_value.values).astype(float), np.nan)
    d["log_value"] = np.log(d.value)
    d["log_minutes"] = np.log(d.event_minutes)
    d["age2"] = d.age ** 2
    return d


def current_output(d):
    """Box-score scouting rule: mean percentile of five midfield actions within league-season CMs."""
    cols = ["progressive_passes_p90", "progressive_carries_p90", "key_passes_p90", "recoveries_p90", "interceptions_p90"]
    cm = d.group == "CM"
    pct = d[cm].groupby(["competition", "season_start"])[cols].rank(pct=True)
    out = pd.Series(np.nan, index=d.index)
    out[cm] = pct.mean(axis=1)
    return out


def references(d, season, n=PROTOCOL["references_per_window"], ages=None):
    """The n most valuable central midfielders at the decision date: the individual reference players.
    Any age by default (the protocol); `ages=(lo, hi)` restricts them, e.g. to established players for a robustness check."""
    cm = d[(d.season_start == season) & (d.group == "CM") & d.value.notna()]
    if ages is not None:
        cm = cm[cm.age.between(*ages)]
    return cm.nlargest(n, "value")


def placebo(d, season, n=PROTOCOL["references_per_window"]):
    """The n central midfielders valued closest to the median CM value: 'typical' players."""
    cm = d[(d.season_start == season) & (d.group == "CM") & d.value.notna()]
    return cm.iloc[(cm.value - cm.value.median()).abs().argsort()[:n]]


def pool(d, season, cap=None, ages=None):
    """Affordable candidates: CM, age 21-25, positive value up to the cap, not a reference player.
    `cap` and `ages` override the protocol's limits for the scope check."""
    lo, hi = ages or PROTOCOL["candidate_age"]
    cap = cap or PROTOCOL["candidate_value_cap_eur"]
    ref = set(references(d, season).player_id)
    m = ((d.season_start == season) & (d.group == "CM") & d.age.between(lo, hi) & (d.value > 0)
         & (d.value <= cap) & ~d.player_id.isin(ref))
    return d[m]

def horizon_outcomes(d, v, years):
    """Long-run outcomes `years` after the decision: value then (latest valuation, at most 365 days old and newer than
    the decision), log growth, and the peak valuation in between (for 'did he become a star?').
    Only rows whose horizon ends before the last valuation in the data get an outcome."""
    end = d.decision + pd.DateOffset(years=years)
    val, _ = _value_on(d, end, v, newer_than=d.decision)
    out = pd.DataFrame({"value_h": val, "growth_h": np.log(val) - np.log(d.value.values)}, index=d.index)
    q = d[["tm_id", "decision"]].assign(end=end, row=d.index).dropna(subset=["tm_id"])
    m = q.merge(v, on="tm_id")
    m = m[(m.date > m.decision) & (m.date <= m.end)]
    out["peak_h"] = m.groupby("row").market_value_in_eur.max().reindex(d.index)
    out.loc[end > v.date.max(), :] = np.nan
    return out
