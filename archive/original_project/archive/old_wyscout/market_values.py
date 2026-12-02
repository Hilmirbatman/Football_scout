"""Transfermarkt market values for every Wyscout player, as of a given date (default: 1 July 2018).

Source: the public "transfermarkt-datasets" project (github.com/dcaribou/transfermarkt-datasets, also on Kaggle as
davidcariboo/player-scores), downloaded from the maintainer's published files into data/transfermarkt/.
We do NOT scrape Transfermarkt ourselves: its robots.txt blocks the market-value and search endpoints for all
crawlers (and blocks AI agents from the whole site).

Matching: a Transfermarkt player is a candidate if the birth date is identical; among candidates the one whose
name shares the most words with the Wyscout name wins (accents removed). No candidate or no shared word -> unmatched.

    python3 market_values.py
    from market_values import load_market_values
    MV = load_market_values()     # index player_id (Wyscout): tm_id, tm_name, market_value_2018, ...
"""
from __future__ import annotations

import os
import re
import unicodedata

import pandas as pd

from features import OUT, load_features

HERE = os.path.dirname(os.path.abspath(__file__))
TM = os.path.join(HERE, "data", "transfermarkt")
MV_FILE = os.path.join(OUT, "market_values.parquet")


FILLER = {"de", "da", "do", "dos", "das", "del", "la", "le", "van", "von", "der", "den", "el", "al", "di", "dei", "junior", "jr"}


def words(s) -> set[str]:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return {w for w in re.sub(r"[^a-z ]", " ", s).split() if len(w) > 1 and w not in FILLER}


def value_at(vals: pd.DataFrame, date: str, col: str = "market_value_in_eur") -> pd.Series:
    """Most recent valuation on or before `date`, per Transfermarkt player (col: value or club name)."""
    v = vals[vals.date <= pd.Timestamp(date)].sort_values("date")
    return v.groupby("player_id")[col].last()


def clubs_agree(tm_club, wy_team) -> bool:
    a, b = words(tm_club), words(wy_team)
    generic = {"fc", "ac", "as", "cf", "sc", "club", "football", "calcio", "sport", "sv", "vfb", "vfl", "tsg", "us",
               "ssc", "olympique", "real", "rc", "ud", "cd", "sd", "ca", "afc", "city", "united", "spa", "sad"}
    a, b = a - generic, b - generic
    if any(x[:4] == y[:4] for x in a for y in b if len(x) >= 4 and len(y) >= 4):     # "lyon" ~ "lyonnais"
        return True
    acr = lambda s: "".join(w[0] for w in re.sub(r"[^a-z ]", " ", unicodedata.normalize("NFKD", str(s))
                                                   .encode("ascii", "ignore").decode().lower()).split())
    return acr(tm_club) in words(wy_team) or acr(wy_team) in words(tm_club)       # "psg" ~ "Paris Saint-Germain"


def build(date: str = "2018-07-01"):
    F = load_features()
    tm = pd.read_csv(os.path.join(TM, "players.csv.gz"), parse_dates=["date_of_birth"])
    vals = pd.read_csv(os.path.join(TM, "player_valuations.csv.gz"), parse_dates=["date"])
    tm["dob"] = tm.date_of_birth.dt.date
    by_dob = {d: g for d, g in tm.groupby("dob")}

    rows = []
    P = F.players.assign(dob=pd.to_datetime(F.players.birth_date, errors="coerce").dt.date)
    tm["full_words"] = tm["name"].map(words).map(frozenset)
    active = tm[tm.last_season >= 2017]
    for pid, p in P.iterrows():
        wy = words(p["name"]) | words(p.short_name)
        cands = by_dob.get(p.dob)
        if cands is not None:
            score = cands.apply(lambda r: len(wy & (words(r["name"]) | words(r.first_name) | words(r.last_name))), axis=1)
            if score.max() > 0:
                best = cands.loc[score.idxmax()]
                rows.append({"player_id": pid, "tm_id": int(best.player_id), "tm_name": best["name"],
                             "shared_words": int(score.max()), "method": "birth date + name"})
                continue
        # fallback (birth dates sometimes differ between providers): Transfermarkt's full name is contained in the
        # Wyscout name, at least two words, and only one active player has it
        hit = active[active.full_words.map(lambda w: len(w) >= 2 and w <= wy)]
        if len(hit) == 1:
            best = hit.iloc[0]
            rows.append({"player_id": pid, "tm_id": int(best.player_id), "tm_name": best["name"],
                         "shared_words": len(best.full_words), "method": "unique full name"})
    M = pd.DataFrame(rows).set_index("player_id")
    v18 = value_at(vals, date)
    v17 = value_at(vals, "2017-07-01")
    M["market_value_2018"] = M.tm_id.map(v18)
    M["market_value_2017"] = M.tm_id.map(v17)
    # later values, for testing whether "undervalued in 2018" players rose afterwards
    for year in (2019, 2020):
        M[f"market_value_{year}"] = M.tm_id.map(value_at(vals, f"{year}-07-01"))
    # sanity check against the club: Transfermarkt's club at the 2017 or 2018 valuation vs. the Wyscout team
    c17, c18 = M.tm_id.map(value_at(vals, "2017-12-31", "current_club_name")), M.tm_id.map(v18.index.to_series().map(value_at(vals, date, "current_club_name")))
    team = F.players.team.reindex(M.index)
    M["club_agrees"] = [clubs_agree(a, t) or clubs_agree(b, t) for a, b, t in zip(c17, c18, team)]
    # a match on a single shared name word is only kept if the club agrees as well
    weak = (M.shared_words == 1) & ~M.club_agrees
    print(f"dropping {weak.sum()} single-word matches whose club disagrees: {M.loc[weak, 'tm_name'].tolist()}")
    M = M[~weak]
    M.to_parquet(MV_FILE)
    have = M.market_value_2018.notna().sum()
    print(f"matched {len(M):,} of {len(P):,} Wyscout players to Transfermarkt ({M.method.value_counts().to_dict()}); "
          f"club agrees for {M.club_agrees.mean():.0%}; "
          f"{have:,} have a market value on or before {date}")
    return M


def load_market_values() -> pd.DataFrame:
    if not os.path.exists(MV_FILE):
        build()
    return pd.read_parquet(MV_FILE)


if __name__ == "__main__":
    build()
