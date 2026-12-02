"""Link Wyscout 2017/18 players to the Transfermarkt transfers of the 2018 and 2019 seasons.

    python3 transfers.py      # writes data/processed/transfer_links.csv and prints a match report

    from transfers import load_links
    links = load_links()      # one row per matched transfer: player_id + season, fee, market value, clubs

Matching, in order (the first that gives exactly one Wyscout player wins):
  1. full name ("first last") equal after removing accents
  2. short name ("R. Mahrez") or last name equal, *and* the Wyscout team matches the selling club
  3. full-name containment (e.g. "Mohamed Salah" inside "Mohamed Salah Ghaly"), again only if unique
Unmatched transfers are mostly players outside the five leagues in 2017/18 (e.g. bought from Brazil or Portugal).
"""
from __future__ import annotations

import os
import re
import unicodedata

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TRANSFERS = os.path.join(HERE, "..", "..", "football_transfers", "data", "transfer_database_raw.csv")
OUT = os.path.join(HERE, "data", "processed", "transfer_links.csv")
SEASONS = (2018, 2019)

# Transfermarkt short club names -> words that appear in Wyscout team names
CLUB_ALIASES = {
    "man city": "manchester city", "man utd": "manchester united", "spurs": "tottenham", "atlético": "atlético madrid",
    "inter": "internazionale", "bayern munich": "bayern", "paris sg": "paris saint-germain", "psg": "paris saint-germain",
    "leipzig": "rb leipzig", "dortmund": "borussia dortmund", "gladbach": "mönchengladbach", "wolves": "wolverhampton",
    "real sociedad": "real sociedad", "betis": "real betis", "olympique lyon": "lyonnais", "marseille": "olympique de marseille",
    "nott'm forest": "nottingham", "leverkusen": "bayer leverkusen", "monaco": "monaco", "lille": "lille",
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def same_club(tm_club: str, wy_team: str) -> bool:
    a = norm(CLUB_ALIASES.get(str(tm_club).lower(), tm_club))
    b = norm(wy_team)
    return bool(a) and (a in b or b in a or a.split()[0] == b.split()[0])


def build(players: pd.DataFrame) -> pd.DataFrame:
    t = pd.read_csv(TRANSFERS).drop_duplicates(["player", "season", "to_club"])
    t = t[t.season.isin(SEASONS)].reset_index(drop=True)

    p = players.reset_index()[["player_id", "name", "short_name", "team"]].copy()
    p["full"] = p.name.map(norm)
    p["short"] = p.short_name.map(norm)
    p["last"] = p.full.str.split().str[-1]

    rows = []
    for _, tr in t.iterrows():
        n = norm(tr.player)
        cand, how = p[p.full == n], "full name"
        if len(cand) != 1:
            c2 = p[((p.short == n) | (p["last"] == n.split()[-1])) & p.team.map(lambda w: same_club(tr.from_club, w))]
            cand, how = (c2, "name + selling club") if len(c2) == 1 else (cand, how)
        if len(cand) != 1:
            c3 = p[p.full.map(lambda f: n in f or (len(f) > 5 and f in n))]
            cand, how = (c3, "name containment") if len(c3) == 1 else (cand, how)
        if len(cand) == 1:
            c = cand.iloc[0]
            rows.append({**tr.to_dict(), "player_id": int(c.player_id), "wyscout_name": c["name"],
                         "wyscout_team": c.team, "match_method": how,
                         "club_agrees": same_club(tr.from_club, c.team)})
    links = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    links.to_csv(OUT, index=False)
    print(f"{len(t)} transfers in seasons {SEASONS}; matched {len(links)} to a Wyscout player with >= 900 min "
          f"({links.match_method.value_counts().to_dict()}); selling club agrees with Wyscout team: "
          f"{links.club_agrees.mean():.0%}")
    return links


def load_links() -> pd.DataFrame:
    if not os.path.exists(OUT):
        from features import load_features
        build(load_features().players)
    return pd.read_csv(OUT)


if __name__ == "__main__":
    from features import load_features
    build(load_features().players)
