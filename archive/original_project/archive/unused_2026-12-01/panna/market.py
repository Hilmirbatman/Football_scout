"""Link pannadata players to the public transfermarkt-datasets export (data/transfermarkt/, dcaribou on GitHub/Kaggle).

    python3 -m panna.market            # writes PROCESSED/tm_link.csv and tm_values.parquet
    from panna.market import link, values

Files: players.csv.gz, player_valuations.csv.gz and transfers.csv.gz (fees; downloaded 2026-11-24 from the
maintainer's published files, https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/). Transfermarkt itself is not scraped (its robots.txt disallows AI agents). The export covers ~50k players, mainly
from ~14 European top divisions plus partial coverage elsewhere, so coverage differs a lot by league.

Matching, for every player with at least one reliable profile 2016-2025:
    1. birth date + name : same date of birth and at least one shared name word (legal or display name); if several
       Transfermarkt players fit (e.g. twins), the one sharing most name words
    2. name + club-season: players still unmatched (no birth date, or birth dates that disagree between the sources):
       a Transfermarkt valuation dated inside the spell's season, at a club sharing a word with the pannadata club,
       for a player whose name contains the surname (last word of the shown or the legal name) and shares a word with
       the shown name; birth dates, where both exist, within a year (typos like 23 Jan vs 23 Jun); best name overlap
    A Transfermarkt id claimed by several pannadata ids is kept for all of them if they look like one person split in
    two (same surname, a shared club, birth dates agree), else for the best claim if unique: first a player who played
    for the clubs Transfermarkt lists at that time (pannadata sometimes gives a namesake the wrong birth date), then a
    birth-date match, then the most shared name words. Ambiguous cases stay unlinked.
    Version history: tm_link_v1.csv (first version, used by the cached match features of notebooks 09-10) had 14,930
    links; this version has ~16,500 and fixes ~40 wrong surname matches ("G. Martirena" -> "Elias Torres").
"""
from __future__ import annotations

import os
import re
import unicodedata

import pandas as pd

from panna.download import PROCESSED, export, fetch

TM = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "transfermarkt")
STOP = {"fc", "cf", "sc", "ac", "afc", "club", "de", "fk", "sk", "if", "bk", "cd", "ud", "sv", "vfl", "vfb", "tsg",
        "real", "city", "united", "athletic", "sporting", "the", "and", "football", "calcio", "1", "04", "05", "09"}


def norm(s) -> list[str]:
    s = unicodedata.normalize("NFKD", str(s) if pd.notna(s) else "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 ]", " ", s).split()


def tm_players() -> pd.DataFrame:
    T = pd.read_csv(os.path.join(TM, "players.csv.gz")).rename(columns={"player_id": "tm_id"})
    T["dob"] = pd.to_datetime(T.date_of_birth, errors="coerce").dt.normalize()
    return T


def tm_values() -> pd.DataFrame:
    V = pd.read_csv(os.path.join(TM, "player_valuations.csv.gz")).rename(columns={"player_id": "tm_id"})
    V["date"] = pd.to_datetime(V.date)
    return V


def link() -> pd.DataFrame:
    P = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"),
                        columns=["player_id", "player_name", "dob", "team_name", "season", "season_start", "first_date",
                                 "last_date", "reliable", "competition"])
    P = P[P.season_start.between(2016, 2025)]
    keep = set(P[P.reliable].player_id)
    P = P[P.player_id.isin(keep)]
    N = pd.read_parquet(fetch("opta_players.parquet", quiet=True), columns=["player_id", "first_name", "last_name"]).drop_duplicates("player_id")
    who = P.drop_duplicates("player_id")[["player_id", "player_name", "dob"]].merge(N, on="player_id", how="left")
    who["dob"] = pd.to_datetime(who.dob, errors="coerce").dt.normalize()
    # all display names a player has in the data ("Sávio" early, "Savinho" later)
    who["shown"] = who.player_id.map(P.groupby("player_id").player_name.agg(lambda x: set(w for n in set(x) for w in norm(n))))
    who["words"] = [sh | set(norm(f)) | set(norm(l)) for sh, f, l in zip(who.shown, who.first_name, who.last_name)]
    T = tm_players()
    T["words"] = (T["name"].map(norm) + T.first_name.map(norm) + T.last_name.map(norm)).map(set)

    # 1. birth date + name
    j = who.dropna(subset=["dob"]).merge(T[["tm_id", "dob", "words"]], on="dob", suffixes=("", "_tm"))
    j = j[[len(a & b) > 0 for a, b in zip(j.words, j.words_tm)]]
    # several candidates (e.g. twins share a birth date): keep the one sharing the most name words, if unique
    j["shared"] = [len(a & b) for a, b in zip(j.words, j.words_tm)]
    j = j[j.shared == j.groupby("player_id").shared.transform("max")]
    n = j.groupby("player_id").tm_id.nunique()
    s1 = j[j.player_id.isin(n[n == 1].index)].drop_duplicates("player_id")[["player_id", "tm_id", "shared"]].assign(method="dob+name")
    amb1 = set(n[n > 1].index)

    # 2. name + club-season, for players still unmatched (no birth date, or birth dates that disagree between sources)
    V = tm_values()
    V["club_words"] = V.current_club_name.map(lambda s: set(norm(s)) - STOP)
    rest = who[~who.player_id.isin(s1.player_id) & ~who.player_id.isin(amb1)]
    sp = P[P.player_id.isin(rest.player_id)][["player_id", "team_name", "first_date", "last_date"]].copy()
    sp["club_words"] = sp.team_name.map(lambda s: set(norm(s)) - STOP)
    # surname keys: last word of the listed name and of the full last name ("Mohamed Salah" / "... Ghaly")
    variants = P.groupby("player_id").player_name.agg(lambda x: set(x))
    last = {r.player_id: list({w[-1] for w in [norm(n) for n in variants[r.player_id]] + [norm(r.last_name)] if w})
            for r in rest.itertuples()}
    sp["last"] = sp.player_id.map(last)
    sp = sp.explode("last")
    sp = sp[sp["last"].notna() & (sp.club_words.map(len) > 0)].reset_index(drop=True)
    tw = T[["tm_id", "words"]].explode("words").rename(columns={"words": "last"})
    c = sp.reset_index().merge(tw, on="last")                         # spell x TM player sharing the surname word
    c = c.merge(V[["tm_id", "date", "club_words"]], on="tm_id", suffixes=("", "_v"))
    c = c[(c.date >= c.first_date - pd.Timedelta(days=60)) & (c.date <= c.last_date + pd.Timedelta(days=60))]
    c = c[[len(a & b) > 0 for a, b in zip(c.club_words, c.club_words_v)]]
    # if both sources have a birth date they must be within a year of each other (typos like 23 Jan vs 23 Jun)
    c = c.merge(who[["player_id", "dob"]], on="player_id").merge(T[["tm_id", "dob"]].rename(columns={"dob": "dob_tm"}), on="tm_id")
    c = c[c.dob.isna() | c.dob_tm.isna() | ((c.dob - c.dob_tm).abs() <= pd.Timedelta(days=366))]
    # several TM players fit: keep the one sharing most name words with the pannadata player, if unique
    c = c.merge(who[["player_id", "words"]], on="player_id").merge(T[["tm_id", "words"]].rename(columns={"words": "words_tm"}), on="tm_id")
    c["shared"] = [len(a & b) for a, b in zip(c.words, c.words_tm)]
    # the name shown in the data ("Zé Lucas", "J. Cabrera") must share a word with the TM name; a match only through a
    # long legal surname ("... da Silva") is too weak
    shown = who.set_index("player_id").shown
    c = c[[len(shown[p] & b) > 0 for p, b in zip(c.player_id, c.words_tm)]]
    c = c[c.shared == c.groupby("player_id").shared.transform("max")]
    C = c[["player_id", "tm_id", "shared"]].drop_duplicates(["player_id", "tm_id"])
    n2 = C.groupby("player_id").tm_id.nunique() if len(C) else pd.Series(dtype=int)
    s2 = C[C.player_id.isin(n2[n2 == 1].index)].assign(method="name+club-season")
    L = pd.concat([s1, s2], ignore_index=True)
    # a Transfermarkt id claimed by two pannadata ids:
    #  - same person split in pannadata (same surname, a shared club, birth dates agree where known) -> keep all
    #  - else keep the best claim, if unique (club evidence, then birth-date match, then name overlap); otherwise drop all
    L = L.merge(who[["player_id", "dob", "last_name", "player_name"]], on="player_id", how="left")
    L["surname"] = [(norm(a) or norm(b) or [""])[-1] for a, b in zip(L.last_name, L.player_name)]
    clubs = P.groupby("player_id").team_name.agg(set)
    L["clubs"] = L.player_id.map(clubs)
    # club evidence: did the pannadata player play, at that time, for a club Transfermarkt lists for this player?
    sp_all = P[["player_id", "team_name", "first_date", "last_date"]].drop_duplicates()
    sp_all["club_words"] = sp_all.team_name.map(lambda s: set(norm(s)) - STOP)
    e = L[["player_id", "tm_id"]].merge(sp_all, on="player_id").merge(V[["tm_id", "date", "club_words"]], on="tm_id",
                                                                         suffixes=("", "_v"))
    e = e[(e.date >= e.first_date - pd.Timedelta(days=60)) & (e.date <= e.last_date + pd.Timedelta(days=60))]
    e = e[[len(a & b) > 0 for a, b in zip(e.club_words, e.club_words_v)]]
    hit = set(zip(e.player_id, e.tm_id))
    L["club_hit"] = [(a, b) in hit for a, b in zip(L.player_id, L.tm_id)]
    def resolve(g):
        if len(g) == 1:
            return g.index
        if g.surname.nunique() == 1 and g.dob.dropna().nunique() <= 1 and len(set.intersection(*g.clubs)) > 0:
            return g.index
        d = g[g.club_hit] if g.club_hit.any() else g          # 1. played for the clubs TM lists
        d = d[d.method == "dob+name"] if (d.method == "dob+name").any() else d   # 2. birth-date match
        d = d[d.shared == d.shared.max()]                     # 3. most shared name words
        return d.index if len(d) == 1 else g.index[:0]
    keep = [i for _, g in L.groupby("tm_id") for i in resolve(g)]
    dup = ~L.index.isin(keep)
    L = L.loc[keep, ["player_id", "tm_id", "method"]].reset_index(drop=True)
    L.attrs["ambiguous"] = len(amb1) + int((n2 > 1).sum()) + int(dup.sum())
    return L


def coverage(L: pd.DataFrame) -> pd.DataFrame:
    P = pd.read_parquet(os.path.join(PROCESSED, "profiles_all.parquet"), columns=["player_id", "competition", "reliable", "season_start"])
    R = P[P.reliable & P.season_start.between(2016, 2025)].drop_duplicates(["player_id", "competition"])
    R["linked"] = R.player_id.isin(L.player_id)
    return R.groupby("competition").linked.agg(["size", "mean"]).rename(columns={"size": "players", "mean": "share_linked"})


if __name__ == "__main__":
    L = link()
    out = os.path.join(PROCESSED, "tm_link.csv")
    L.to_csv(out, index=False)
    export(out)
    print(L.method.value_counts().to_dict(), "linked players:", L.player_id.nunique(), "ambiguous/dropped:", L.attrs["ambiguous"])
    print(coverage(L).sort_values("share_linked").round(2).to_string())
