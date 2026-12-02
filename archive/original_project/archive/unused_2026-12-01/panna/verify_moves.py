"""Check the inferred moves against the scraped summer-2025 announcements (see announcements.py).

    from panna.verify_moves import verify
    V = verify()     # dict: announced (one row per announced incoming player), inferred (inferred moves checked), summary

Announced incoming players (window 15 May - 2 Sep 2025, permanent or loan) are matched by name to the 2025/26
league lineups of the announcing club. Outcome per player:
    appeared                     >= 1 league minute for the club
    named, 0 minutes             in matchday squads (unused substitute) but never played
    played elsewhere             no lineup row for the club, but exactly one same-name player played for another
                                 club in any 2025/26 league of the archive (e.g. loaned on, also abroad)
    confirmed zero appearances   the club's lineup coverage is adequate (>= 95% of its league matches) and nobody at
                                 the club has a similar name -> he really never played a league match
    could not verify             coverage inadequate, a similar but not identical name exists at the club, or the
                                 scraped row is incomplete (no "from" club) or misaligned (a date in the club column)
Rows whose "from" club is a women's team (women's tables on the same Wikipedia page) are dropped and counted.
Most remaining "confirmed zero appearances" are U21/academy signings of big clubs - true zeros, not errors.
Name matching: accents removed, lower case. A candidate matches if (a) his legal surname contains the announced
surname and the first initial agrees, or (b) his display name ("Igor Jesus", "R. Hardie") has the same last word and
first initial, or (c) single-word names (Cuiabano) match any name word. Legal and display names differ a lot for
Brazilian and Portuguese players (Igor Jesus = "Igor Jesus Maciel da Cruz").
"""
from __future__ import annotations

import difflib
import os

import numpy as np
import pandas as pd

from panna.announcements import OUT as ANN, norm
from panna.download import fetch
from panna.events import STAGE

EXPECTED = {"EPL": 38, "Championship": 46, "League_One": 46}
ENG = ["EPL", "Championship", "League_One", "League_Two"]


def _names() -> pd.DataFrame:
    p = pd.read_parquet(fetch("opta_players.parquet", quiet=True), columns=["player_id", "player_name", "first_name", "last_name"])
    p["first"] = p.first_name.fillna("").map(norm)
    p["last"] = p.last_name.fillna("").map(norm)
    p["shown"] = p.player_name.fillna("").map(norm)          # display name, e.g. "igor jesus" or "r hardie"
    p.loc[p["last"] == "", "last"] = p["shown"].str.split().str[-1]
    return p.drop_duplicates("player_id").set_index("player_id")


def _match(name: str, cands: pd.DataFrame) -> pd.Index:
    """Candidates whose legal name OR display name matches the announced name (see module docstring)."""
    w = norm(name).split()
    if not w or cands.empty:
        return cands.index[:0]
    first, last = w[0], w[-1]
    shown = cands["shown"].str.split()
    if len(w) == 1:
        ok = cands["last"].str.split().map(lambda t: first in t) | (cands["first"] == first) | shown.map(lambda t: first in t)
    else:
        legal = cands["last"].str.split().map(lambda t: last in t or (len(w) > 2 and w[-2] in t)) & (cands["first"].str[:1] == first[:1])
        disp = shown.map(lambda t: len(t) > 0 and t[-1] == last and t[0][:1] == first[:1])     # "igor jesus", "r hardie"
        exact = cands["shown"] == " ".join(w)
        ok = legal | disp | exact
    hit = cands.index[ok.values]
    if len(hit) > 1:                                           # prefer an exact display-name match
        ex = cands.loc[hit][cands.loc[hit, "shown"] == " ".join(w)].index
        hit = ex if len(ex) == 1 else hit
    return hit


def lineups_2025() -> pd.DataFrame:
    """2025/26 lineups of every staged competition (English leagues and, if built, the whole archive)."""
    parts = []
    for c in sorted(os.listdir(STAGE)):
        f = os.path.join(STAGE, c, "2025-2026", "lineups.parquet")
        if os.path.exists(f):
            parts.append(pd.read_parquet(f).assign(competition=c))
    return pd.concat(parts, ignore_index=True)


def verify() -> dict:
    A = pd.read_csv(ANN, parse_dates=["date"])
    C = pd.read_csv(ANN.replace(".csv", "_clubs.csv"))
    C["expected"] = C.competition.map(EXPECTED)
    C["coverage_ok"] = C.league_matches_with_lineups >= 0.95 * C.expected
    L = lineups_2025()
    N = _names()
    A["player"] = A.player.fillna("").str.strip(" |*").str.strip()
    women = A.other_club.fillna("").str.contains(r"Women|Lionesses|Ladies|\bWFC\b|LFC Women", regex=True)
    n_women = int((women & (A.direction == "in") & A.in_window).sum())
    A = A[~women]                                            # rows from a women's-team table on the club page
    inc_all = A[(A.direction == "in") & A.in_window]
    unparsed = int((inc_all.player.fillna("") == "").sum())
    inc = inc_all[inc_all.player.fillna("") != ""].drop_duplicates(["team_id", "player"]).copy()
    played = L[L.minutes > 0]
    L = L[L.competition.isin(ENG)]                           # the announcing club's own league matches
    rows = []
    for _, a in inc.iterrows():
        club = L[L.team_id == a.team_id]
        cands = N.reindex(club.player_id.unique()).dropna(how="all")
        hit = _match(a.player, cands)
        cov = bool(C.set_index("team_id").coverage_ok.get(a.team_id, False))
        status, pid, mins, played_for = None, None, 0.0, ""
        if len(hit) == 1:
            pid = hit[0]
            mins = float(club[club.player_id == pid].minutes.sum())
            status = "appeared" if mins > 0 else "named, 0 minutes"
        elif len(hit) > 1:
            status = "could not verify (ambiguous name)"
        else:
            other = N.reindex(played[played.team_id != a.team_id].player_id.unique()).dropna(how="all")
            oh = _match(a.player, other)
            if len(oh) == 1:
                pid = oh[0]
                g = played[played.player_id == pid]
                status = "played elsewhere"
                tm = g.groupby(["team_name", "competition"]).minutes.sum().idxmax()
                played_for = f"{tm[0]} ({tm[1]})"
            pool = list(cands["last"].str.split().str[-1].dropna()) + list(cands["shown"].str.split().str[-1].dropna())
            similar = difflib.get_close_matches(norm(a.player).split()[-1] if norm(a.player) else "", pool, n=1, cutoff=0.8)
            if status is None:
                frm = str(a.other_club) if pd.notna(a.other_club) else ""
                if not cov:
                    status = "could not verify (club coverage)"
                elif frm == "" or any(m in frm for m in ("January", "February", "March", "April", "May", "June", "July",
                                                         "August", "September", "October", "November", "December")):
                    status = "could not verify (incomplete or misaligned row)"
                elif similar:
                    status = f"could not verify (similar name: {similar[0]})"
                else:
                    status = "confirmed zero appearances"
        rows.append({"team": a.team, "competition": a.competition, "player": a.player, "loan": a.loan, "date": a.date,
                     "from": a.other_club, "fee": a.fee, "official_url": a.official_url, "wiki_revision_url": a.wiki_revision_url,
                     "status": status, "player_id": pid, "league_minutes_for_club": mins,
                     "played_for_instead": played_for})
    R = pd.DataFrame(rows)

    # inferred moves into 2025/26 (all candidate moves up, not only the eligible ones)
    from panna.move_test import candidate_moves, load_profiles
    P = load_profiles()
    M = candidate_moves(P)
    M = M[M.season_to == "2025-2026"].copy()
    Aall = A[A.direction == "in"].copy()
    M["to_team_id"] = P.team_id.values[M.dst_idx]
    # did he already play for the destination club in an earlier season? (then it's most likely a loan return)
    PL = pd.read_parquet(os.path.join(os.path.dirname(ANN), "profiles_england.parquet"), columns=["player_id", "team_id", "season_start"])
    M["played_for_dest_before"] = [bool(((PL.player_id == m.player_id) & (PL.team_id == m.to_team_id)
                                         & (PL.season_start < int(m.season_from[:4]))).any()) for _, m in M.iterrows()]
    chk = []
    for _, m in M.iterrows():
        recs = Aall[Aall.team_id == m.to_team_id]
        if recs.empty:
            chk.append("club not checked")
            continue
        cand = N.reindex([m.player_id])
        hits = recs[[len(_match(n, cand)) == 1 for n in recs.player]]
        if hits.empty:
            chk.append("not announced: returning player (likely loan return)" if m.played_for_dest_before
                       else "not in summer-2025 announcements")
        else:
            h = hits.sort_values("date").iloc[0]
            when = "summer 2025" if bool(h.in_window) else ("January 2026" if pd.notna(h.date) and h.date.year == 2026 else "other date")
            chk.append(("loan" if h.loan else "permanent") + f" ({when})")
    M["announcement"] = chk
    summary = {"clubs_checked": int(C.wiki_title.notna().sum()), "clubs": int(len(C)),
               "clubs_with_adequate_coverage": int(C.coverage_ok.sum()),
               "announced_incoming_in_window": int(len(R)), "unparsed_rows_in_window": unparsed,
               "womens_team_rows_dropped": n_women,
               "status_counts": R.status.str.replace(r" \(similar name.*", " (similar name)", regex=True).value_counts().to_dict(),
               "inferred_moves_2025_26": int(len(M)), "inferred_check": M.announcement.value_counts().to_dict()}
    return {"announced": R, "inferred": M, "clubs": C, "summary": summary}


if __name__ == "__main__":
    import json
    V = verify()
    V["announced"].to_csv(ANN.replace(".csv", "_matched.csv"), index=False)
    V["inferred"].to_csv(ANN.replace(".csv", "_inferred_moves_checked.csv"), index=False)
    from panna.download import export
    export(ANN.replace(".csv", "_matched.csv"), ANN.replace(".csv", "_inferred_moves_checked.csv"))
    print(json.dumps(V["summary"], indent=1, default=str))
