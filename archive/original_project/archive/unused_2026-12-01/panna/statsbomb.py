"""StatsBomb open data (github.com/statsbomb/open-data): pressure statistics per player and match.

    python3 -m panna.statsbomb          # ~1 h: stream every men's match, keep only the extracted tables

pannadata (Opta) has no pressure events: a pressure is an off-ball action (a player closing down the ball carrier),
and only StatsBomb logs it. StatsBomb's free data covers selected competitions (2015/16 big five, Barcelona/Messi
La Liga seasons, PSG 2021-23, Leverkusen 2023/24, World Cups, Euros, Copa America 2024, AFCON 2023, MLS 2023, ...).

Raw event files (~3.5 MB each, ~6 GB in all) are read straight from GitHub into memory and never written to disk;
only competitions/matches/lineups json (small) are cached in ~/.cache/statsbomb/raw. Output in PROCESSED:
    sb_matches.parquet       one row per match (competition, season, date, teams, score)
    sb_player_match.parquet  one row per player and match: minutes, position, pressures (by third, counterpresses,
                             regains within 5 s), defensive actions, passes (and under pressure), carries, shots, xG
    sb_team_match.parquet    team totals per match (passes, possession share) for possession adjustment

Pitch: StatsBomb's 120 x 80 yards, each team attacking towards x = 120. Thirds: x < 40, 40-80, > 80.
Regain (FBref's definition): the pressing team gains possession within 5 seconds of the pressure.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from panna.download import PROCESSED, export

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"
SB = os.path.expanduser("~/.cache/statsbomb")
RAW, PARTS = os.path.join(SB, "raw"), os.path.join(SB, "parts")
UA = {"User-Agent": "dtu-02807-course-project"}
COUNT = ["Pressure", "Ball Recovery", "Interception", "Block", "Clearance", "Dribbled Past", "Foul Committed",
         "Pass", "Carry", "Dribble", "Shot", "Miscontrol", "Dispossessed", "Ball Receipt*"]


def get(path: str, cache: bool = True, tries: int = 4):
    f = os.path.join(RAW, path)
    if cache and os.path.exists(f):
        return json.load(open(f, encoding="utf-8"))
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + path, headers=UA), timeout=120) as r:
                b = r.read()
            break
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
    if cache:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f, "wb").write(b)
    return json.loads(b)


def clock(s) -> float:
    m, sec = str(s).split(":")[:2]
    return int(m) + float(sec) / 60


def t_sec(e) -> float:
    h, m, s = e["timestamp"].split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def extract(match_id: int):
    ev = get(f"events/{match_id}.json", cache=False)
    lu = get(f"lineups/{match_id}.json")
    tm_ = lambda e: e["minute"] + e["second"] / 60
    end = max(tm_(e) for e in ev if e["period"] <= 4)            # period 5 = penalty shoot-out, not played time
    # minutes from the events (lineup position spans are unreliable): on at kick-off (Starting XI) or when subbed on,
    # off when subbed off or sent off
    on, mins = {}, {}
    def off(pid, t):
        if pid in on:
            mins[pid] = mins.get(pid, 0) + max(t - on.pop(pid), 0)
    for e in sorted(ev, key=lambda e: e["index"]):
        if e["period"] > 4:
            break
        typ, t = e["type"]["name"], tm_(e)
        if typ == "Starting XI":
            for q in e["tactics"]["lineup"]:
                on[q["player"]["id"]] = 0.0
        elif typ == "Substitution":
            off(e["player"]["id"], t); on[e["substitution"]["replacement"]["id"]] = t
        else:
            card = ((e.get("foul_committed") or {}).get("card") or (e.get("bad_behaviour") or {}).get("card") or {}).get("name")
            if card in ("Red Card", "Second Yellow") and "player" in e:
                off(e["player"]["id"], t)
    for pid in list(on):
        off(pid, end)
    rows = {}
    for t in lu:
        for p in t["lineup"]:
            spans = [(clock(q["from"]), clock(q["to"]) if q.get("to") else end, q["position"]) for q in p.get("positions", [])]
            main = max(spans, key=lambda s: s[1] - s[0])[2] if spans else None
            rows[p["player_id"]] = dict(match_id=match_id, team=t["team_name"], player_id=p["player_id"],
                                        player_name=p["player_name"], nickname=p.get("player_nickname"),
                                        country=(p.get("country") or {}).get("name"), minutes=mins.get(p["player_id"], 0),
                                        position=main, started=any(q.get("start_reason") == "Starting XI" for q in p.get("positions", [])))
    for r in rows.values():
        for k in COUNT:
            r[k] = 0
        r.update(press_def=0, press_mid=0, press_att=0, counterpress=0, regain=0, pass_cmp=0, pass_up=0,
                 pass_up_cmp=0, tackle=0, tackle_won=0, aerial=0, xg=0.0, prog_pass=0)
    team = {}
    ev = sorted(ev, key=lambda e: e["index"])
    for i, e in enumerate(ev):
        typ, tm = e["type"]["name"], e["team"]["name"]
        T = team.setdefault(tm, dict(match_id=match_id, team=tm, passes=0, pass_cmp=0, pressures=0, poss_sec=0.0))
        if typ == "Pass":
            T["passes"] += 1
            T["pass_cmp"] += "outcome" not in e["pass"]
        if typ == "Pressure":
            T["pressures"] += 1
        r = rows.get((e.get("player") or {}).get("id"))
        if r is None:
            continue
        if typ in r:
            r[typ] += 1
        x = (e.get("location") or [None])[0]
        if typ == "Pressure":
            if x is not None:
                r["press_def" if x < 40 else "press_mid" if x < 80 else "press_att"] += 1
            r["counterpress"] += bool(e.get("counterpress"))
            # regain: own team has the ball within 5 s after the pressure ends, in a new possession
            t0 = t_sec(e) + e.get("duration", 0)
            for f in ev[i + 1:]:
                if f["period"] != e["period"] or t_sec(f) > t0 + 5:
                    break
                if f["possession_team"]["name"] == tm and f["possession"] != e["possession"]:
                    r["regain"] += 1
                    break
        elif typ == "Pass":
            ok = "outcome" not in e["pass"]
            r["pass_cmp"] += ok
            if e.get("under_pressure"):
                r["pass_up"] += 1
                r["pass_up_cmp"] += ok
            end_x = e["pass"].get("end_location", [None])[0]
            if ok and x is not None and end_x is not None and end_x - x >= 10 and end_x > 60:
                r["prog_pass"] += 1
        elif typ == "Duel":
            d = e["duel"]["type"]["name"]
            if d == "Tackle":
                r["tackle"] += 1
                r["tackle_won"] += e["duel"].get("outcome", {}).get("name") in ("Won", "Success", "Success In Play", "Success Out")
            elif d == "Aerial Lost":
                r["aerial"] += 1
        elif typ == "Shot":
            r["xg"] += e["shot"].get("statsbomb_xg", 0)
    # possession share from possession durations (sum of event durations by possession team)
    for e in ev:
        if e["possession_team"]["name"] in team:
            team[e["possession_team"]["name"]]["poss_sec"] += e.get("duration", 0) or 0
    tot = sum(T["poss_sec"] for T in team.values()) or 1
    for T in team.values():
        T["possession"] = T["poss_sec"] / tot
    P = pd.DataFrame(rows.values())
    return P[P.minutes > 0], pd.DataFrame(team.values())


def run(workers: int = 6):
    os.makedirs(PARTS, exist_ok=True)
    comps = [c for c in get("competitions.json") if c["competition_gender"] == "male"]
    M = []
    for c in comps:
        for m in get(f"matches/{c['competition_id']}/{c['season_id']}.json"):
            M.append(dict(match_id=m["match_id"], competition=c["competition_name"], season=c["season_name"],
                          competition_id=c["competition_id"], season_id=c["season_id"], date=m["match_date"],
                          home=m["home_team"]["home_team_name"], away=m["away_team"]["away_team_name"],
                          home_score=m["home_score"], away_score=m["away_score"]))
    M = pd.DataFrame(M).drop_duplicates("match_id")
    M.to_parquet(os.path.join(PROCESSED, "sb_matches.parquet"))
    print(f"{len(M):,} men's matches in {len(comps)} competition-seasons", flush=True)
    t0 = time.time()
    for k, (cs, g) in enumerate(M.groupby(["competition_id", "season_id"])):
        part = os.path.join(PARTS, f"{cs[0]}_{cs[1]}.pkl")
        if os.path.exists(part):
            continue
        with ThreadPoolExecutor(workers) as ex:
            out = list(ex.map(extract, g.match_id))
        pd.to_pickle((pd.concat([a for a, _ in out]), pd.concat([b for _, b in out])), part)
        print(f"{k + 1}/{M.groupby(['competition_id', 'season_id']).ngroups} {g.competition.iat[0]} {g.season.iat[0]}: "
              f"{len(g)} matches, {time.time() - t0:.0f} s", flush=True)
    parts = [pd.read_pickle(os.path.join(PARTS, f)) for f in sorted(os.listdir(PARTS))]
    PM = pd.concat([a for a, _ in parts], ignore_index=True)
    TM = pd.concat([b for _, b in parts], ignore_index=True)
    PM.to_parquet(os.path.join(PROCESSED, "sb_player_match.parquet"))
    TM.to_parquet(os.path.join(PROCESSED, "sb_team_match.parquet"))
    export(*[os.path.join(PROCESSED, f) for f in ("sb_matches.parquet", "sb_player_match.parquet", "sb_team_match.parquet")])
    print(f"done: {len(PM):,} player-matches, {PM.player_id.nunique():,} players, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        a, b = extract(3869685)        # 2022 World Cup final
        print(a.sort_values("Pressure", ascending=False).head(8).to_string()); print(b.to_string())
    else:
        run()


NAME_STOP = {"de", "da", "do", "dos", "das", "del", "della", "van", "von", "der", "den", "al", "el", "bin", "ben", "abu",
             "jr", "junior", "mohamed", "mohammed", "muhammad", "jose", "juan", "luis", "carlos"}


# ---------------------------------------------------------------- link to pannadata (Opta) --------------------------
def link():
    """StatsBomb player id -> pannadata player id, through shared matches.

    1. matches: same date (±1 day, time zones) and both team names sharing a word (club stop-words removed);
       if only one team name matches, the pairing must be the only one that day
    2. players: inside a linked match and team, the Opta player sharing most name words (StatsBomb full name and
       nickname vs Opta shown, first and last name; accents removed); ties are broken by minutes played (within 5)
       (words of <= 2 letters and particles like 'de', 'van', 'al' and very common first names do not count)
    3. a StatsBomb player gets the pannadata id he is matched to most often, if that is >= 60% of his linked matches
    Writes PROCESSED/sb_link.csv (sb_player_id, player_id, matches, share) and sb_match_link.csv.
    """
    from panna.download import fetch
    from panna.market import STOP, norm
    M = pd.read_parquet(os.path.join(PROCESSED, "sb_matches.parquet"))
    PM = pd.read_parquet(os.path.join(PROCESSED, "sb_player_match.parquet"))
    O = pd.read_parquet(fetch("opta_lineups.parquet", quiet=True),
                        columns=["match_id", "match_date", "player_id", "player_name", "team_name", "minutes_played", "competition", "season"])
    O["date"] = pd.to_datetime(O.match_date.str[:10])
    N = pd.read_parquet(fetch("opta_players.parquet", quiet=True), columns=["player_id", "first_name", "last_name"]).drop_duplicates("player_id")
    tw = lambda s: set(norm(s)) - STOP
    # ---- 1. matches
    OM = (O.drop_duplicates(["match_id", "team_name"])[["match_id", "date", "team_name"]]
          .rename(columns={"match_id": "opta_match", "date": "d"}))
    M["date"] = pd.to_datetime(M.date)
    cand = []
    for shift in (0, -1, 1):
        j = M[["match_id", "date", "home", "away"]].assign(d=M.date + pd.Timedelta(days=shift)).merge(OM, on="d")
        j = j[[bool(tw(o) & (tw(h) | tw(a))) for o, h, a in zip(j.team_name, j.home, j.away)]]
        cand.append(j.assign(shift=abs(shift)))
    C = pd.concat(cand)
    n = C.groupby(["match_id", "opta_match", "shift"]).team_name.nunique().rename("teams").reset_index()
    n = n.sort_values(["match_id", "teams", "shift"], ascending=[True, False, True])
    best = n.groupby("match_id").head(1)
    nper = n.groupby("match_id").size()
    ok = (best.teams == 2) | best.match_id.map(nper).eq(1)
    ML = best[ok][["match_id", "opta_match", "teams"]]
    ML.to_csv(os.path.join(PROCESSED, "sb_match_link.csv"), index=False)
    print(f"matches linked: {len(ML):,} of {len(M):,}", flush=True)
    # ---- 2. players within linked matches (teams paired by name words)
    S = PM.merge(ML, on="match_id")
    Op = O[O.match_id.isin(ML.opta_match)].merge(N, on="player_id", how="left")
    nw = lambda *xs: set(w for x in xs for w in norm(x) if len(w) > 2 and w not in NAME_STOP)
    Op["words"] = [nw(a, b, c) for a, b, c in zip(Op.player_name, Op.first_name, Op.last_name)]
    S["words"] = [nw(a, b) for a, b in zip(S.player_name, S.nickname)]
    j = S[["match_id", "opta_match", "team", "player_id", "words", "minutes"]].rename(columns={"player_id": "sb_player_id"}).merge(
        Op[["match_id", "team_name", "player_id", "words", "minutes_played"]].rename(columns={"match_id": "opta_match"}),
        on="opta_match", suffixes=("", "_o"))
    j = j[[bool(tw(a) & tw(b)) or a == b for a, b in zip(j.team, j.team_name)]]
    j["shared"] = [len(a & b) for a, b in zip(j.words, j.words_o)]
    j = j[j.shared > 0]
    j["mdiff"] = (j.minutes - j.minutes_played).abs()
    j = j.sort_values(["shared", "mdiff"], ascending=[False, True]).groupby(["match_id", "sb_player_id"]).head(1)
    v = j.groupby(["sb_player_id", "player_id"]).size().rename("matches").reset_index()
    tot = v.groupby("sb_player_id").matches.transform("sum")
    v["share"] = v.matches / tot
    L = v.sort_values("matches", ascending=False).groupby("sb_player_id").head(1)
    L = L[L.share >= 0.6]
    # a pannadata id claimed by several StatsBomb ids: keep the one with most shared matches
    L = L.sort_values("matches", ascending=False).drop_duplicates("player_id")
    L.to_csv(os.path.join(PROCESSED, "sb_link.csv"), index=False)
    linked = PM[PM.match_id.isin(ML.match_id)].player_id.nunique()
    print(f"players linked: {len(L):,} of {linked:,} StatsBomb players in linked matches ({PM.player_id.nunique():,} in all)")
    export(os.path.join(PROCESSED, "sb_link.csv"), os.path.join(PROCESSED, "sb_match_link.csv"))
    return L
