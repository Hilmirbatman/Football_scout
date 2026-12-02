"""Scraped signing announcements for one held-out transfer window, used to check the inferred moves.

Window: summer 2025 (transfer dates 15 May - 2 Sep 2025), i.e. the window into the final test season 2025/26.
Clubs:  every club in the 2025/26 Premier League, Championship and League One (the destinations of English moves up a
        division), as listed in our own lineup data.
Source: each club's "2025–26 <club> season" article on English Wikipedia, read through the MediaWiki API
        (action=parse, wikitext). Its transfer tables ("In", "Loaned in", "Out", "Loaned out") list every announced
        move with a date, and cite the announcement itself, usually the club's official website. We keep every
        cited URL and flag the official club one, so each record can be traced to the announcement.
Politeness: one request per second, a descriptive User-Agent, and every page cached in data/pannadata/raw/wiki/
        (with its revision id and fetch time), so a re-run makes no requests.

    python3 -m panna.announcements          # fetch + parse -> data/pannadata/processed/announcements_2025_summer.csv
"""
from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pandas as pd

from panna.download import PROCESSED, RAW, export

API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "dtu-02807-course-project/1.0 (educational; contact via course)"}
WIKI = os.path.join(RAW, "wiki")
OUT = os.path.join(PROCESSED, "announcements_2025_summer.csv")
WINDOW = (pd.Timestamp("2025-05-15"), pd.Timestamp("2025-09-02"))
SEASON_TITLE = "2025–26"
MEDIA = ("bbc.", "nytimes.", "theathletic", "twitter.", "x.com", "skysports", "yahoo", "espn", "transfermarkt",
         "football.london", "examiner", "mirror.", "thesun", "dailymail", "independent", "guardian", "telegraph",
         "talksport", "goal.com", "efl.com", "premierleague.com", "lancs", "chroniclelive", "liverpoolecho",
         "manchestereveningnews", "birminghammail", "walesonline", "dailypost", "instagram", "facebook", "youtube",
         "kentonline", "leicestermercury", "nottinghampost", "derbytelegraph", "hulldailymail", "plymouthherald",
         "bristolpost", "stokesentinel", "yorkshirepost", "thestar", "northern", "express", "standard.co.uk",
         "football-league", "eurosport", "fotmob", "soccerway", "web.archive.org")
_last = [0.0]


def _get(params: dict, tries: int = 5) -> dict:
    """One API call, at most one request every 3 s; on HTTP 429/503 wait as the server asks (Retry-After)."""
    import urllib.error
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json", "formatversion": 2, "maxlag": 5})
    for attempt in range(tries):
        wait = 3.0 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                _last[0] = time.time()
                return json.load(r)
        except urllib.error.HTTPError as e:
            _last[0] = time.time()
            if e.code not in (429, 503) or attempt == tries - 1:
                raise
            time.sleep(float(e.headers.get("Retry-After") or 30 * (attempt + 1)))


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", s).strip()


def find_title(team: str) -> str | None:
    """Wikipedia title of the club's 2025-26 season article."""
    d = _get({"action": "query", "list": "prefixsearch", "pssearch": f"{SEASON_TITLE} {team}", "pslimit": 10})
    key = [w for w in norm(team).split() if len(w) > 2 and w not in {"town", "city", "united", "county", "rovers", "athletic"}]
    key = key or norm(team).split()
    for h in d["query"]["prefixsearch"]:
        t = h["title"]
        if t.startswith(SEASON_TITLE) and t.endswith("season") and all(k in norm(t) for k in key[:1]) \
                and "women" not in t.lower() and "u21" not in t.lower():
            return t
    return None


def page(title: str) -> dict:
    os.makedirs(WIKI, exist_ok=True)
    path = os.path.join(WIKI, re.sub(r"[^\w.-]", "_", title) + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    d = _get({"action": "parse", "page": title, "prop": "wikitext|revid", "redirects": 1})["parse"]
    rec = {"title": d["title"], "revid": d["revid"], "wikitext": d["wikitext"],
           "url": "https://en.wikipedia.org/w/index.php?oldid=" + str(d["revid"]),
           "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    json.dump(rec, open(path, "w"))
    return rec


# ---------------------------------------------------------------- a small template-aware wikitable parser
def _split_top(s: str, seps: tuple[str, ...]) -> list[str]:
    """Split s at any of seps, but only outside {{ }}, [[ ]] and <ref>...</ref>."""
    out, cur, i, depth_t, depth_l, in_ref = [], [], 0, 0, 0, False
    while i < len(s):
        if s.startswith("<ref", i) and not s.startswith("<references", i):
            j = s.find(">", i)
            if j > 0 and s[j - 1] != "/":
                in_ref = True
        if in_ref and s.startswith("</ref>", i):
            in_ref = False
            cur.append("</ref>")
            i += 6
            continue
        if s.startswith("{{", i):
            depth_t += 1; cur.append("{{"); i += 2; continue
        if s.startswith("}}", i) and depth_t:
            depth_t -= 1; cur.append("}}"); i += 2; continue
        if s.startswith("[[", i):
            depth_l += 1; cur.append("[["); i += 2; continue
        if s.startswith("]]", i) and depth_l:
            depth_l -= 1; cur.append("]]"); i += 2; continue
        if not (depth_t or depth_l or in_ref):
            hit = next((p for p in seps if s.startswith(p, i)), None)
            if hit:
                out.append("".join(cur)); cur = []; i += len(hit); continue
        cur.append(s[i]); i += 1
    out.append("".join(cur))
    return out


def _cells(row: str, marker: str) -> list[tuple[str, int]]:
    """Cells of one table row as (value, rowspan)."""
    row = row.strip()
    if row.startswith(marker):
        row = row[1:]
    parts = _split_top(row, (marker * 2, "\n" + marker, "||", "\n|", "\n!"))
    cells = []
    for p in parts:
        p = p.strip().lstrip("!").strip()
        sub = _split_top(p, ("|",))
        attr, val = (sub[0], sub[-1]) if len(sub) > 1 and "=" in sub[0] and "[[" not in sub[0] and "{{" not in sub[0] \
            else ("", p)
        m = re.search(r'rowspan\s*=\s*"?(\d+)', attr)
        cells.append((val.strip(), int(m.group(1)) if m else 1))
    return cells


def _text(cell: str) -> str:
    c = re.sub(r"<ref[^>]*/>|<ref.*?</ref>", "", cell, flags=re.S)
    m = re.search(r"\{\{\s*sortname\s*\|([^|}]*)\|([^|}]*)", c, re.I)
    if m:
        return f"{m.group(1).strip()} {m.group(2).strip()}"
    links = re.findall(r"\[\[([^\]|]*)(?:\|([^\]]*))?\]\]", c)
    if links:
        t, disp = links[-1]
        return (disp or t).strip()
    c = re.sub(r"\{\{\s*(?:tooltip|abbr|abbrlink)\s*\|([^|}]*)[^{}]*\}\}", r"\1", c, flags=re.I)
    c = re.sub(r"\{\{[^{}]*\}\}", "", c)
    return re.sub(r"<[^>]+>|'''?", "", c).strip()


def _player(cell: str) -> tuple[str, str]:
    """(name, wikipedia link target)."""
    c = re.sub(r"<ref.*?</ref>", "", cell, flags=re.S)
    m = re.search(r"\{\{\s*sortname\s*\|([^|}]*)\|([^|}]*)(?:\|([^|}]*))?", c, re.I)
    if m:
        name = f"{m.group(1).strip()} {m.group(2).strip()}"
        return name, (m.group(3) or name).strip()
    m = re.search(r"\[\[([^\]|]*)(?:\|([^\]]*))?\]\]", c)
    if m:
        return (m.group(2) or m.group(1)).strip(), m.group(1).strip()
    return _text(cell), ""


def _urls(cell: str) -> list[str]:
    return re.findall(r"url\s*=\s*(https?://[^\s|}]+)", cell)


def tables(wikitext: str) -> list[tuple[str, list[dict]]]:
    """(section title, rows as dicts header->raw cell) for each wikitable under a transfer section."""
    out = []
    # every top-level table, labelled by the nearest heading or bold caption line above it
    labels = [(m.start(), m.group(2).strip()) for m in re.finditer(r"^(={2,4})\s*([^=]+?)\s*\1\s*$", wikitext, re.M)]
    labels += [(m.start(), m.group(1).strip()) for m in re.finditer(r"^'{3}([^'\n]+)'{3}\s*$", wikitext, re.M)]
    labels.sort()
    # look for the first table between a matching label and the next label (an unclosed table elsewhere on the
    # page can then not swallow the rest of the page)
    for (start, title), (end, _) in zip(labels, labels[1:] + [(len(wikitext), "")]):
        if not re.search(r"\b(in|out)\b|loan|transferred", title, re.I) \
                or re.search(r"contract|squad|kit|friend|statistic|appearance|goalscorer", title, re.I):
            continue
        body = wikitext[start:end]
        t0 = body.find("{|")
        if t0 < 0:
            continue
        i = body.find("|}", t0)
        i = len(body) if i < 0 else i
        tbl = body[t0 + 2:i]
        rows = _split_top(tbl, ("\n|-",))
        rows[0] = rows[0].split("\n", 1)[1] if "\n" in rows[0] else ""   # drop the table attributes line; a header may follow
        header, recs, pending = None, [], {}
        for r in rows:
            r = r.strip()
            if r.startswith("!"):
                h = _cells(r, "!")
                if len(h) >= 3:                       # a real header (not a "! colspan=6 | First team" divider)
                    header, pending = [norm(_text(v)) for v, _ in h], {}
                continue
            if header and r.startswith("|"):
                given = _cells(r, "|")
                cells, gi = [], 0
                for col in range(len(header)):
                    if col in pending and pending[col][1] > 0:          # filled by a rowspan from above
                        cells.append(pending[col][0])
                        pending[col] = (pending[col][0], pending[col][1] - 1)
                    elif gi < len(given):
                        v, span = given[gi]
                        gi += 1
                        cells.append(v)
                        if span > 1:
                            pending[col] = (v, span - 1)
                if len(cells) == len(header) and gi == len(given):
                    recs.append(dict(zip(header, cells)))
        out.append((title, recs))
    return out


def _col(rec: dict, *keys) -> str:
    for k in rec:
        if any(k.startswith(x) or x in k.split() for x in keys):
            return rec[k]
    return ""


def parse_page(team: str, rec: dict) -> pd.DataFrame:
    rows = []
    for section, recs in tables(rec["wikitext"]):
        s = section.lower()
        direction = "in" if re.search(r"\bin\b", s) else "out"
        loan = "loan" in s
        for r in recs:
            name, link = _player(_col(r, "name", "player"))
            ref_cell = " ".join(v for v in r.values() if "url" in v)
            urls = _urls(ref_cell)
            official = [u for u in urls if not any(mdm in u for mdm in MEDIA)]
            date_txt = _text(_col(r, "date", "date from"))
            rows.append({"team": team, "section": section, "direction": direction, "loan": loan,
                         "date_text": date_txt, "date": pd.to_datetime(date_txt, errors="coerce", dayfirst=True),
                         "position": _text(_col(r, "pos")), "player": name, "player_wiki": link,
                         "other_club": _text(_col(r, "from", "to", "club")), "fee": _text(_col(r, "fee")),
                         "official_url": official[0] if official else "", "all_urls": " ".join(urls),
                         "wiki_title": rec["title"], "wiki_revision_url": rec["url"], "fetched_at": rec["fetched_at"]})
    return pd.DataFrame(rows)


def clubs_2025_26() -> pd.DataFrame:
    from panna.events import STAGE
    rows = []
    for comp in ["EPL", "Championship", "League_One"]:
        M = pd.read_parquet(os.path.join(STAGE, comp, "2025-2026", "lineups.parquet"))
        n = M.groupby(["team_id", "team_name"]).match_id.nunique().rename("league_matches_with_lineups").reset_index()
        rows.append(n.assign(competition=comp))
    return pd.concat(rows, ignore_index=True)


def scrape() -> pd.DataFrame:
    C = clubs_2025_26()
    known = {}
    clubs_file = OUT.replace(".csv", "_clubs.csv")
    if os.path.exists(clubs_file):                      # titles found earlier: no search requests on a re-run
        known = pd.read_csv(clubs_file).dropna(subset=["wiki_title"]).set_index("team_id").wiki_title.to_dict()
    parts, titles = [], []
    for _, c in C.iterrows():
        t = known.get(c.team_id) or find_title(c.team_name)
        titles.append(t)
        if t is None:
            print(f"  no season article found for {c.team_name}")
            continue
        df = parse_page(c.team_name, page(t))
        parts.append(df.assign(team_id=c.team_id, competition=c.competition))
    C["wiki_title"] = titles
    os.makedirs(PROCESSED, exist_ok=True)
    C.to_csv(clubs_file, index=False)
    A = pd.concat(parts, ignore_index=True)
    A["in_window"] = A.date.between(*WINDOW)
    A["parsed"] = A.date.notna() & (A.player.fillna("") != "")
    A.to_csv(OUT, index=False)
    export(OUT, clubs_file)
    print(f"{C.wiki_title.notna().sum()} of {len(C)} clubs found; {len(A):,} transfer rows, "
          f"{A.in_window.sum():,} in the summer-2025 window; {(~A.parsed).sum()} rows without a date or name")
    return A


if __name__ == "__main__":
    scrape()
