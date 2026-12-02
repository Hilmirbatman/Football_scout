"""Generate 00_data_cleaning.ipynb: where the data comes from and how it is cleaned (read-only; uses the cached
downloads in ~/.cache/pannadata and the coverage / profile tables written by `python -m panna.build --all`)."""
import os

import nbformat as nbf

C = []
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C.append(md("""# 00 · Data: sources, cleaning and quality checks
The rest of the project is built on one cleaned dataset. This notebook shows where it comes from, what we removed or corrected, and how much data is left after each step.

**Pipeline**
```
pannadata release (GitHub, Opta-style)   ->  raw/     5.9 GB, 61 files (events per league, lineups, fixtures, players)
  panna.events.stage_season               ->  stage/   1.4 GB, one folder per league-season + qc.json
  panna.profiles / panna.inventory        ->  processed/profiles_all.parquet, coverage_all.csv
  panna.matches                           ->  processed/match_results.pkl (shots, xG, match table)
```
Data lives in `~/.cache/pannadata` (a hidden folder; Finder: Cmd+Shift+G), not in the iCloud-synced project folder, because iCloud offloads large files and reads then hang.

```
python -m panna.build --all     # downloads + cleaning, ~22 min after downloads
python panna/make_nb00.py       # regenerate this notebook
```"""))
C.append(code("""import json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
from panna.download import CACHE, RAW, PROCESSED
from panna import events as EV
HERE = os.path.abspath("data/pannadata")
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
def tidy(ax, grid="y"):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)
def size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e9
print("data folder:", CACHE)
for sub in ("raw", "stage", "processed"):
    print(f"  {sub:<10} {size(os.path.join(CACHE, sub)):5.2f} GB")"""))

C.append(md("""## 1 · Sources and provenance
Every file is downloaded once from the public release `github.com/peteowen1/pannadata` (tag `opta-latest`). `sources.csv` records the URL, size, the release's timestamp for that file (the snapshot date), when we downloaded it and a SHA-256 checksum, so the exact data can be re-checked later."""))
C.append(code("""S = pd.read_csv(f"{HERE}/sources.csv")
S["GB"] = S.bytes / 1e9
S["kind"] = np.where(S.file.str.startswith("events_"), "events (one file per league)", S.file)
k = S.groupby("kind").agg(files=("file", "size"), GB=("GB", "sum")).sort_values("GB", ascending=False)
display(k.round(3))
print(f"{len(S)} files, {S.GB.sum():.2f} GB; release snapshots {S.release_updated_at.min()[:10]} to {S.release_updated_at.max()[:10]}")"""))

C.append(md("""## 2 · What a raw event looks like
One row per on-ball event (pass, shot, tackle, ...). `type_id` is Opta's event type, `outcome` 1 = successful, `qualifier_json` holds extra tags (e.g. cross, header, big chance), coordinates are 0-100. Below: the first events of one EPL 2023/24 match, read with the same function the pipeline uses."""))
C.append(code("""COMP, SEASON = "EPL", "2023-2024"
E = EV.read_events(COMP, SEASON)
L = EV.read_lineups(COMP, SEASON)
M = EV.minutes_table(L)
print(f"{COMP} {SEASON}: {len(E):,} raw event rows, {E.match_id.nunique()} matches; {len(L):,} lineup rows -> {len(M):,} after de-duplication")
mE = E[E.match_id == E.match_id.iloc[0]]
ex = mE[mE.type_id.isin([1, 3, 7, 13, 14, 15, 16])].iloc[10:18].copy()   # open play (the first rows are team set-up records)
ex["qualifier_json"] = ex.qualifier_json.str.slice(0, 50) + "..."
display(ex)"""))

C.append(md("""### Which event is which?
`type_id` is Opta's F24 event code; the release stores only the number. The names below come from the open-source **socceraction** library (Decroos, Bransen, Van Haaren & Davis, *Actions Speak Louder than Goals: Valuing Player Actions in Soccer*, KDD 2019), file `socceraction/data/opta/loader.py`, which maps every Opta code to a name. Their SPADL format is the standard way to turn Opta events into on-ball actions.
- **On-ball actions we use** (`ACTION_TYPES` in `panna/events.py`): pass 1, take on 3, tackle 7, interception 8, save 10, claim 11, clearance 12, shots 13–16 (miss, post, attempt saved, goal), punch 41, aerial 44, challenge 45, ball recovery 49, dispossessed 50, error 51, keeper pick-up 52, smother 54, ball touch 61, blocked pass 74, and a few more.
- **Bookkeeping events, not actions:** team set up 34, start / end of a period 32 / 30, player on / off 19 / 18, delays 27 / 28, formation change 40, card 17. These have no player or a placeholder location, which is why they show up in 3a.
- **Qualifiers** (`qualifier_json`) add detail to an event, e.g. 2 = cross, 1 = long ball, 5 = free kick, 6 = corner, 9 = penalty, 15 = head, 140/141 = pass end x/y. Opta's own definitions are in its event glossary (Stats Perform, "Opta event definitions")."""))
C.append(code("""ev_counts = (E.type_id.value_counts().rename("rows").to_frame()
             .assign(name=lambda d: d.index.map(lambda t: EV.OPTA_TYPES.get(int(t), "?")),
                     used_as_action=lambda d: d.index.isin(EV.ACTION_TYPES),
                     share=lambda d: (d.rows / d.rows.sum()).round(3)))
ev_counts.index = ev_counts.index.astype(int); ev_counts.index.name = "type_id"
display(ev_counts.head(25))
print(f"on-ball action types cover {ev_counts.loc[ev_counts.used_as_action, 'share'].sum():.1%} of all event rows")"""))
C.append(md("""## 3 · Cleaning one league-season, step by step (EPL 2023/24)
The same steps run on all 812 league-seasons (`panna.events.season_tables`).

**3a · Missing and placeholder coordinates.** Some events have no location, or `(0, 0)` as a placeholder. They are marked invalid (not deleted: they still count as, say, a foul, but they get no zone and cannot start a pass in the network)."""))
C.append(code("""valid = E.x.notna() & E.y.notna() & ~((E.x == 0) & (E.y == 0))
pid = E.player_id.fillna("") != ""
t = pd.DataFrame({"rows": [len(E), int((~valid).sum()), int((~pid).sum())]},
                 index=["all event rows", "no / placeholder (0,0) location", "not attributed to a player"])
t["share"] = (t.rows / len(E)).round(3); display(t)
print("most common event types without a player (type_id):", E.loc[~pid, "type_id"].value_counts().head(6).to_dict())"""))
C.append(md("""**3b · Pitch orientation, checked from the data rather than assumed.**
- **x:** if x points at the opponent's goal, almost all shots have x > 50. Otherwise x is flipped.
- **y:** we want 0 = left touchline. Starters listed on the *left* side should have a smaller average y than those on the right. Opta's raw y runs the other way, so the check says flip."""))
C.append(code("""o = EV.orientation(E.assign(player_id=E.player_id.fillna("")), M)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})
shots = E[valid & E.type_id.isin(EV.SHOT_TYPES)]
side = M[M.is_starter.astype(bool) & M.position_side.isin(["Left", "Right"]) & (M.position != "Goalkeeper")]
j = E[valid & pid][["match_id", "player_id", "y"]].merge(side[["match_id", "player_id", "position_side"]], on=["match_id", "player_id"])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
ax = axs[0]; ax.hist(shots.x, bins=50, color=BLUE); ax.axvline(50, color=MUTED, ls="--", lw=1)
ax.set_title(f"Shot x: {o['share_shots_x_gt_50']:.1%} beyond halfway -> no flip", loc="left", fontsize=10.5, color=INK); ax.set_xlabel("x (raw)", color=MUTED); tidy(ax)
ax = axs[1]
for s_, c_ in (("Left", BLUE), ("Right", ORANGE)):
    ax.hist(j.y[j.position_side == s_], bins=50, alpha=0.6, color=c_, label=f"listed {s_.lower()}")
ax.set_title("Raw y of left- vs right-sided starters -> flip y", loc="left", fontsize=10.5, color=INK); ax.set_xlabel("y (raw)", color=MUTED)
ax.legend(frameon=False, fontsize=9); tidy(ax); plt.tight_layout(); plt.show()"""))
C.append(md("""**3c · Usable matches.** A match is used for player features only if *both* teams have at least 100 player-attributed passes with valid start and end coordinates, and the match has lineups (we need minutes played). Matches that fail keep their lineups and result, but none of their events are used and their minutes are not counted in the per-90 denominators, so missing events never turn into zeros."""))
C.append(code("""P = E[(E.type_id == 1) & pid]
end_valid = P.end_x.notna() & P.end_y.notna() & ~((P.end_x == 0) & (P.end_y == 0))
ok = P[valid.loc[P.index] & end_valid].groupby(["match_id", "team_id"]).size()
per_match = ok.groupby("match_id").agg(["min", "size"])
usable = set(per_match.index[(per_match["min"] >= EV.MIN_PASSES_TEAM) & (per_match["size"] == 2)]) & set(M.match_id)
print(f"passes with a player: {len(P):,}; with valid start and end: {end_valid.mean():.1%}")
print(f"matches with events {E.match_id.nunique()} -> usable {len(usable)}; fewest valid passes by one team in a match: {per_match['min'].min()}")
qc = json.load(open(f"{CACHE}/stage/{COMP}/{SEASON}/qc.json"))
print(f"pass receivers found (next event by a team-mate): {qc['share_completed_passes_with_receiver']:.1%}, "
      f"median gap pass end -> receiver {qc['median_gap_pass_end_to_receiver_m']:.1f} m")
del E, L"""))
C.append(md("""**Why a 100-pass threshold, if a dominated team can have few passes?** The rule is not about playing style. It is a check that the event feed is *complete*. In a fully recorded match even a heavily dominated side makes well over 100 passes: across all 112,680 matches with events in the 39 readable leagues, the team with the fewest passes in a complete match still made **133**, and 99.9% of matches have both teams above 187. Matches below 100 are not low-possession games but broken feeds: 0–2 passes in total, events stopping after 10 minutes, or an abandoned match.

The rule removes **15 matches** out of 112,680 (0.01%); in 10 of them only one team has any passes recorded. The threshold could be anywhere between about 70 and 130 with the same result."""))
C.append(code("""TP = pd.read_parquet(f"{PROCESSED}/team_passes_per_match.parquet")     # valid player passes per team and match, all leagues
pm_ = TP.groupby(["competition", "season", "match_id"]).passes.agg(["min", "max", "size"]).reset_index()
pm_.loc[pm_["size"] < 2, "min"] = 0          # only one team has passes recorded
fig, ax = plt.subplots(figsize=(8.5, 3))
ax.hist(pm_["min"].clip(upper=800), bins=np.arange(0, 810, 10), color=BLUE)
ax.axvline(EV.MIN_PASSES_TEAM, color=ORANGE, lw=2); ax.set_yscale("log")
ax.text(EV.MIN_PASSES_TEAM + 8, 3e3, "100-pass rule", color=ORANGE, fontsize=9)
ax.set_xlabel("passes by the team with fewer passes in the match", color=MUTED); ax.set_ylabel("matches (log scale)", color=MUTED)
ax.set_title("Complete matches never come close to the threshold", loc="left", fontsize=10.5, color=INK); tidy(ax); plt.tight_layout(); plt.show()
print(f"matches with events: {len(pm_):,}; removed by the rule: {(pm_['min'] < EV.MIN_PASSES_TEAM).sum()}")
print("lowest pass counts among kept matches:", sorted(pm_.loc[pm_['min'] >= EV.MIN_PASSES_TEAM, 'min'])[:5])
fx = pd.read_parquet(f"{RAW}/opta_fixtures.parquet", columns=["match_id", "match_date", "home_team", "away_team", "home_score", "away_score"])
low = pm_[pm_["min"] < 200].merge(fx, on="match_id").sort_values("min")
low["score"] = low.home_score.astype(str) + "-" + low.away_score.astype(str)
display(low[["competition", "match_date", "home_team", "away_team", "score", "min", "max"]].rename(columns={"min": "fewer passes", "max": "more passes"}).head(20))"""))
C.append(md("""**Reading it:** the removed matches have almost no events at all, or stop early. Belenenses v Benfica (0-7, Nov 2021) is a real abandoned match: Belenenses, hit by COVID, started with nine players and it was stopped after 48 minutes. Panionios v Aris (1-1) shows the case you might worry about: a dominated team with only 133 passes, and the match is **kept**."""))

C.append(md("""## 4 · All leagues: what survives
`coverage_all.csv` has one row per league-season with the counts after each step. **Windows:** `main` = 2016/17-2025/26 (used for the analysis), `history` = earlier seasons, `partial` = the unfinished 2026 seasons."""))
C.append(code("""cov = pd.read_csv(f"{HERE}/processed/coverage_all.csv")
main = cov[cov.window == "main"]
funnel = pd.Series({
    "matches indexed in the release": main.indexed_matches.sum(),
    "with lineups": main.lineup_matches.sum(),
    "with any events": main.event_matches.sum(),
    "usable events (both teams >= 100 valid passes)": main.usable_matches.sum()}, name="matches 2016/17-2025/26")
display(funnel.to_frame())
fig, ax = plt.subplots(figsize=(8, 2.6))
ax.barh(funnel.index[::-1], funnel.values[::-1], color=[BLUE, BLUE, BLUE, INK][::-1])
for i, v in enumerate(funnel.values[::-1]): ax.text(v, i, f" {v:,}", va="center", fontsize=9, color=INK)
ax.set_title("Matches left after each cleaning step (main window)", loc="left", fontsize=10.5, color=INK); tidy(ax, "x"); plt.tight_layout(); plt.show()
note = cov.events_note.fillna("").str.replace(r"\\(.*\\)", "", regex=True).str.strip()
lg = cov.assign(note=note).groupby("competition").agg(usable=("usable_matches", "sum"), note=("note", "max"))
print(f"{cov.competition.nunique()} men's domestic leagues; {(lg.usable > 0).sum()} with usable events")
display(lg[lg.usable == 0].note.value_counts().rename("leagues without usable events").to_frame())"""))
C.append(code("""H = main.pivot_table(index="competition", columns="season_start", values="usable_matches", aggfunc="sum").fillna(0)
H = H.loc[H.sum(1).sort_values(ascending=False).index]
H = H[H.sum(1) > 0]
fig, ax = plt.subplots(figsize=(9, 9))
ax.imshow(H.values, cmap="Blues", aspect="auto")
ax.set_yticks(range(len(H)), H.index, fontsize=8); ax.set_xticks(range(H.shape[1]), H.columns, fontsize=8)
for i in range(H.shape[0]):
    for k_ in range(H.shape[1]):
        v = int(H.values[i, k_])
        if v: ax.text(k_, i, v, ha="center", va="center", fontsize=6.5, color="white" if v > H.values.max() * 0.6 else INK)
ax.set_title("Usable matches per league and season", loc="left", fontsize=10.5, color=INK); ax.tick_params(colors=MUTED, length=0)
plt.tight_layout(); plt.show()"""))
C.append(md("""**Quality checks across all league-seasons** (each should be close to 1, or explained):"""))
C.append(code("""q = cov[cov.usable_matches > 0]
checks = pd.DataFrame({
    "share of shots beyond halfway (x direction)": q.share_shots_x_gt_50.describe()[["min", "50%"]],
    "passes with valid start + end": q.share_passes_valid_start_end.describe()[["min", "50%"]],
    "completed passes with a receiver": q.share_completed_passes_with_receiver.describe()[["min", "50%"]],
    "usable share of lineup matches": q.usable_share_of_lineup_matches.describe()[["min", "50%"]]}).T
checks.columns = ["worst league-season", "median"]; display(checks.round(3))
print("lowest usable shares (seasons where most matches have only lineups):")
display(q.nsmallest(5, "usable_share_of_lineup_matches")[["competition", "season", "lineup_matches", "usable_matches"]])
print("y direction:", q.y_status.str.split(" ").str[0].value_counts().to_dict(), "(assumed = too few wide players to check; Opta convention used)")
print("duplicate matches found:", int(cov.duplicate_matches.sum()))"""))

C.append(md("""## 5 · Players: from appearances to reliable profiles
A **profile** is one player at one club in one league-season. Features are per 90 *event* minutes (minutes in usable matches only). A profile is **reliable** when the player is an outfielder with at least 900 event minutes; only reliable profiles are used for clustering and the recruitment model. Lower-minute profiles are kept in the file but flagged."""))
C.append(code("""pr = pd.read_parquet(f"{HERE}/processed/profiles_all.parquet",
                     columns=["player_id", "season_start", "window", "is_gk", "lineup_minutes", "event_minutes", "reliable"])
pm = pr[pr.window == "main"]
steps = pd.Series({
    "profiles (any minutes)": len(pm),
    "with any event minutes": int((pm.event_minutes > 0).sum()),
    "outfield": int(((pm.event_minutes > 0) & ~pm.is_gk).sum()),
    ">= 900 event minutes (reliable)": int(pm.reliable.sum()),
    "distinct reliable players": pm.loc[pm.reliable, "player_id"].nunique()}, name="2016/17-2025/26")
display(steps.to_frame())
fig, ax = plt.subplots(figsize=(8, 2.8))
ax.hist(pm.event_minutes[(pm.event_minutes > 0) & ~pm.is_gk].clip(upper=4000), bins=80, color=BLUE)
ax.axvline(900, color=ORANGE, lw=2); ax.text(930, ax.get_ylim()[1] * 0.9, "900-minute cut", color=ORANGE, fontsize=9)
ax.set_xlabel("event minutes in the spell", color=MUTED); ax.set_title("Most profiles are short spells; the cut keeps regular players", loc="left", fontsize=10.5, color=INK)
tidy(ax); plt.tight_layout(); plt.show()
del pr"""))

C.append(md("""## 6 · Matches, shots and betting odds (for the match models, notebooks 09-10)
- **Shots:** event types 13-16 (miss, post, saved, goal) from the raw events, with distance, angle and Opta's tags. Own goals count for the score but are not used to fit xG.
- **Match table:** league fixtures with final score, joined to lineups and team xG. Only pre-match information is used as features.
- **Betting odds:** football-data.co.uk closing odds, downloaded manually, matched to our 2025 test matches by league, date (±1 day), score and team-name similarity, plus learned name aliases (e.g. "Wolves")."""))
C.append(code("""import pickle
MR = pickle.load(open(f"{PROCESSED}/match_results.pkl", "rb"))
mt = MR["matches"]
print(f"shots: {MR['counts']['shots']:,}; lineup rows: {MR['counts']['lineup_rows']:,}; matches: {len(mt):,} in {mt.competition.nunique()} leagues")
split = mt.season_start.map(lambda s: "train 2017-2023" if 2017 <= s <= 2023 else "validation 2024" if s == 2024 else "test 2025" if s == 2025 else "warm-up 2016 (ratings only)")
display(split.value_counts().rename("matches").to_frame())
OD = pickle.load(open(f"{PROCESSED}/odds_results.pkl", "rb"))
c = OD["coverage"]
print(f"odds matched for {int(c.matched.sum()):,} of {int(c.test_matches.sum()):,} test matches; "
      f"{(c.matched == 0).sum()} leagues not covered by the odds source: {', '.join(c.index[c.matched == 0])}")
del MR, OD"""))

C.append(md("""## Summary
| Step | Rule | Result |
|---|---|---|
| Download | Public pannadata release, checksummed (`sources.csv`) | 61 files, 5.9 GB |
| Coordinates | Missing or (0,0) locations marked invalid | kept for counts, not for zones / networks |
| Orientation | x from shot positions, y from listed left/right starters, per league-season | x never flipped; y flipped (Opta convention); 32 seasons assumed |
| Usable match | Both teams >= 100 valid player passes, lineups present | see funnel above |
| Unreadable files | Event files written by a newer Arrow, or no events file | 15 leagues lineups-only |
| Players | Outfield, >= 900 event minutes per club spell; missing = NaN, never 0 | reliable profiles, see table |
| Matches | League fixtures + lineups + shot xG; pre-match features only | 102k matches; train / val / test by season |
| Odds | Date ± 1 day, score, name similarity + aliases | 8,937 of 11,155 test matches |"""))

nb = nbf.v4.new_notebook()
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "00_data_cleaning.ipynb"))
print("written")
