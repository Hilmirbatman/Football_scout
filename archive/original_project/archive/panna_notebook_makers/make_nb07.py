import os
import nbformat as nbf
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
C=[]
C.append(md("""# 07 · Moving up a division: can we predict the role a player will play?

**Question.** Before a player moves up a division, can we predict the playing-style role he will have at his new club better than his listed position alone, and better than simply assuming he keeps his current role?

**Data.** The pannadata public release (Opta-style events, lineups, players) is turned into one profile per player × club × league × season (`panna/`). England's four divisions are the test bed; the same pipeline runs over every men's domestic league in the archive.

**Commands**
```bash
python3 -m panna.build --england      # English pilot: download, stage, profiles, coverage (~6 min first time)
python3 -m panna.build --all          # every men's domestic league in the archive
python3 -m panna.move_test            # the moving-up experiment
python3 -m panna.announcements        # scrape summer-2025 signing announcements (Wikipedia API, cached)
python3 -m panna.verify_moves         # check inferred moves against the announcements
```"""))
C.append(code("""import json, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
from panna.download import PROCESSED as PROC   # working copies in ~/.cache/pannadata (also exported to data/pannadata/processed/)
BLUE, ORANGE, AQUA, YELLOW, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#1f1f1e", "#5f5e5a", "#ecebe7"
def tidy(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
src = pd.read_csv("data/pannadata/sources.csv")
print(f"{len(src)} files downloaded once, {src.bytes.sum()/1e9:.2f} GB; release snapshot dates:",
      src.release_updated_at.min()[:10], "to", src.release_updated_at.max()[:10])
src[["file", "bytes", "release_updated_at", "downloaded_at"]].head(8)"""))
C.append(md("## 1 · What each league-season contains (England)"))
C.append(code("""cov = pd.read_csv(f"{PROC}/coverage_england.csv")
show = ["competition", "season", "indexed_matches", "lineup_matches", "event_matches", "usable_matches", "duplicate_matches",
        "players_with_minutes", "players_with_listed_position", "reliable_spells", "share_shots_x_gt_50",
        "raw_mean_y_left_minus_right", "share_completed_passes_with_receiver", "features"]
cov[cov.season_start.between(2015, 2026)][show].round(3)"""))
C.append(md("""**Reading it**
- **Events:** the Premier League and Championship have usable events from 2011/12 and 2015/16; League One and Two only from **2019/20**, with just 5 matches a season before that. Earlier seasons stay in the table as *lineups only*.
- **Usable** means both teams have ≥ 100 player-attributed passes with valid start and end coordinates. Every match flagged as having events passes this test from 2019/20 on.
- **Matches:** there are no duplicates (same date, same two teams). 557 matches = 552 league games + 5 play-off games. The release index under-counts some seasons (e.g. 494 indexed vs 557 in the lineups).
- **Orientation, checked per season:** ≥ 99% of shots have x > 50, so x already points towards the opponent's goal. Players listed on the left have a raw y about 60 units higher than right-sided players, so y is flipped to 0 = left. Receivers are found for 92–98% of completed passes."""))
C.append(md("## 2 · The wider archive"))
C.append(code("""cov_all = pd.read_csv(f"{PROC}/coverage_all.csv")
rt = json.load(open(f"{PROC}/runtime_all.json"))
Pall = pd.read_parquet(f"{PROC}/profiles_all.parquet", columns=["player_id", "competition", "season", "window", "reliable", "event_minutes", "lineup_minutes", "is_gk", "listed_position"])
main = cov_all[cov_all.window == "main"]
summ = pd.DataFrame({
    "men's domestic leagues in the archive": [cov_all.competition.nunique()],
    "league-seasons 2016-2025 with lineups": [(main.lineup_matches > 0).sum()],
    "... with usable events": [(main.usable_matches > 0).sum()],
    "... with >= 100 usable matches": [(main.usable_matches >= 100).sum()],
    "usable matches 2016-2025": [main.usable_matches.sum()],
    "reliable outfield spells 2016-2025": [Pall[(Pall.window == "main") & Pall.reliable].shape[0]],
    "distinct reliable outfield players 2016-2025": [Pall[(Pall.window == "main") & Pall.reliable].player_id.nunique()],
    "distinct reliable players 2010-2025": [Pall[Pall.reliable].player_id.nunique()],
}).T.rename(columns={0: "count"})
print("runtime (s):", rt["timings_s"]["total"], "| storage GB:", {k: round(v / 1e9, 2) for k, v in rt["storage_bytes"].items()})
summ"""))
C.append(code("""by = (cov_all[cov_all.window == "main"].groupby(["country", "competition"])
      .agg(seasons_with_lineups=("lineup_matches", lambda s: int((s > 0).sum())), seasons_usable=("usable_matches", lambda s: int((s >= 100).sum())),
           usable_matches=("usable_matches", "sum"), reliable_spells=("reliable_spells", "sum"))
      .sort_values("usable_matches", ascending=False))
by"""))
C.append(md("""**Compared with the earlier inventory** (88,166 matches, 22,916 players, 71,237 profiles), the counts here differ for these reasons; nothing was tuned to match:
1. **Stricter match test:** a match counts only if its events contain usable passes (both teams ≥ 100 with start and end), not just if it is *flagged* as having events.
2. **Stricter minutes rule:** the 900 minutes must be *event* minutes (minutes in usable matches), and they are counted per club spell. A player who split 1,200 minutes 600/600 between two clubs has no reliable spell here, but counted as one 900+ minute league-season before.
3. **Different position rule:** outfield means the minutes-weighted listed position over *starts* is not goalkeeper. Substitutes are never listed with a position, so a spell with only substitute appearances keeps an empty position rather than being dropped.
4. **More matches in some seasons:** the lineup file has matches the release index does not list (e.g. play-offs), and these are counted when their events are usable.
5. **Different season windows:** calendar-year leagues are labelled by their year. A league whose calendar changed (Argentina) has more than ten labels in the decade, and each is kept."""))
C.append(md("## 3 · Identity, orientation and leakage checks"))
C.append(code("""PE = pd.read_parquet(f"{PROC}/profiles_england.parquet", columns=["player_id", "player_name", "dob", "team_id", "season", "competition", "lineup_minutes"])
multi = PE.groupby("player_id").agg(names=("player_name", "nunique"), dobs=("dob", "nunique"), clubs=("team_id", "nunique"))
dup_people = PE.dropna(subset=["dob"]).drop_duplicates("player_id").groupby(["player_name", "dob"]).player_id.nunique()
print(f"players with >1 club: {(multi.clubs > 1).sum():,}; of those with >1 name spelling: {(multi[multi.clubs > 1].names > 1).sum()}, >1 birth date: {(multi.dobs > 1).sum()}")
print(f"same name + birth date under two different ids (possible split identities): {(dup_people > 1).sum()}")
print("duplicate matches (same date + same teams) in England 2010-2026:", int(cov.duplicate_matches.sum()))
print("league-seasons where the left/right check was not possible:", int((cov.y_status.fillna('') == 'assumed (Opta convention; too few wide players to check)').sum()))"""))
C.append(md("""**Leakage guards** (asserted in `move_test.run`):
- The scaler, imputation medians, PCA and k-means are fitted on 2019/20–2023/24 profiles only. So is the xT grid (`panna.build`).
- The validation and test destination seasons are not among the fit seasons.
- The test neighbour pool only has moves whose destination season ended before 2025/26.
- A player is never in his own neighbour search: all his other moves, past or future, are masked."""))
C.append(md("## 4 · A pilot season up close: League Two 2023/24"))
C.append(code("""PL = pd.read_parquet(f"{PROC}/profiles_england.parquet")
L2 = PL[(PL.competition == "League_Two") & (PL.season == "2023-2024") & PL.reliable]
cols = ["player_name", "team_name", "listed_position", "listed_side", "event_minutes", "goals_p90", "key_passes_p90",
        "progressive_passes_p90", "crosses_p90", "aerials_p90", "avg_x", "avg_y", "xt_pass_p90", "net_betweenness"]
pd.concat([L2.sort_values("goals_p90", ascending=False).head(3), L2.sort_values("xt_pass_p90", ascending=False).head(3),
           L2.sort_values("net_betweenness", ascending=False).head(3)])[cols].round(2)"""))
C.append(md("Top scorers per 90 (Mullin, Wrexham), the most dangerous passers (attacking full-backs and wing-backs), and the passing-network hubs (deep midfielders) all look plausible. Left-listed players sit at low y, as they should after the flip."))
C.append(md("## 5 · Roles: k-means on the training seasons"))
C.append(code("""from panna.move_test import run, K_NEIGHBOURS
r = run()
fz, names = r["frozen"], r["names"]
print(f"fitted on {fz.n_fit:,} reliable outfield spells (2019/20-2023/24), {fz.n_pcs} principal components, k = {fz.k} (lowest Davies-Bouldin)")
display(fz.scan.round(3))
P = r["P"]; F = P[P.reliable & P.season.isin(["2019-2020","2020-2021","2021-2022","2022-2023","2023-2024"])]
g = F.groupby("role")
roles = pd.DataFrame({"role": [names[i] for i in g.size().index], "spells": g.size().values,
                      "avg_x": g.avg_x.mean().values, "avg_y": g.avg_y.mean().values,
                      "most common listed position": g.position_key.agg(lambda s: s.value_counts().index[0]).values,
                      "example players": g.apply(lambda d: ", ".join(d.sort_values("event_minutes", ascending=False).player_name.head(4))).values})
roles.round(1)"""))
C.append(code("""fig, ax = plt.subplots(figsize=(7, 4.6))
ax.add_patch(plt.Rectangle((0, 0), 100, 100, fill=False, color=MUTED, lw=1)); ax.axvline(50, color=GRID, lw=1)
sz = roles.spells / roles.spells.max() * 900
ax.scatter(roles.avg_x, roles.avg_y, s=sz, color=BLUE, alpha=0.85, edgecolor="white", lw=2)
for _, rr in roles.iterrows():
    ax.annotate(rr.role, (rr.avg_x, rr.avg_y), xytext=(0, -26 if rr.avg_y > 50 else 20), textcoords="offset points",
                ha="center", fontsize=8.5, color=INK)
ax.set_xlim(20, 80); ax.set_ylim(100, 0)
ax.set_xlabel("average action x (own goal 0 → opponent goal 100)", color=MUTED); ax.set_ylabel("average action y (left 0 → right 100)", color=MUTED)
ax.set_title("The 7 roles: mean pitch position, size = number of player-seasons", loc="left", fontsize=10.5, color=INK)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.tick_params(colors=MUTED, length=0); plt.tight_layout(); plt.show()"""))
C.append(md("## 6 · The moves"))
C.append(code("""M = r["moves"]
t = M.groupby("split").agg(candidate_moves=("player_id", "size"), people=("player_id", "nunique"),
                           eligible_source=("src_ok", "sum"))
E = r["eligible"]
t["eligible_reached_900_dest"] = E.groupby("split").dst_reliable.sum()
t["share_reaching_900"] = (t.eligible_reached_900_dest / t.eligible_source).round(2)
t = t.loc[["train", "validation", "test"]]; t.loc["total"] = t.sum(numeric_only=True); t.loc["total", "share_reaching_900"] = round(E.dst_reliable.mean(), 2)
display(t)
route = E.assign(route=E.from_comp + " → " + E.to_comp).groupby("route").agg(moves=("player_id", "size"),
        reached_900=("dst_reliable", "mean"), median_dest_minutes=("dst_lineup_minutes", "median")).sort_values("moves", ascending=False)
route.round(2)"""))
C.append(md("""- **Candidate moves:** 726 across the six season transitions. Of these, **485 are eligible** (≥ 900 source event minutes plus a listed outfield position), which agrees with the earlier estimate of about 483.
- **Playing time is a separate outcome:** 332 of the 485 eligible movers (68%) reach 900 event minutes at the new club. Fewer do on moves up to the Premier League (64% from the Championship, 1 of 9 from League One).
- **Role is scored only for those 332** (215 train, 60 validation, **57 final test**). The other 153 are reported as a playing-time outcome, not dropped silently."""))
C.append(md("## 7 · Results"))
C.append(code("""print("k neighbours chosen on validation:", r["best_k"]); display(r["validation_k"].pivot(index="k", columns="features", values="macro_f1").round(3))
res = pd.concat({"validation (dest 2024/25)": r["validation"], "FINAL TEST (dest 2025/26)": r["test"],
                 "rolling, all seasons (supplementary)": r["rolling"]}, axis=1)
res.round(3)"""))
C.append(code("""fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
methods = ["position", "carry-over", "movers-kNN (basic)", "movers-kNN (full)"]
cols_ = [MUTED, BLUE, ORANGE, AQUA]
for ax, (title, tab) in zip(axes, [("Final test: destination 2025/26", r["test"]), ("Rolling, every destination season (supplementary)", r["rolling"])]):
    y = np.arange(len(methods))[::-1]
    ax.barh(y, tab.loc[methods, "accuracy"], color=cols_, height=0.6)
    for yy, m in zip(y, methods):
        ax.text(tab.loc[m, "accuracy"] + 0.01, yy, f"{tab.loc[m, 'accuracy']:.0%}  (F1 {tab.loc[m, 'macro_f1']:.2f})", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, methods); ax.set_xlim(0, 1.05); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title(f"{title}  (n = {int(tab.n.iloc[0])})", loc="left", fontsize=10.5, color=INK); tidy(ax)
fig.suptitle("Accuracy predicting the destination role of players moving up a division", x=0.01, ha="left", fontsize=11, color=INK)
plt.tight_layout(); plt.show()
rows = []
for nm, d in [("final test", r["vs_carry"]), ("rolling", r["rolling_vs_carry"])]:
    for m, (diff, ci, p) in d.items():
        rows.append({"evaluation": nm, "method": m, "accuracy minus carry-over": round(diff, 3), "95% CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]", "McNemar p": round(p, 3)})
pd.DataFrame(rows)"""))
C.append(md("""**Answer.**
- **Position alone is clearly beaten.** Keeping the player's *current role* is 9 points more accurate than the listed-position baseline across all seasons (p = 0.002).
- **The similar-movers model does not reliably beat carry-over.**
  - On the untouched 2025/26 test it scores 68% vs 65%, but the interval is wide (−5 to +14 points, p = 0.73).
  - In the larger rolling check it is 2–3 points *worse* (n.s.).
- **Network and xT features did not help.** Adding them to the basic profile gave no gain, and slightly lower accuracy on the test.
- **Moving still matters:** movers keep their role 74% of the time, against **80%** for players who stay at their club (rolling carry-over vs stayers). Moving up makes a role change somewhat more likely, but which change happens is not predictable from earlier movers."""))
C.append(code(f"""print(f"players staying at their club keep their role {{r['stayers_role_kept']:.1%}} of the time (n = {{r['n_stayers']:,}} player-season pairs)")
from collections import Counter
R = r["rolling_preds"]; lab = [names[i] for i in range(fz.k)]
def confusion(y, p):
    m = pd.crosstab(pd.Series([names[i] for i in y], name="actual"), pd.Series([names[i] for i in p], name="predicted"))
    return m.reindex(index=lab, columns=lab, fill_value=0)
print("Carry-over, rolling evaluation (rows = actual destination role):")
display(confusion(R.y.values, R["carry-over"].values))
print("Movers-kNN (basic), rolling evaluation:")
display(confusion(R.y.values, R["movers-kNN (basic)"].values))"""))
C.append(md("""**Which roles get confused?** (rolling evaluation) The errors sit between neighbouring roles, not across the pitch:
- **Left and right centre-back:** the most common carry-over error (8 cases): a centre-back changes side in the new back line. The similar-movers model makes it in both directions (12 cases), since it can't know which side is free.
- **Attacking midfielder / forward and target striker:** a forward who becomes more of a target man after moving up, or the reverse.
- **Central midfielders, attacking midfielders and wide players** trade places in both directions."""))
C.append(md("## 8 · Named examples from the final test"))
C.append(code("""T = r["test_set"].copy(); pool = r["test_pool"]; preds = r["test_preds"]
for m in preds: T[m] = preds[m]
from panna.move_test import predict_knn
Zp, Ze = fz.z(P.loc[pool.src_idx], "basic"), fz.z(P.loc[T.src_idx], "basic")
_, nn, S = predict_knn(Zp, pool, Ze, T, r["best_k"]["basic"], fz.k, return_neighbours=True)
T["neighbours"] = [", ".join(f"{pool.player_name.iloc[j]} → {names[pool.dst_role.iloc[j]]}" for j in row[:3]) for row in nn]
def show(mask, n=3):
    d = T[mask].head(n)
    for _, x in d.iterrows():
        sp = P.loc[x.src_idx]
        print(f"{x.player_name}: {x.from_team} ({x.from_comp}) → {x.to_team} ({x.to_comp}), {x.season_to}")
        print(f"   before: listed {sp.listed_position} {sp.listed_side}; role {names[x.src_role]}; avg x {sp.avg_x:.0f}, y {sp.avg_y:.0f}; "
              f"{sp.crosses_p90:.1f} crosses, {sp.aerials_p90:.1f} aerials, {sp.shots_p90:.1f} shots per 90")
        print(f"   predicted: position → {names[x['position']]}; carry-over → {names[x['carry-over']]}; similar movers → {names[x['movers-kNN (basic)']]}")
        print(f"   closest earlier movers: {x.neighbours}")
        print(f"   actual: {names[x.dst_role]} ({x.dst_event_minutes:.0f} event minutes)\\n")
print("— Similar movers right, carry-over wrong —"); show((T["movers-kNN (basic)"] == T.dst_role) & (T["carry-over"] != T.dst_role))
print("— Carry-over right, similar movers wrong —"); show((T["movers-kNN (basic)"] != T.dst_role) & (T["carry-over"] == T.dst_role))
print("— Both wrong —"); show((T["movers-kNN (basic)"] != T.dst_role) & (T["carry-over"] != T.dst_role), 2)"""))
C.append(md("## 9 · Scraped announcements: checking the inferred moves (summer 2025)"))
C.append(code("""from panna.verify_moves import verify
V = verify()
print(json.dumps(V["summary"], indent=1, default=str))
A = V["announced"]
display(A.status.str.replace(r" \\(similar name.*", " (similar name)", regex=True).value_counts().rename("announced incoming players").to_frame())
display(A[A.status == "confirmed zero appearances"][["team", "player", "loan", "date", "from", "official_url"]].head(10))
display(V["inferred"].groupby(["to_comp", "announcement"]).size().unstack(fill_value=0))"""))
C.append(md("""**What the scrape adds**
- **Checking the inference:** most inferred 2025/26 moves into the checked clubs match an announced signing. The scrape also shows which ones were **loans**, a distinction the appearance data alone cannot make.
- **Rows that can't be checked are not counted as zeros:** names stripped of table artefacts, rows from women's-team tables dropped, and rows with no "from" club (or a date in that column) labelled *could not verify*. Most remaining confirmed zeros are U21/academy signings of big clubs.
- **Who the inference misses:** announced signings with **zero league appearances** at a club with complete lineup coverage never enter the move sample. This is a selection effect, because the experiment only sees players who played.
- **"Could not verify" is kept separate:** it covers names that are ambiguous, similar but not identical, or at clubs with incomplete coverage. Those are not counted as zero appearances."""))
C.append(md("""## 10 · Beyond England: moving into a stronger league
pannadata has lower divisions only for England, so the English test has just 57 final-test moves. Moves *between* countries are far more common. `panna/move_test_intl.py` repeats the experiment on the whole archive.

- **League ladder, fixed in advance:**
  - level 1: the big five top divisions;
  - level 2: every other top division, plus the Championship;
  - level 3: League One; level 4: League Two.
- **Moving up** means the new league has a higher level. This covers both moving into the big five and moving up an English division.
- **Moves are found by date, not by season label:** consecutive main-club spells, the new one starting at most 30 days before and at most 400 days after the old one ends. This handles calendar-year leagues (MLS, Brazil, Scandinavia).
- **Roles are refitted** on reliable spells from *every* league, seasons starting 2016–2023 only.
- **Split by destination year:** validation 2024, final test 2025 (2025/26 or calendar 2025)."""))
C.append(code("""from panna.move_test_intl import run as run_intl
ri = run_intl()
fzi = ri["frozen"]
print(f"roles: fitted on {fzi.n_fit:,} spells from all leagues, {fzi.n_pcs} PCs, k = {fzi.k}")
Ei = ri["eligible"]
t = Ei.groupby("split").agg(eligible=("player_id", "size"), reached_900=("dst_reliable", "sum"))
t["share"] = (t.reached_900 / t.eligible).round(2)
display(t.loc[["train", "validation", "test"]])
display(Ei.groupby("route").agg(eligible=("player_id", "size"), reached_900=("dst_reliable", "mean")).round(2))
Ei[Ei.route == "into the big five"].groupby("from_comp").size().sort_values(ascending=False).head(10).rename("eligible moves into the big five")"""))
C.append(code("""fig, ax = plt.subplots(figsize=(7.5, 3.2))
tab = ri["test"]; y = np.arange(len(methods))[::-1]
ax.barh(y, tab.loc[methods, "accuracy"], color=cols_, height=0.6)
for yy, m in zip(y, methods):
    ax.text(tab.loc[m, "accuracy"] + 0.01, yy, f"{tab.loc[m, 'accuracy']:.0%}  (F1 {tab.loc[m, 'macro_f1']:.2f})", va="center", fontsize=9, color=INK)
ax.set_yticks(y, methods); ax.set_xlim(0, 1.05); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_title(f"All leagues, final test: destination 2025 (n = {int(tab.n.iloc[0])})", loc="left", fontsize=10.5, color=INK); tidy(ax)
plt.tight_layout(); plt.show()
rows = [{"method": m, "accuracy minus carry-over": round(d, 3), "95% CI": f"[{ci[0]:+.3f}, {ci[1]:+.3f}]", "McNemar p": round(pv, 4)}
        for m, (d, ci, pv) in ri["vs_carry"].items()]
display(pd.DataFrame(rows))
display(pd.concat({f"{k} (n = {int(v.n.iloc[0])})": v["accuracy"] for k, v in ri["test_by_route"].items()}, axis=1).round(3))
print(f"players who stay at their club keep their role {ri['stayers_role_kept']:.1%} of the time (n = {ri['n_stayers']:,})")"""))
C.append(code("""print("Any club change, any direction (final test):"); display(ri["any_move"]["test"].round(3))
print("PageRank ladder (training-period transfer network), top 12:"); display(ri["ladder"].head(12).round(4).to_frame("PageRank"))"""))
C.append(md("""**Result: the English conclusion holds with 3.4 times as many test moves.**
- **Final test (193 moves):** position 62%, carry-over 73%, similar movers 75% (basic) and 75% (with network + xT).
- **Carry-over beats position clearly:** 11 points, p < 0.001.
- **Similar movers are not significantly better than carry-over:** +2 points, 95% CI −3 to +7, p = 0.50.
- **The same holds by route:**
  - into the big five (106 moves): carry-over 77%, similar movers 79–80%;
  - English divisions (57): 65% vs 74%;
  - other (30): carry-over best.
  - None of these differences is significant.
- **Moving still matters:** movers keep their role 73% of the time, against **82.5%** for players who stay (28,372 pairs).
- **Moving *up* is not special:** for all 1,802 club changes in any direction, carry-over (76%) is again the method to beat.
- **A data-driven league ladder failed its sanity check.** PageRank on the transfer network ranks League One first and the Premier League 11th. Players flow in both directions (loans down, sales up), so the number of incoming transfers measures *traffic*, not strength. We kept the fixed ladder and report PageRank only as a negative check."""))
C.append(md("""## Summary
| | Result |
|---|---|
| Dataset | One profile per player × club × league × season from the pannadata release; stricter event checks per league-season (see the coverage tables) |
| Moves up a division (England 2019/20–2025/26) | 726 candidate moves; 485 eligible; 332 (68%) reach 900 minutes at the new club |
| Final test (57 moves into 2025/26) | position 56%, carry-over 65%, similar movers 68% (n.s.), similar movers + network/xT 63% |
| Rolling check (273 moves) | position 65%, **carry-over 74%**, similar movers 71–72% |
| All leagues, final test (193 moves into a stronger league, 2025) | position 62%, **carry-over 73%**, similar movers 75% (+2 pts, p = 0.50) |
| Conclusion | The current role predicts the next one better than the listed position, but earlier movers don't predict role changes better than "no change". Network and xT features did not help. |

**Limitations**
- Moves are inferred from appearances. Loans count as moves, and players who never played are invisible (section 9).
- Seven roles is a coarse scale: a winger who becomes a wing-back stays in the same role.
- The English test set is small; the all-league test (193) is larger but still holds out only one season.
- League One and Two have events only from 2019/20."""))
nb=nbf.v4.new_notebook(); nb.cells=C
nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "07_moving_up.ipynb"))
print("written")
