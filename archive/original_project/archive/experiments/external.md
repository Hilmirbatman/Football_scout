# External pre-match data: managers, referees, crowds, derbies

**Result: no gain.** None of the external feature groups improves 2024 validation log loss. All bootstrap 95% CIs include 0. The one final test run (the full 24-column set) gives −0.00014 on 2025, with a CI of [−0.00094, +0.00063]. That is noise. Do not add these columns to the model.

## Sources
| Source | What | Licence / terms | Used? |
|---|---|---|---|
| dcaribou/transfermarkt-datasets (`games.csv.gz`, `clubs.csv.gz`, `competitions.csv.gz`) from its public R2 mirror `https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/<table>.csv.gz` | 89k games, 2012–2026, with home and away manager names, referee, attendance and stadium | CC0-1.0 (public domain) | yes |
| transfermarkt.com | – | robots.txt blocks AI agents | not accessed |
| ClubElo API (api.clubelo.com) | Elo by club and date | clubelo.com has no robots.txt restrictions | not used: the API timed out (no response on http or https); it would also largely duplicate the existing `elo_diff`, `elo2_diff` and `xelo_diff` |
| Wikidata SPARQL (stadium coordinates) | – | query.wikidata.org robots.txt: `Disallow: /sparql`; www.wikidata.org disallows `/w/` (incl. api.php) | not used |
| Nominatim geocoding | – | robots.txt disallows `/search` (one test request was sent before the robots.txt was read; nothing from it was used) | not used |
| Open-Meteo archive and geocoding | weather | robots allow, free for non-commercial use | not used: there were no permitted stadium coordinates, and the time budget was cut after the machine overloaded |
| pannadata's own FBref `metadata.parquet` (manager, referee, attendance, venue) | – | – | unreadable with the installed pyarrow ("Repetition level histogram size mismatch"), 26k rows |

Raw files: `~/.cache/pannadata/raw/external/tm/`.

## Literature (why these factors)
- **New-manager bounce:** this is mostly regression to the mean. Any real effect is small and short-lived (van Ours and co-authors on the Eredivisie and EPL; Stachniak & Wolak 2025 on the Ekstraklasa; N. Paine finds a modest residual effect).
- **Crowds and referees (COVID "ghost games"):** referee bias against away teams (fouls and cards) shrank without crowds, consistently across studies. The effect on results is mixed: home advantage fell but did not vanish.
- These effects are small compared with team strength. A model that already has Elo, xG form, line-up value and rest has little left for them to explain.

## Join and coverage
TM league games are linked to our matches on competition, date ±1 day and exact score, then on team-name similarity plus learned club-id aliases (the `panna.odds` logic). **40,921 of 102,020 matches are linked.**
- Full 2016–2025 coverage (≥0.97): EPL, La Liga, Serie A, Bundesliga, Ligue 1, Süper Lig, Primeira Liga, Eredivisie.
- Partial over all years: Scottish Premiership (~0.87), Belgium (0.76–1.0), Greece (0.76–1.0), Denmark (~0.68). The rest are unmatched games, mostly the TM export's missing playoff rounds.
- 2024–2025 only: Saudi Arabia, Switzerland, Ekstraklasa, A-League, Croatia, Austria, Czechia, Serbia, Romania, Liga MX (partial).
- 2025 only: Allsvenskan, Eliteserien, MLS, Brazil, Argentina (0.35).
- None: Championship, League One, League Two, Ligat Ha'Al, NB I, Slovakia, Ireland, Iceland, Finland, UAE.

Coverage on the 2024 validation season is 52%.

## Features (all built only from TM games before the match date; TM history includes cups and European games)
- **manager:** `home/away_tenure_games`, `home/away_tenure_days` (NaN when the manager spell begins at the club's first game in the export, i.e. left-censored), `home/away_new_mgr` (5 or fewer games in charge), `tenure_log_diff`, `home/away_mgr_ppg` (manager's career points per game before this match, shrunk to 1.4 with k=20), `mgr_ppg_diff`, `home/away_mgr_n`.
- **referee:** `ref_n` (number of previous league games), and `ref_hw`, `ref_dr`, `ref_gl`: the referee's previous home-win rate, draw rate and goals per game, shrunk (k=30) and expressed as a deviation from the competition's running mean. Card counts were not built: they need the large `game_events` / `appearances` tables.
- **crowd:** `home_att_log` (mean attendance at the home team's last 3 home games), `home_att_rel` (that mean relative to the club's pre-2020 median), `home_prev_empty` (previous home game had fewer than 1,000 spectators), `league_empty14` (share of the league's games in the previous 14 days with fewer than 1,000 spectators or no figure; the COVID flag), `home/away_club_att_log` (the club's usual home crowd, a club-size proxy), `club_att_diff`. The match's own attendance is never used.
- **derby:** `derby` (the two clubs share a main stadium, or their normalised names start with the same city-like word longer than 3 letters). 0.7% of linked matches.

## Validation (2024; reference 1.00246; gain = with − reference, negative is better; bootstrap 95% CI)
| Set | Columns | Val gain [lo, hi] |
|---|---|---|
| manager | 10 | +0.00043 [−0.00034, +0.00122] |
| referee | 4 | +0.00044 [−0.00023, +0.00111] |
| crowd | 7 | +0.00018 [−0.00066, +0.00099] |
| derby | 1 | +0.00003 [−0.00028, +0.00033] |
| all 24 | 24 | +0.00016 [−0.00081, +0.00115] |
| new_mgr ×2 + tenure_log_diff | 3 | +0.00009 [−0.00052, +0.00065] |
| mgr_ppg_diff | 1 | +0.00067 [+0.00004, +0.00131] (significantly worse) |
| ref_hw + ref_dr | 2 | +0.00062 [+0.00003, +0.00122] (significantly worse) |
| COVID flags (home_prev_empty, league_empty14) | 2 | +0.00008 [−0.00054, +0.00073] |
| club_att_diff | 1 | −0.00004 [−0.00077, +0.00066] |
| small combo (new_mgr ×2, ref_hw, league_empty14, derby) | 5 | +0.00030 [−0.00038, +0.00096] |
| all 24, restricted to the 12 leagues covered in all years | 24 | +0.00016 [−0.00072, +0.00107] |

Restricting each subset to fully covered leagues (to avoid features that are present in 2024–25 but missing in training) gave the same picture.

## Final test (2025, run once, full 24-column set)
Reference 1.00807 → with external features 1.00793. Gain **−0.00014 [−0.00094, +0.00063]**: not significant, and consistent with the validation result of no effect.

## Recommendation / columns to use
**Do not add any of these columns to the model.** If one is wanted for interpretation, `club_att_diff` is the only one that did not hurt on validation, and it too is noise-level. The COVID flags cannot help on 2024 or 2025 by design, since those seasons had full crowds. They could only matter when training on 2020–21.

Parquet: `~/.cache/pannadata/processed/exp/external_features.parquet`. It is indexed by `match_id`, has 40,921 rows and holds all 24 float columns above. Unlinked matches are absent, which means NaN after a join.

## Regenerate
```
cd football_scouting
OMP_NUM_THREADS=1 /opt/anaconda3/bin/python3 -m panna.exp_external          # download if missing, build, coverage, scores
OMP_NUM_THREADS=1 /opt/anaconda3/bin/python3 -m panna.exp_external --final  # same + the 2025 test run (already done once)
```

## Untried ideas
- Referee card rates (TM `game_events.csv.gz`) and home/away card asymmetry.
- Travel distance and weather: Open-Meteo would work if stadium coordinates came from a permitted source, for example a Wikidata JSON dump, or `Special:EntityData/<Q>.json` once QIDs are known.
- ClubElo, if the API comes back (expected to be redundant with the existing Elo features).
- Manager quality from previous clubs' xG rather than points. Interactions such as new manager × poor recent form, to separate a real bounce from regression to the mean.
- A better derby definition: same city from a geographic source.
- More coverage for the English lower leagues: not in the TM export.
