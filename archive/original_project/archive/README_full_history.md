# Project D: Football scouting from event data

**Question:** Can playing-style profiles built from match events support recruitment: find similar players, predict how they adapt to a new league, and judge value? Match-outcome and scoreline models built from the same data are a second study.

**Main data:** the public pannadata release (Opta-style events, lineups and players for 52 men's leagues, 2010-2026). Raw and staged data (about 7 GB) live in `~/.cache/pannadata`, a hidden folder outside iCloud (Finder: Cmd+Shift+G).

**Notebooks:** 00 data and cleaning; 01–06 playing styles (profiles and stability test, clustering, passing networks, xT, transfer tests, player or team); 07 moving-up test; 08 recruitment; 09 leagues and match prediction; 10 scoreline model; 11 similar players with LSH and a market value for every player; 12 pressing from StatsBomb, predicted for every player. Code is in `panna/`, write-ups of the improvement experiments in `experiments/`.

**Old version:** the first version of the project on the Wyscout 2017/18 dataset is in `old/`, with its own README. Its six analyses have been rebuilt on pannadata as notebooks 01–06.

| File | What it does |
|---|---|
| `00_data_cleaning.ipynb` | pannadata sources and checksums, a step-by-step cleaning walkthrough on EPL 2023/24 (invalid coordinates, pitch orientation, usable matches), the match funnel and QC across all leagues, the 900-minute player filter, and match/odds coverage. Regenerate with `python panna/make_nb00.py` |
| `panna/methods.py` | k-means, Davies-Bouldin, passing networks, communities, modularity, standardisation and the xT grid (copied from the old Wyscout code) |
| `panna/style.py` | the playing-style analyses behind notebooks 01–06 |
| `panna/lsh.py` | LSH similar-player search and market-value estimates for every player (notebook 11) |
| `panna/statsbomb.py`, `panna/pressing.py` | StatsBomb open data: pressure tables per player-match, link to pannadata, pressing predicted for every player (notebook 12) |

## Playing styles on pannadata (built): `panna/style.py` + notebooks 01–06
The analyses of the first (Wyscout) version, rebuilt on pannadata. Main season 2023/24 (calendar-year leagues 2023), 37 leagues; the big-five subset is about the size of the old Wyscout sample, so results can be compared.
```bash
python -m panna.style            # split-half profiles, team networks, club-vs-country test (~10 min) -> PROCESSED/style_*
python panna/make_nb01_06.py     # regenerate notebooks 01-06 (then run them)
```
| Notebook | Result |
|---|---|
| 01 profiles and stability | Split-half test: big five (1,411 players) top-1 27.6% / top-5 50.9% with the summary profile (Wyscout 29.3% / 52.9%); all 37 leagues (8,268) top-1 17%, median rank 23 |
| 02 clustering | Our k-means and Davies-Bouldin match scikit-learn; k = 8 on PCA (k = 9's lower index is a one-player cluster): two full-back, two centre-back (split by side), central-midfield, striker and left/right creator roles; silhouette 0.15, styles are a continuum; PCA hurts identification |
| 03 passing networks | 621 teams; modularity ≈ 0.10, spectral ≈ Louvain; communities are flank units (87% of teams); more modular teams get slightly fewer points (r = −0.13); network features raise top-1 25.8% → 28.3% |
| 04 expected threat | Carries now carry 25% of xT (vs little on Wyscout); full profile best: top-1 29.3% / top-5 53.1% (big five) |
| 05 transfer tests | Market values and **transfer fees** (transfermarkt-datasets `transfers.csv.gz`, 1,508 paid transfers in the fee test). Moneyball 2023: Kolo Muani (€95m) → Gyökeres, Højlund → André Silva, Gvardiol → Felix, Ramos → Brobbey; style raises out-of-fold R² of log value 0.57 → 0.65; "cheap for his style" players keep value; fees follow market value (R² 0.79) and style adds nothing beyond it; clubs replace like-for-like slightly more than chance (same-league null, p < 0.005; Lukaku → Dovbyk, Morata → Sørloth) |
| 06 player or team | 857 player-tournaments (WC 2018/22, Euro 2020/24): top-5 identification 26.5% from a same-size club sample vs 5.9% from the tournament; position height, dribbling, carrying and shooting travel with the player; progressive passing and passing threat depend on the team |

## Similar players with LSH, and a market value for every player (built): `panna/lsh.py` + `11_lsh_values.ipynb`
**Course topic: finding similar items (LSH).** Random-hyperplane LSH for cosine similarity (MMDS 3.7), own numpy code, over 71,580 reliable main-club outfield player-seasons 2016/17–2025/26 (171 standardised features).
```bash
python3 -m panna.market      # Transfermarkt link (~10 s) -> tm_link.csv
python3 -m panna.lsh         # index, benchmark vs exact, S-curve, bands x rows sweep, value model (~6 min) -> lsh_values.parquet, lsh_benchmark.pkl
python3 panna/make_nb11.py   # regenerate the notebook (texts in panna/nb11_text.py), then run it
```
| | Result |
|---|---|
| LSH, 64 bands × 12 rows | Empirical candidate rate follows the S-curve 1 − (1 − p¹²)⁶⁴; each query checks 5.1% of rows; recall@10 vs exact 0.886; neighbours' cosine 0.750 vs 0.753 |
| Sweep | 20 × 16: 0.5% checked, recall 0.35 … 40 × 10: 7.6%, recall 0.90 |
| Wall-clock (honest) | Not faster than BLAS brute force at this size (196 s vs 86 s, Python loop); ≈ 20× fewer similarity computations, O(n) vs O(n²) |
| Value model (out-of-fold R², log value) | context 0.55 → + team quality 0.80 → + LSH neighbours **0.82**; LSH alone 0.21 |
| Coverage | Every player-season gets an estimate (`value_best` = Transfermarkt value, else estimate); 19,481 had no value. Fallback tiers for players without age or valued teammates |
| Limits | Estimates regress to the mean: stars and young high-potential players under-valued, veterans over-valued |

## Pressing from StatsBomb, for every player (built): `panna/statsbomb.py` + `panna/pressing.py` + `12_pressing.ipynb`
Opta (pannadata) has no pressure events; StatsBomb open data (github.com/statsbomb/open-data) does, for selected competitions. All 2,651 men's matches were streamed (≈ 9 GB, event files never stored); only per player-match tables are kept in `~/.cache/statsbomb` and `PROCESSED/sb_*.parquet`.
```bash
python3 -m panna.statsbomb                                 # ~20 min -> sb_matches, sb_player_match, sb_team_match
python3 -c "from panna.statsbomb import link; link()"     # -> sb_link.csv, sb_match_link.csv
python3 -m panna.pressing                                  # ~1 min -> pressing.parquet (rows = lsh_values.parquet), pressing_results.pkl
python3 panna/make_nb12.py                                 # regenerate the notebook (texts in panna/nb12_text.py), then run it
```
| | Result |
|---|---|
| Link | 2,237 of 2,651 matches (date ± 1 day + team names), 5,772 players (name words within shared matches) |
| Measured | 1,368 club player-seasons (mostly the full 2015/16 big five; Barcelona, PSG, Leverkusen later) and 685 international |
| Reliability | Split-half r: pressures/90 0.90, attacking-third share 0.93, regain rate 0.51; club vs national team 0.61–0.70 |
| Prediction from the Opta profile (out-of-fold R², club) | adj. pressures/90: position mean 0.38, LSH neighbours 0.59, **ridge 0.77**; attacking-third share 0.75 / 0.86 / 0.92. Blend does not help, so estimates use ridge |
| Coverage | Pressing estimates (`*_est`, ridge; `*_nb`, LSH neighbours; `*_sb`, measured) for all 71,580 player-seasons |
| Limits | Training seasons are mostly 2015/16; team system not modelled directly; regain rate too noisy for single players |

## International dataset & moving-up test (built): `panna/` + `07_moving_up.ipynb`
The main data source, the public **pannadata** release (Opta-style events, lineups and players; github.com/peteowen1/pannadata, tag `opta-latest`, snapshots 2026-05-29 to 2026-11-17).

**Commands** (run from `football_scouting/`)
```bash
python3 -m panna.build --england     # English pilot: EPL, Championship, League One, League Two (~6 min first run, ~90 s re-run)
python3 -m panna.build --all         # every men's domestic league in the release (~22 min after downloads)
python3 -m panna.move_test           # the moving-up experiment (England)
python3 -m panna.move_test_intl      # the same on moves into a stronger league, all 52 leagues (~8 min)
python3 panna/make_nb07.py           # regenerate 07_moving_up.ipynb (then run it)
python3 -m panna.announcements       # summer-2025 signing tables from Wikipedia (API, 1 request / 3 s, cached)
python3 -m panna.verify_moves        # check inferred moves against the announcements
```
- **Storage:** downloads (5.8 GB raw, 55 files) and staged tables (1.4 GB) go to `~/.cache/pannadata` (set `PANNA_CACHE` to move it), *not* the synced Desktop folder: iCloud "Optimise Mac Storage" offloads big files and reads then time out. Each file is downloaded once; `data/pannadata/sources.csv` records url, size, sha256, release date and download date. Outputs (0.13 GB) are copied to `data/pannadata/processed/`. Raw data is in `.gitignore`.
- **Outputs:** `profiles_{england,all}.parquet` (one row per player × club × league × season, 2010/11–2025/26; `window` = history / main), `profiles_*_partial.parquet` (unfinished 2026 seasons), `coverage_*.csv` (what each league-season contains), `xt_grid_england_train.npy` (frozen), `announcements_2025_summer*.csv`.
- **Profiles:** lineup and event minutes, matches, starts, dates, listed position (minutes-weighted over starts), per-90 counts, ratios, zone tokens, xT and passing-network features. `reliable` = outfield and ≥ 900 *event* minutes for that club; lower-minute spells are kept. Missing events give NaN, never 0.
- **Checks per league-season:** a match is usable when both teams have ≥ 100 player-attributed passes with valid start and end coordinates. x already points at the opponent's goal (≥ 99% of shots at x > 50); y is flipped to 0 = left, decided from the data per season (33 seasons with too few wide players are marked "assumed"). Receivers are found for 92–98% of completed passes. No duplicate matches.

**Counts (actual run)**
| | |
|---|---:|
| Men's domestic leagues | 52 (15 with no usable events: no events file, or unreadable with pyarrow 19) |
| League-seasons 2016/17–2025/26 with lineups / usable events | 492 / 307 |
| Usable matches 2016/17–2025/26 | 86,708 |
| Reliable outfield spells 2016/17–2025/26 | 72,324 |
| **Distinct players with a reliable profile 2016/17–2025/26** | **23,072** (26,163 since 2010/11) |
| All profiles (any minutes) / partial 2026 | 347,953 / 19,881 |
| England only | 44,221 profiles (+2,233 partial); L1/L2 events only from 2019/20 |

Versus the earlier inventory (88,166 matches, 22,916 players): the match test is stricter (usable passes, not just a flag), 900 minutes must be event minutes per club spell, lineups include unindexed matches (play-offs), and calendar-year leagues keep every label. The numbers were not tuned to agree.

**Moving-up test.** England 2019/20–2025/26: a player's main club changes between consecutive seasons and the new club is in a higher division (loans included). Roles = k-means (k = 7, Davies-Bouldin) on 2019/20–2023/24 profiles only; scaler, PCA and xT grid frozen there. Validation destination 2024/25, untouched final test 2025/26; a player is never in his own neighbour search.
- 726 candidate moves, **485 eligible** (reliable source spell with a listed position); **332 (68%) reach 900 minutes** at the new club, and only those are scored (215 / 60 / 57).
- **Final test (n = 57):** position 56%, carry-over 65%, similar movers 68% (+3.5 pts, 95% CI −5 to +14, McNemar p = 0.73), with network + xT 63%.
- **Rolling, all destination seasons (n = 273):** position 65%, **carry-over 74%** (beats position, p = 0.002), similar movers 71–72% (n.s. worse).
- **Answer (England):** the current role beats the listed position, but earlier movers do **not** predict role changes better than "no change", and network/xT features don't help. Stayers keep their role 80.5% of the time vs 74% for movers. Common confusions: left ↔ right centre-back, attacking midfielder ↔ target striker.

**Beyond England (`python3 -m panna.move_test_intl`, ~8 min).** pannadata has lower divisions only for England (checked every release: `opta-latest`, `fbref-latest`, `understat-latest`), so the test is repeated on moves into a *stronger league* across the whole archive.
- **Ladder (fixed in advance):** big five = 1; other top divisions and the Championship = 2; League One = 3; League Two = 4.
- **Moves by date:** consecutive main-club spells, at most 30 days of overlap and at most 400 days of gap. This handles calendar-year leagues.
- **Roles:** refitted on 54,330 reliable spells from all leagues, 2016–2023 (k = 7 again); validation 2024, final test 2025.
- **Sample:** 1,901 eligible moves (1,191 into the big five, 523 English divisions, 187 other); 1,213 reach 900 minutes.
- **Final test (n = 193):** position 62%, **carry-over 73%** (p < 0.001 vs position), similar movers 75% (+2 pts, CI −3 to +7, p = 0.50). The same picture holds into the big five (n = 106), within England (57), and for all 1,802 club changes in any direction. Stayers keep their role 82.5% of the time vs 73% for movers.
- **PageRank ladder (negative check):** PageRank on the league-to-league transfer network ranks League One first and the EPL 11th. It measures traffic, not strength, so it is not used.

**Announcements (summer 2025, 15 May – 2 Sep):** Wikipedia season pages of all 68 clubs in the 2025/26 EPL, Championship and League One, with revision URL and fetch date. 795 announced incoming players: 629 appeared, 39 named but 0 minutes, 23 played for another club (loaned on, incl. abroad), **80 confirmed zero appearances** (all 68 clubs have complete lineups; mostly U21/academy signings), 24 could not be verified (incomplete row, similar or ambiguous name). Of the 110 inferred 2025/26 moves up, 50 are permanent and 16 loan signings from summer 2025, 14 from January 2026, 1 from another date, 13 are loan returns, and 16 have no announcement.

**Limitations:** lower divisions exist only for England; moves are inferred from appearances (players who never play are invisible); 7 roles is coarse; the test set is small; some small-league event files (Armenia, Azerbaijan, Bosnia, Bulgaria, Malta, Gibraltar…) were written by a newer Arrow and are staged as lineups only; Chelsea's Wikipedia page parses only 8 rows; 4 possible split identities (same name + birth date, two ids).

## Recruitment: needs, fit, ageing and value (built): `panna/market.py`, `panna/recruit.py` + `08_recruitment.ipynb`
**Main study.** Which positions is a club weak in, who elsewhere fills the gap, and is a candidate a *quick fix* or a *future asset*? It also tests the belief that athletic players decline earlier than technical ones.
```bash
python3 -m panna.market      # link pannadata players to transfermarkt-datasets (~5 s) -> tm_link.csv
python3 -m panna.recruit     # archetypes, age curves, value model, needs, shortlists (~20 min) -> recruit_results.pkl, archetypes.parquet
python3 panna/make_nb08.py   # regenerate the notebook, then run it
```
- **Transfermarkt link** (not scraped; robots.txt disallows AI agents): birth date + name; otherwise name + club-season; ties broken by club evidence, birth date and name overlap (rules in the `panna/market.py` docstring). **16,472 players linked** (≥ 99% in the big five, 19–66% in smaller and non-European leagues, because the export is Europe-centred). The first version (`tm_link_v1.csv`, 14,930 players, ~40 wrong surname matches) is kept because the cached match features of notebooks 09–10 were built with it.
- **Archetypes:** 6 position groups; 24 style features standardised within league × season × group; own k-means with k by Davies-Bouldin (3–6), fitted on 2016–2023. Examples: ball-playing vs aerial vs aggressive centre-backs, deep playmaker vs box-to-box carrier vs destroyer. 70,169 player-seasons, 22,621 players.
- **Ageing (delta method, same-league consecutive seasons):** the "athletic players decline faster" belief holds **only for wide players**: from age 29, athletic wingers lose 10.7% of their xT per year vs 2.6% for technical ones (difference −8.2 pts, 95% CI −13.2 to −2.7). There's no difference pooled (−5.5% vs −4.4%). But athletic players drop out of regular football more often at almost every age (typically 29–34% vs 22–27% a year between ages 21 and 28), so survivor curves understate their decline.
- **Value model (2-year change, gradient boosting; test summer 2024 → 2026, n = 4,435):** rank correlation 0.600 vs 0.563 for an age-only curve (gain +0.037, CI 0.024–0.050). Among players aged ≤ 23 (n = 858), the model's top 10% **gained +165%** in value vs +35% for the rest and +75% for the age-only top 10% (+165% when ranked within each age year).
- **Needs vs real signings (negative):** of 506 summer-2025 signings by the 68 scraped clubs, 37.7% were in one of the club's two statistically weakest groups vs 35.9% by chance (p = 0.21).
- **Case studies:** Brentford and Sunderland as of July 2025, €25m budget, with quick-fix and future-value shortlists.
- **Limitations:** no pace, physical or injury data; Transfermarkt values are estimates, not fees; league strength is approximated by median player value; fit percentiles are within the candidate's own league.

## League coefficients, xG, match prediction and player impact (built): `panna/leagues.py`, `panna/matches.py` + `09_leagues_and_matches.ipynb`
```bash
python3 -m panna.leagues          # league coefficients (~1 min) -> league_coefficients.csv
python3 -m panna.matches shots    # 2.2M shots with Opta tags from the raw events (~10 min, once)
python3 -m panna.matches all      # xG, 102k matches, Elo, form, lineup ratings, outcome models (~5 min)
python3 -m panna.impact           # star absence: points lost without the best player (~1 min) -> star_absence.csv
python3 -m panna.match_features   # + congestion, rotation, stakes, better Elo; retrain + odds comparison (~2 min)
python3 -m panna.goals_model      # scoreline model: goals per team -> every market (~3 min) -> 10_goals_model.ipynb
OMP_NUM_THREADS=2 python3 -m panna.final_model   # final ensemble + odds comparison (~10 min); experiments in panna/exp_*.py, write-ups in experiments/
python3 -m panna.odds             # vs bookmaker closing odds + disagreement rating (~1 min) -> odds_results.pkl, model_vs_market_2025.csv
```
Use `/opt/anaconda3/bin/python3` (the system python3 has no pandas). The odds CSVs come from football-data.co.uk and are downloaded by hand into `~/.cache/pannadata/raw/odds`, because the site's robots.txt blocks AI agents (links in the `panna/odds.py` docstring).
- **League coefficients:** log change in a player's per-90 output when he changes league = new-league coefficient − old-league coefficient + age effect, fitted by weighted ridge least squares on 5,051 cross-league season pairs (leagues = nodes, movers = edges; all 37 leagues connected to the EPL).
  - **Agreement:** rank correlation 0.86 with median Transfermarkt value and 0.74 with pannadata's own `league_strength` (15 leagues).
  - **Held-out 2025 movers (n = 1,039):** significantly lower prediction error than age-only for shots, key passes, progressive passes and pass volume; no gain for dribbles or defensive actions; goals not significant.
  - **Translation of 20 league goals into Premier League goals:** Championship 13.5, Eredivisie 10.8, MLS 10.9, Denmark 8.6, Iceland 6.4 (only 3 movers, very uncertain).
  - **Use in recruitment:** the shortlists now rank candidates on numbers translated into the buyer's league.
- **xG model:** distance, angle and Opta tags (header, penalty, set piece, fast break, big chance…), fitted on 2016–2023 and tested on 551k shots from 2024–2025. AUC 0.821 for gradient boosting and 0.814 for logistic regression; slightly over-predicts (11.8% vs 10.5%).
- **Match outcomes (home / draw / away), test season 2025, n = 11,155, log loss:**

  | Model | Log loss | Correct |
  |---|---:|---:|
  | Class frequencies | 1.0748 | |
  | Elo | 1.0169 | |
  | Gradient boosting: Elo + rolling xG form | 1.0116 | |
  | **+ lineup (starting XI market value, plus-minus ratings from earlier seasons only)** | **1.0099** | 50.4% |
  | Neural network with 8-d player embeddings (a team = mean of its XI) | 1.0144 | |

  - The lineup gain over form is not significant (−0.0017, CI −0.0038 to +0.0005).
  - Deep learning beat Elo but not gradient boosting.
  - A first version that used in-sample ratings was worse than Elo on the test season; that leak is fixed.
- **Player impact:**
  - **RAPM** (ridge plus-minus on xG difference, match level): top players are Ederson, Salah, Rúben Dias and Bruno Guimarães, but players of dominant teams (Celtic, Rangers) are over-rated.
  - **Star absence** (`python3 -m panna.impact`): when a team's most valuable player (≥ 1,500 minutes) does not start, it gets **0.125 fewer points per match** (95% CI 0.108–0.143), goal difference −0.18, xG difference −0.09: **about 5 points a season**. Team-season fixed effects, pre-match Elo and home as controls, SEs clustered by team-season; 4,537 team-seasons, 147,515 team-matches 2017–2025. Unchanged without the last 6 rounds (−0.124). Clubs with a €60m+ star lose less (−0.09, wide CI): their backups are expensive too. Absences are not random (injury, rest), so this is an association.
  - **Old swap test, replaced:** removing the best-rated starter from the lineup model's input changed predicted points by only 0.03 per match. That measured how little the gradient-boosting model reacts (a step function; exactly 0 in a quarter of matches), with an *average* player as replacement and shrunk ridge ratings, not the player's real effect.
- **Against the betting market** (closing odds, margin removed; 27 leagues, 8,937 matched test matches; team names matched by similarity plus learned aliases):
  - **Market 1.0005 vs our best model 1.0142** (difference CI 0.010–0.017); the neural network is at 1.0178.
  - **Beyond the odds:** adding our model's probabilities to the market's in a cross-validated stack makes log loss slightly *worse* (+0.0006). The model knows nothing the closing line doesn't.
  - **Disagreement rating** (Jensen–Shannon divergence per match, ten bins): when model and market agree, they are equally good. In the most-disagreeing tenth, the model gives its favoured outcome 48% vs the market's 34%, and it happens 35% of the time, so the market is right.
  - **Biggest disagreements:** rotated squads before cup games, end-of-season matches with nothing at stake, and promoted or relegated teams whose Elo was carried across divisions.
  - **Betting** on the model's edges loses 8–9% at every pre-set threshold.
  - **Close to the market** only in a few small leagues (Finland, Portugal, Romania; not significant).
- **Closing the gap** (`panna/match_features.py`): six new pre-match feature groups.
  - **schedule:** rest days, days to the next match, next or previous match continental or cup, matches in the last 14 and 30 days. Built from all club fixtures, cups and continental games included.
  - **rotation:** regulars in the XI, XI value and rating against the team's usual level, tired starters, formation.
  - **stakes:** table position, season progress, and gaps to title, Europe and relegation relative to the points left.
  - **ratings:** an Elo with season regression and newcomer priors for promoted or relegated teams, plus an xG Elo.
  - **form+:** exponentially weighted, long-window and home/away xG form, and draw rates.
  - **league:** the league's home-win and draw rates.
  - **Results:**
    - Best model, all groups together: 2025 log loss 1.0081, down from 1.0099. The gain is −0.0018, CI −0.0037 to +0.0001.
    - Congestion alone is significant (−0.0013, CI −0.0022 to −0.0006); the new Elo is the most important group.
    - Gap to the market falls from 0.0137 to 0.0112 but stays significant. The model still adds nothing beyond the odds, and betting on it loses about 7%.

## Scoreline model (built): `panna/goals_model.py` + `10_goals_model.ipynb`
- **Model:** Poisson gradient boosting predicts each team's goals from all pre-match features. Goals are combined into a scoreline grid (Dixon–Coles low-score correction), and every outcome is read off the grid: 1X2, over/under 0.5–4.5, both teams to score, clean sheets, most likely scores.
- **Two targets compared:** actual goals, and match xG converted to goals; plus a blend of the two weighted on 2024.
- **Data issue found:** our xG per match rose from 2.4 (2016) to 3.0 (2025) while goals stayed at about 2.7, because Opta tagging changed. A fixed xG-to-goals conversion therefore over-predicted 2025 goals (2.95 vs 2.75). Fixed with the league's goals and xG over the previous 365 days as pre-match features.
- **Results, 2025 test (n = 11,155):**
  - **1X2:** 1.0073, as good as the best direct classifier (1.0081, difference not significant).
  - **Exact score:** log loss 2.90 vs 2.99 for league averages; well-calibrated over/under and both-teams-to-score.
  - **xG vs goals as target:** about equal after the drift fix; the blend is best.
- **Against the market:**
  - **Over/under 2.5 (n = 5,100):** gap 0.005, half the 1X2 gap. Level with the market in Serie A, Scotland, Portugal and League Two (no league significant). No betting edge (−5 to −8%).
- **Output:** a prediction card for every 2025 match in `goals_predictions_2025.csv`.

## Improvement experiments and final model (built): `panna/exp_*.py`, `experiments/*.md`, `panna/final_model.py`
Five tracks were run in parallel through one harness (`panna/exp_eval.py`): choose on 2024, test once on 2025.

| Track | 2025 vs reference | Kept |
|---|---|---|
| models: xG-drift correction, tuned LightGBM, logistic regression, stacking | −0.0028 [−0.0043, −0.0013] | yes |
| players: monthly attack/defence ratings with a market-value prior | −0.0015 [−0.0031, −0.0001] | yes |
| goals: Dixon–Coles ratings, both teams in one model, COM-Poisson | −0.0015 [−0.0025, −0.0004] (1X2) | yes |
| ratings: pi / Poisson / Kalman | +0.0002 [−0.0010, +0.0013] | pi_x only |
| external: managers, referees, crowds, derbies | −0.0001 [−0.0009, +0.0006] | no |

- **Final ensemble** (LightGBM + logistic regression + scoreline model, stacked): **2025 log loss 1.0042** vs 1.0081 before (−0.0038, CI −0.0057 to −0.0020).
- **Against the closing odds:**
  - 1.0082 vs 1.0005; the gap is down from 0.0112 to 0.0077.
  - Level with the market in Finland, Argentina, Denmark, Portugal, Brazil and the Eredivisie. The point estimates are just below the market, but no league is significant (CIs about ±0.015).
  - Clearly behind in the major leagues.
  - Adding the model to the market is borderline (+0.0005, CI touching 0).
  - Betting loses 3–5%.
