# Football scouting with similarity search (DTU 02807)

**Question:** can free event data and scalable similarity search help a small club find players who play like
expensive targets, in leagues the market overlooks, at a fraction of the price?

**Answer so far:** yes for resale value, not for points. Cheap players who play like the 10 most valuable players in
their position gain more market value and are bought by bigger clubs more often. Their gain in points is small.

## Folders

| Folder | What is in it |
|---|---|
| `analysis/` | the scripts behind the report (one script = one test, docstring at the top says what and how) |
| `results/` | everything those scripts write: `.pkl` / `.csv` results and `figures/` |
| `panna/` | shared code: data build, own course-method implementations (`methods.py`), profiles, LSH, ratings |
| `data/` | Transfermarkt export (dcaribou/transfermarkt-datasets, CC0), downloaded by hand |
| `slides/` | course slides (weeks 1, 3–7), for linking methods to the course |
| `archive/` | earlier work, kept but not part of the report (see below) |

## The analysis, in the order of the argument

| Step | Script | Methods | Course topic? | Result |
|---|---|---|---|---|
| Motivation | `concentration.py`, `motivation_figures.py` | Transfermarkt squad values | – | money gap between leagues |
| 1. Who plays like whom | `minhash.py` | shingling, MinHash, LSH banding, cosine LSH, TF.IDF | yes (week 4, intro) | shingles + cosine find a player's other half-season 31% top-1 (cosine alone 18%) |
| 2. Player and team types | `k_selection.py` | own k-means, Davies–Bouldin, silhouette | yes (week 6) | k = 2 everywhere (technical vs physical), weak separation: a continuum |
| 3. Where to buy | `transfer_graph.py` | transfer graph, Louvain, spectral, Girvan–Newman, betweenness | yes (week 7) | 5 market blocs; Sweden, Norway, Scotland, League One, Portugal 20–30% cheaper |
| 4. What a player is worth on the pitch | `defence_check.py` | plus-minus rating (RAPM, ridge with value prior), calibration | outside | ratings shrink by ×0.4 in later matches; defence ratings are as informative as attack |
| 5. The "next Kane" test | `moneyball.py` | similarity to the top-10 average profile, OLS with controls, placebo | outside (+ step 1) | +5.4% value growth per SD of star-likeness; points gain negligible |
| 6. Backtest | `backtest.py` | past transfer windows, bootstrap | outside | star-like picks from overlooked leagues: €1.5m, +25% value, 48% move to a bigger club |

**Negative results** (reported, they shape the conclusion):

| Script | Test | Result |
|---|---|---|
| `style_fit.py` | does team-style fit (k-means team styles) predict success after a move? | no |
| `style_fit_player.py` | does player-to-team profile fit predict success? | no (centre-backs a small exception) |
| `transfer_crosscheck.py` | do our inferred moves match real Transfermarkt transfers? | 73% confirmed; fit results hold on paid transfers |
| `chemistry.py` | do player-type combinations in a starting XI matter (own A-Priori)? | no: synergies don't replicate out of time |

## Run

```bash
./run_all.sh
```
Runs everything in dependency order (style_fit → k_selection / style_fit_player → transfer_crosscheck →
transfer_graph; minhash → moneyball → backtest). `minhash.py` and `moneyball.py` are the slow ones (~10–20 min).
Python: `/opt/anaconda3/bin/python3`, with `OMP_NUM_THREADS=2`.

## Data

pannadata (github.com/peteowen1/pannadata, Opta-based events for 37 leagues) is cached outside the project in
`~/.cache/pannadata` (about 7 GB). The scripts read the processed files in `~/.cache/pannadata/processed`, built by:

```bash
python3 -m panna.build --all                                # events, lineups, moves (~25 min)
python3 -m panna.market                                     # link players to Transfermarkt -> tm_link.csv
python3 -m panna.lsh                                        # profiles + values -> lsh_values.parquet
OMP_NUM_THREADS=2 python3 -m panna.exp_players build        # plus-minus ratings -> exp/_players_rapm.parquet
```
Full details of every build step are in `archive/README_full_history.md`.

## Archive (not in the report)

- `archive/notebooks/` – notebooks 00–12 from the exploration phase (cleaning, clustering, passing networks, xT,
  match prediction, pressing …). `00_data_cleaning.ipynb` is still useful for the data section.
- `archive/report_unused/` – replaceability, star absence and pressing tests, superseded by the moneyball framing.
- `archive/old_wyscout/` – the first version of the project on Wyscout data.
- `archive/experiments/`, `archive/review/`, `archive/panna_notebook_makers/` – match-model experiments, old
  review pages, and the scripts that generated the archived notebooks.
