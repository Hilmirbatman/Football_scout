# Affordable stylistic alternatives in football

**Question:** Can event-based similarity search identify affordable alternatives to expensive footballers?

The focused pipeline queries an individual player, retrieves candidates with our hybrid LSH index, reranks by exact
similarity, and optionally ranks financial prospects with ridge regression. Two course topics now address that
same question: LSH (Week 4) and k-means candidate search with Davies–Bouldin evaluation (Week 6). Ridge is the
independently studied supervised machine-learning method. Earlier graph, pressing and match-model experiments
remain background exploration.

## Start here

- **Report draft:** [submission/scouting_report_draft.pdf](submission/scouting_report_draft.pdf).
- **Executed notebook appendix:** [scouting_appendix.ipynb](scouting_appendix.ipynb), including source listings.
- **Frozen design:** [scouting_protocol.json](scouting_protocol.json).
- **Exploratory course extension:** [course_extension_protocol.json](course_extension_protocol.json).
- **Results:** [results/scouting/](results/scouting/).
- **Compact inputs and provenance:** [data/scouting/manifest.json](data/scouting/manifest.json).

The report draft has four pages and fewer than 11,000 non-whitespace characters. Group names and actual contribution
statements are still missing. Fill these before submission. The project brief gives December 4 at the beginning
but December 6 in a later paragraph; confirm the official deadline and plan for the earlier date.

## Reproduce

Use Python 3.11–3.13. Install requirements-scouting.txt in a virtual environment. From this folder, run:

    SCOUTING_PYTHON=python3 ./run_scouting.sh

Without that variable the launcher uses the existing Anaconda Python if present, otherwise python3. The compact
snapshot is included, so the focused evaluation requires no network access and no raw 7 GB download. The pipeline
normally completes in tens of seconds on the development machine. Timings vary with CPU and library versions.

Alternatively open scouting_appendix.ipynb with that environment and Run All. It verifies input checksums, runs
tests, reproduces the complete evaluation and displays the actual source code. To execute it from the terminal:

    python analysis/execute_scouting_notebook.py

The report can be regenerated from results with (requires reportlab):

    python analysis/build_scouting_report.py

To reconstruct the compact inputs on the original project machine:

    python analysis/scouting_pipeline.py --prepare

This last command additionally needs the existing processed pannadata cache (default ~/.cache/pannadata/processed)
and the full Transfermarkt valuation export. PANNA_CACHE selects another cache root. TM_VALUATIONS selects another
valuation file. The original acquisition and preprocessing workflow remains in archive/README_full_history.md.

## Query an individual player

    python analysis/find_alternatives.py --target 'K. Mbappé' --season 2023 --limit 5
    python analysis/find_alternatives.py --target 'K. Mbappé' --season 2023 --limit 5 --rerank
    python analysis/find_alternatives.py --target 'K. Mbappé' --season 2023 --limit 5 --search kmeans

Use an exact player name or player_id, --max-value for the per-player EUR ceiling, and --output for a CSV.
Season 2023 means the historical decision on 1 July 2024. The finder uses LSH and exact candidate reranking,
without consulting future outcomes or silently falling back to exhaustive search. Its optional financial reranking
uses only available past labels. The research comparison additionally matches shortlist price bands and total value;
the interactive finder presents alternatives under the user's per-player ceiling.

The optional k-means index searches the eight nearest of 32 clusters, then applies the same exact hybrid score.
Eight probes were selected on 2022 queries alone, before evaluating 2023/24. This routing option is available only
after the development season; the original financial comparisons continue to use common LSH candidate pools.
Neither search method silently expands an insufficient result to an exhaustive search.

## Course alignment and machine learning

| Component | Role | Notebook evidence |
|---|---|---|
| Week 4: MinHash and cosine LSH | Approximate player retrieval | Exact-neighbour recall, timing, archive scaling |
| Week 6: k-means and Davies–Bouldin | Alternative candidate index | Development-only probe selection, same-query comparison, cluster geometry |
| Outside method: ridge regression | Supervised prediction of one-year log-value change | Actual model fitting, temporal tests against zero-change and past-mean baselines, MAE/RMSE, budget-matched ranking |

K-means is also unsupervised machine learning. Its partitions are computational aids, not established football
archetypes. The appendix explains both algorithms, displays their source, includes two charts, and runs an actual
historical scouting query with each search method. Report1r.pdf was consulted as an example report, not as evidence
about this dataset or a requirement to use its fake-news classification methods.

## Evidence and limits

- Hybrid profiles improve same-role identification across seasons, including after main-club changes. Moved-player
  top-five identification is about 20–22%, versus roughly 0.3% by chance. This is a stability proxy, not expert
  confirmation of replacement quality.
- Same-role LSH recall@10 is about 99.9%. Small filtered searches remain faster by exact search; the larger archive
  benchmark shows a speed advantage, with index construction reported separately.
- K-means search recovers about 98.8% of exact top-ten neighbours while scoring about 62.5% of eligible players,
  compared with about 75.4% for LSH. Query cost is lower in the measured small searches; fit cost is separate.
  Davies–Bouldin is about 2.61. This does not establish natural or sharply separated playing-style categories.
- Ridge slightly improves RMSE in both later seasons, but zero-change predictions have lower MAE. These are
  observed-outcome diagnostics in log-change units, not evidence of recruitment profit.
- Financial evaluation compares individual similarity, average-star reranking, basics-only ridge and ridge plus
  target similarity on the same LSH candidate pools, matching price bands and limiting total starting value.
  Point estimates favour model ranking, but paired uncertainty intervals include no improvement.
- Later seasons were explored earlier in the project. This is chronological evaluation, not a pristine holdout.
- Historical market-value growth is not realised transfer profit. League context, wages, availability, injuries,
  uneven coverage and missing outcomes remain limitations.

The previous +25% similarity growth headline was inflated by follow-up selection. Direct valuation-history lookup
recovers 3,707 missing observations in the older backtest and lowers that median to +12.5%. The corrected helper is
also integrated into analysis/moneyball.py and analysis/backtest.py. Their old result files have not been overwritten;
use the focused results above. Legacy run_all.sh is the broader exploration workflow, not the new report entry point.

## Files and verification

| File | Purpose |
|---|---|
| panna/scouting.py | Own representation, multiset MinHash, hyperplane LSH, query masks and exact reranking |
| panna/cluster_search.py | Own k-means++, Lloyd iterations, Davies–Bouldin and multi-cluster search |
| panna/valuation_history.py | Dated follow-up values, independent of next-season event coverage |
| analysis/scouting_pipeline.py | Stability, retrieval/scaling and spending-controlled evaluation |
| analysis/course_extension.py | Development-selected cluster routing and temporal ML prediction diagnostics |
| analysis/find_alternatives.py | Historical individual-player finder |
| tests/test_scouting.py | Chronology, missing IDs, weighted Jaccard, new-query retrieval and spending constraints |
| analysis/build_scouting_report.py | Four-page PDF and character-count check |
| analysis/build_scouting_notebook.py | Appendix authoring; rebuilding clears execution outputs |

Input snapshots contain 54,562 canonical player-seasons for 20,221 players. The delayed 2019 season and
multiple-club duplicates are removed. Tests check no future or stale valuation is accepted, missing identities remain
missing, exact Jaccard agrees with explicit sets, LSH handles new queries and masks, and matched spending is respected.
Additional checks compare Davies–Bouldin against scikit-learn, handle identical-point clustering, and verify that
probing all clusters reproduces exact retrieval for an unseen query with eligibility restrictions.
Source URLs and SHA-256 checksums accompany the snapshot. All declared quantitative results are reproducible locally.

The earlier overview was preserved in archive/README_before_focus_2026-12-01.md. Earlier notebooks and analyses remain
available as research history, but their uncorrected headlines should not be mixed with the focused evaluation.
