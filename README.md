# Affordable midfielders with star-like profiles

DTU 02807 final project. **Question:** can a smaller club use similarity search to find affordable central
midfielders who play like the most valuable midfielders, and does that resemblance identify players whose market
value later grows?

**Read this:** [`final_project.ipynb`](final_project.ipynb) — the whole project, top to bottom, with all results.
Sections 1–6 follow the report (section 6 = report appendix A.1); 7–10 add longer horizons, the AGF example and the automated checks.

## Methods

| | Method | Code |
|---|---|---|
| Course method (similar items) | shingling into action@zone multisets, Jaccard, MinHash, LSH banding | `scouting/minhash.py` (own implementation) |
| Outside method | ridge regression (challenger model) | `scouting/evaluate.py` |
| Outside method | OLS with cluster-robust standard errors | `scouting/evaluate.py` |
| Outside method | budget-matched historical backtest, bootstrap intervals | `scouting/evaluate.py` |
| Evaluation tool | automated checks (no look-ahead, similarity code, fair comparisons) | `scouting/checks.py` |

## Folder

```
final_project.ipynb   the notebook (run top to bottom)
protocol.json         the design, written before any outcome was computed (+ two recorded amendments)
scouting/
  data.py             load data, decision windows, values and outcomes, reference players, candidate pool
  minhash.py          shingles, exact Jaccard, MinHash, LSH (the course method)
  evaluate.py         similarity features, regression, ridge challenger, backtest
  checks.py           automated checks run at the end of the notebook
data/                 compact inputs + MANIFEST.json with sources and SHA-256 fingerprints
results/              tables and figures written by the notebook (figures/data_pipeline.png is the report's data figure, drawn separately)
requirements.txt
```

## Run

```bash
pip install -r requirements.txt
jupyter notebook final_project.ipynb      # then Run All (about 3-5 minutes)
```

## Data

- Event profiles: [pannadata](https://github.com/peteowen1/pannadata) (Opta-based, 37 leagues, 2016/17–2024/25
  without 2019/20), 54,562 player-seasons with at least 900 event minutes.
- Market values: [transfermarkt-datasets](https://github.com/dcaribou/transfermarkt-datasets) (CC0), linked by
  birth date and name.
