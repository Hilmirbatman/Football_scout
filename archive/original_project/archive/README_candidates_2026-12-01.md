# 02807 final project: candidate projects

Deadline Dec 4, 2026. **Current pick:** the basket project (furthest along). The others are set up so they can be compared on the same terms.

## How they line up
Scores 1–10 (higher is better; for "Difficulty", higher means *easier*).

| | A. [Basket](basket/README.md) | B. [Fake reviews](fake_reviews/README.md) | C. [Football transfers](football_transfers/README.md) | D. [Football scouting](football_scouting/README.md) | E. [Medicare billing](healthcare_fraud/README.md) |
|---|---|---|---|---|---|
| **Course topics** | PCY + LSH | LSH + graph clustering | DBSCAN + graph clustering | k-means + passing networks (+ LSH) | PCY + DBSCAN |
| **Course methods essential** | 10 | 10 | 6: must beat a simple ratio | 8: style clustering + passing networks | 8 |
| **Evaluation** | 10: hide-one-item, built | 6: planted campaigns + real Vine-like groups | 5: small known-case list | 7: stability test + transfer link | 4: very few labels |
| **Data size** | 10: 32M rows | 8: millions available | 4: 3k, ~20k after scraping | 9: Wyscout 3.25M events | 10: ~3 GB |
| **Scraping bonus** | ✗ | ✗ | ✓ | ✓ (Wikipedia signings) | ✗ |
| **Originality / interest** | 6 | 8 | 9 | 8 | 8 |
| **Difficulty** (higher = easier) | 9 | 6 | 6 | 4 | 4 |
| **Status** | Evaluation + baselines built | 2 full categories + plan | Data from old project | Full pipeline, transfer tests, player-vs-team (World Cup) test, plus a 52-league pannadata archive (23k scoutable players), a moving-up test and a recruitment study (archetypes, ageing, value model) built | Sample (300k rows) + labels |
| **Overall** | **9** | **7** | **7** | **8** | **6** |

## The main risk for each
- **A. Basket:** seen as "textbook". The re-order vs. new-item split and the hybrid are what lift it.
- **B. Fake reviews:** copy-paste campaigns are rare even in full categories, so the main test is planted campaigns. But the reviewer graph does find real organised groups (very likely Amazon Vine), which gives a real-data check. See [fake_reviews/PLAN.md](fake_reviews/PLAN.md).
- **C. Football transfers:** the course methods must clearly beat "sort by fee ÷ market value"; the dataset is small until the scraper is extended.
- **D. Football scouting:** over-complication (keep to Wyscout 2017/18 as the one main dataset); feature engineering and name matching to transfers take time. LSH is only essential on possessions.
- **E. Medicare billing:** only 5 of 36,927 sample providers match the exclusion list (none for fraud), and the medical codes take time to learn.

## Folders
Each folder has a `README.md` (the project setup) and its data in `data/` (or `data/sample/`).
