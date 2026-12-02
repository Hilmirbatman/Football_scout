# Reading texts for 11_lsh_values.ipynb (read by make_nb11.py). Numbers are from the run of 2026-11-24.
R = {
"link": """**Reading it**
- **16,472 players linked** (13,103 by birth date + name, 3,369 by name + club-season). The rules (`panna/market.py`) were tightened for this notebook:
  - Twins (Jurriën and Quinten Timber share a birth date) are separated by first name.
  - One person split into two pannadata ids (Jude Bellingham) keeps the link.
  - Birth-date typos (Gvardiol: 23 Jun in pannadata, 23 Jan on Transfermarkt) fall back to club + season.
  - Namesakes are decided by club evidence. pannadata gives a Columbus Crew "L. Díaz" the Liverpool player's birth date, so the record that played for Porto and Liverpool gets the link.
  - About 40 wrong surname matches of the first version (e.g. "G. Martirena" → *Elías Torres*, through the last word of a long legal name) are gone.
- **Share of player-seasons with a value is ≥ 96% in 12 European leagues** but low in Iceland, Ireland, Finland, England's League One and Two, Hungary, Israel, the UAE and Slovakia (5–28%). The export follows the leagues Transfermarkt-datasets scrapes. Those are exactly the players a value estimate is needed for.""",

"scurve": """**Reading it:** the observed share of pairs that become candidates follows the theoretical S-curve **1 − (1 − p¹²)⁶⁴** almost exactly, over 200,000 random pairs plus the true neighbour pairs. Pairs below cosine 0.3 are candidates less than 15% of the time; pairs above 0.75 almost always are. The threshold (P = 0.5) sits at cosine ≈ 0.55, and true top-10 neighbours have cosine ≈ 0.75. So the banding filters out most of the data while keeping the pairs we want, as the theory says it should.""",

"bench": """**Reading it**
- **Each query checks 5.1% of the 71,580 player-seasons** (3,684 candidates on average instead of 71,579), and finds **88.6% of the exact top 10**. The neighbours it misses are nearly as similar: the mean cosine of the LSH top 10 is 0.750 vs 0.753 for the exact top 10.
- **The sweep shows the trade-off the bands × rows choice controls.** More rows per band make the filter stricter: 20 × 16 checks only 0.5% but recalls 35%. More bands make it looser: 40 × 10 checks 7.6% and recalls 90%. We use 64 × 12 (5%, 87–89%).
- **Honest timing:** at this size LSH is *not* faster in wall-clock time (196 s vs 86 s for brute force). The brute-force search is one BLAS matrix product per 512 rows, while our LSH query is a Python loop over 64 dictionaries per row. The gain is in the work done (≈ 20× fewer similarity computations), and it grows with the data: brute force costs O(n²), while LSH costs about O(n) as long as bucket sizes stay bounded. For the whole archive (≈ 232,000 player-seasons, 2010–2026, before the reliability filter) that is what matters.""",

"examples": """**Reading it**
- **Gyökeres (Sporting 2023/24):** his closest style matches are Gameiro, Kolo Muani, Isak, Werner and Núñez: fast, direct strikers who run in behind. Several were sold for €50m+ soon after.
- **Gvardiol (Manchester City 2023/24):** Zinchenko, Alex Sandro, Delph and Shaw. Guardiola used Gvardiol as an inverted left-back, and the profile picks that up: style is about *role*, not listed position.
- The query looks at only 7.8–10.7% of the data and returns neighbours from any league and season.""",

"value": """**Reading it**
- **Team quality is the strongest input.** League × role × age context explains 55% of the variance in log value (out of fold, folds by player). Adding the leave-one-out value of the teammates raises it to **80%**: Transfermarkt values a player largely by the club he plays for.
- **LSH neighbours add a little on top: 79.8% → 81.6%.** On their own they explain 21%, and they add 9 points to the context-only model (54.5% → 63.9%), the same size as in notebook 05 (56% → 65%). With team quality in the model, most of that overlaps: good clubs have players who play like other good clubs' players.
- **Every one of the 71,580 player-seasons now has an estimate**, 19,481 of them without a Transfermarkt value. Players without a birth date (no age) or with fewer than 3 valued teammates use simpler models (tiers 2–4, R² 0.63–0.75).
- **Systematic error:** like any regression, the estimate is pulled towards the middle. Stars are under-estimated and veterans over-estimated (next section).""",

"gaps": """**Reading it**
- **Highest estimates without a Transfermarkt value:** mostly English Championship players (Sunderland, Sheffield United, Middlesbrough, Leeds): the export has few 2025 valuations for second-tier clubs. The estimates (€8–18m for established Championship starters, €27m for Yarmoliuk at Brentford) are in a plausible range.
- **Estimate far above value:** mainly veterans aged 33–36 (Lucas Vázquez, Iñigo Martínez, Gündoğan, Gueye, Morsy) and players without a birth date in pannadata (A. Smith, 34, enters the model without age). The model knows they play like valuable players; the market discounts age and contract length.
- **Estimate far below value:** young high-ceiling players (Nico Williams, Dorgu, Wanner, Bischof, Stassin) and stars (Kane). Transfermarkt prices potential and reputation, and the profile of one season cannot see either.
- **Use:** the estimate fills the gaps for players Transfermarkt does not cover. Where both exist, the gap points to age, potential and reputation, not to "mispriced" players. Notebook 05 tests mispricing properly (future value change).""",

"summary": """## Summary
| | Result |
|---|---|
| Data | 71,580 reliable main-club outfield player-seasons, 2016/17–2025/26, 37 leagues, 171 standardised features |
| Transfermarkt link | 16,472 players; 52,099 player-seasons with a value (≥ 96% in 12 European leagues, 5–28% in the smallest) |
| LSH (64 bands × 12 rows, random hyperplanes) | S-curve matches theory; each query checks 5.1% of rows; recall@10 0.886; neighbours' cosine 0.750 vs 0.753 exact |
| Wall-clock | Not faster than BLAS brute force at this size (196 s vs 86 s); ≈ 20× fewer similarity computations, O(n) vs O(n²) |
| Value model (out-of-fold R², log value) | context 0.55 → + team 0.80 → + LSH neighbours **0.82** (LSH alone 0.21; context + LSH 0.64) |
| Coverage | **Every** player-season gets an estimate (19,481 without a Transfermarkt value) |

**Course topics:** finding similar items with LSH (random hyperplanes for cosine distance, banding, S-curve, parameter choice), implemented from scratch in numpy.

**Limitations**
- Estimates regress to the mean: stars and young high-potential players are under-valued, veterans over-valued.
- About 31% of reliable players have no birth date in pannadata, so their estimate cannot use age.
- The neighbour value uses Transfermarkt values from every season (shifted by the season mean), so it inherits Transfermarkt's own biases (big clubs, Europe).""",
}
