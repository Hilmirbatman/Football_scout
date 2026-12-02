# Old: the first version on the Wyscout 2017/18 data
The project started on the public Wyscout dataset (Pappalardo et al., *Scientific Data* 2019: five leagues, one season). It was replaced by the much larger pannadata release (52 leagues, 2010-2026, see the main README), so this folder is kept only for reference.

Everything here runs from inside `old/` (`cd old`, then the scripts and notebooks 01-06 as before). `data/transfermarkt` is a link to the project's copy, which the new code also uses. The few method functions the new code needs (k-means, Davies-Bouldin, passing networks, xT grid, pitch distance) were copied unchanged into `panna/methods.py`.

## Data (all free, all downloaded or sampled in `data/`)
| Source | Coverage | Size | In `data/` | Licence |
|---|---|---|---|---|
| **Wyscout public dataset** (Pappalardo et al., *Scientific Data* 2019) ⭐ | **2017/18: Premier League, La Liga, Serie A, Ligue 1 (380 matches each), Bundesliga (306)**, World Cup 2018, Euro 2016: **1,941 matches** | **3.25M events**, 3,603 players with height, weight, foot, role, birth date; 1,811 players have ≥ 500 events | ✅ full (`wyscout/`, 77 MB zipped) | CC BY 4.0 |
| **StatsBomb Open Data** | 2015/16: Premier League, La Liga, Serie A (380 each), Ligue 1 (377), Bundesliga (34): 1,551 matches; plus World Cups, Euros, women's leagues | ~2.9 MB per match, ~4.5 GB total (estimate) | match lists + 10 sample matches (`sample/`) | free with attribution |
| **Impect Open Data** | **Bundesliga 2023/24**, 306 matches | events ~5.5 MB/match (1.7 GB total); **103 ready-made KPIs per player per match** (e.g. "bypassed opponents", pxT) | ✅ all player KPIs (84 MB), players, matches, 3 event files (`impect/`) | open, see repo |
| **Your Transfermarkt data** (`../football_transfers/data/`) | 2015–2025 top transfers with fees and market values | 3,151 transfers | ✅ | own scrape |
| **transfermarkt-datasets** (public, dcaribou on GitHub/Kaggle) | market value history for every player | 650k+ valuations | ✅ (`transfermarkt/`) | public dataset |

**Not usable / checked:**
- **FBref:** its advanced stats were removed on Jan 20, 2026, after Opta ended the data deal (confirmed in news reports). Basic stats remain.
- **Understat** (xG data): could be scraped, but I didn't verify how it serves data now; check its terms first.
- **PFF World Cup 2022:** no free release found. Metrica/DFL tracking samples exist, but only a handful of matches.

### The key link: Wyscout 2017/18 × your transfer data
**323 of the 577 transfers in the 2018 and 2019 seasons** match a Wyscout player by simple name matching (more with fuzzy matching). Among them: Ronaldo → Juventus (€117m), Hazard → Real Madrid (€120.8m), Griezmann → Barcelona (€120m), Mahrez → Man City (€67.8m), Alisson → Liverpool (€72.5m), Pépé → Arsenal (€80m).
So you have **each player's style in the season *before* their transfer, plus what was paid**. That makes two fun, testable questions possible:
1. **"Moneyball":** for each expensive signing, which players with a similar style cost far less (market value at the time)?
2. **"Replacement test":** when a club sold a key player, did it buy someone with a similar style? (Real Madrid lost Ronaldo in 2018 and bought Hazard in 2019.)

## Course methods
Pick two; the first two fit best.
- **General clustering:** k-means / hierarchical clustering of player-style vectors (actions per 90 minutes, by pitch zone, normalised within position) → playing-style roles; Davies-Bouldin index to choose the number of clusters.
- **Graph clustering:** **passing networks.** For each team, players are nodes and passes are weighted edges; Louvain/spectral clustering finds the units that play together (e.g. a left-side triangle). Across 98 teams, compare structures, and use each player's position in the network as extra style features.
- **LSH:** two honest options:
  - **Players as sets:** each player = set of (action type, start zone, end zone) tokens → MinHash similarity. Natural for MinHash, but with ~3,000 players exact search is fast, so present LSH as the method, not as a speed necessity.
  - **Possessions as sets (LSH genuinely needed):** ~1,941 matches × ~250 possessions ≈ **500k possessions (estimate)**. Shingle each possession and find similar attacking patterns across all leagues. All-pairs comparison is ~10¹¹ pairs, so LSH is essential.

## Methods from outside the course (choose one)
- **Expected threat (xT):** value each pass and carry by how much it increases the chance of scoring (Karun Singh's model), computed from the Wyscout events. Makes the profiles about *value*, not just volume.
- **NMF on action heat maps:** a known method for discovering player roles from spatial data.
- **PCA:** for reducing correlated features, compared with and without.

## Evaluation
- **Stability test (main metric):** build each player's profile from two separate halves of their matches; the method should find the player themself as the nearest neighbour of their other half (top-1 / top-5 rate). This needs no labels.
- **Role check:** do the clusters agree with Wyscout's position labels (and where do they disagree in interesting ways)?
- **Transfer tests:** the replacement test and moneyball lists above, plus a few similar-player pairs written down *before* running.
- For LSH: recall of true nearest neighbours vs. speed.

## Is this the right size for the course?
**In scope, and it fits the course well, if you limit it.** The main risk is doing *too much*, not too little.
- ✅ **Course methods essential:** clustering of styles and passing-network communities are both central. LSH is essential only at the possession level.
- ✅ **Data:** 3.25M events is large and messy (good for the grade). Turning events into features is real technical work.
- ✅ **Evaluation:** the stability test gives numbers without any labels; the transfer link adds a story nobody else has.
- ⚠️ **Over-complication risk:** three data providers with different formats and coordinate systems. **Use Wyscout 2017/18 as the one main dataset.** Use StatsBomb or Impect only as an optional "does it hold on other data?" check, or not at all.
- ⚠️ **Name matching** between Wyscout and Transfermarkt needs care (accents, short names). Budget a day.
- ⚠️ **Data is from 2017/18:** it's a method study with historical transfers, not scouting of current players. That's fine for the course.

## Suggested scope (realistic in ~17 days)
1. Wyscout events → per-player, per-90 features by zone, with xT values (outside the course).
2. Clustering into playing styles (course topic 1).
3. Passing-network communities per team (course topic 2), with network-based features added to the profiles.
4. Similarity search + stability test.
5. Transfer link: moneyball and replacement tests on 2018–19 transfers.
6. *Stretch goal:* LSH on possessions.

## Code (built)
| File | What it does |
|---|---|
| `features.py` | Wyscout events (5 leagues, 1,826 matches, 3.07M events) → **1,513 outfield players with ≥ 900 minutes**: 30 per-90 summary stats (progressive passes, dribbles, tackles, average position, …) and 125 `action@zone` tokens (14 actions × 9 pitch zones). Also split-half profiles (the team's odd vs. even matches) for 1,424 players. Builds `data/processed/` in ~30 s |
| `transfers.py` | Links **267 of the 577 transfers from 2018–19** to a Wyscout player (176 by full name, 53 by name + selling club, 38 by name containment). The rest are mostly players from outside the five leagues |
| `similarity.py` | Nearest-player search and the **stability test**, the shared score for every method |
| `01_features.ipynb` | Sanity checks, baseline stability score, example neighbours, transfer links |

**Sanity checks pass:** minutes and goals match reality (Kane 3,083 min, 29 goals; Salah 2,922 min, 32 goals; Messi 34 goals). Left-backs have average y ≈ 14 and Kimmich (right-back) ≈ 84, which confirms the pitch orientation.

**Baseline stability score** (cosine on standardised features): from half of a player's matches, the method picks out the same player among 1,424 as its first choice **29.3%** of the time, and in the top 5 52.9% of the time. Clustering, xT and network features should be judged by whether they raise this.

**First neighbours make football sense:**
- Kane → Džeko, Lewandowski, Batshuayi, Falcao.
- Kanté → Lewis Cook, Lobotka, Kovačić.
- **Mahrez → Malcom, then Ghezzal.** Leicester signed Rachid Ghezzal from Monaco in summer 2018 as Mahrez's replacement, so the replacement test already has a first real example.

## Clustering (built): `clustering.py` + `02_clustering.ipynb`
- **Own implementations** of k-means++ and the Davies-Bouldin index. They match scikit-learn: same DB index (1.7255) and inertia within 0.02%.
- **Representations compared:** raw per-90 counts, token *shares* (style rather than volume) and PCA of the shares (90% variance, 60 components). PCA gives the lowest DB index at every k.
- **k = 8 chosen:** the global DB minimum is k = 4 (too coarse); k = 8 is the next local minimum (DB 1.73). Silhouette is low (~0.18), so **styles are a continuum**, which is worth saying in the report.
- **The eight styles:** target forwards, right-sided creators (Messi, Salah, Mahrez, De Bruyne), left-sided creators (Neymar, Ronaldo, Hazard), central midfielders (Kanté, Busquets), left/right full-backs, left/right-sided centre-backs. Saved to `data/processed/styles.parquet`.
- **Validation without using these in the fit:**
  - Ward hierarchical clustering agrees (ARI 0.62).
  - **Preferred foot follows the clusters although it isn't a feature:** right full-backs 100% right-footed, left full-backs 86% left-footed, and right-sided creators 37% left-footed (inverted wingers) vs. 19% on the left.
  - **89.3% of players land in the same style in both halves of the season.**
- **PCA helps clustering but slightly hurts similarity search** (stability top-1 29.3% → 26.8%). So: PCA for clustering, full profiles for finding similar players.

## Passing networks (built): `networks.py` + `03_passing_networks.ipynb`
- **Pass receivers inferred** (Wyscout has none): the team's next event within 10 s → a receiver for **98% of accurate passes** (1.27M passes).
- **98 team networks:** players as nodes, edge weight = passes between two players per 90 minutes played together.
- **Our own modularity** (matches networkx to 4e-16) and **our own spectral clustering** (normalised Laplacian + our k-means, k chosen by modularity), compared with Louvain.
- **Findings:**
  - **Modularity is low (mean 0.089):** teams pass as one unit, so communities are weak. Louvain and our spectral clustering do about equally well (spectral ≥ Louvain in 43% of teams).
  - **Communities are flank units:** players in a community are closer together across the pitch width than in random communities of the same size (spread 13.3 vs. 15.8; more same-sided than random in **86 of 98 teams**). E.g. Barcelona splits into a left unit (Jordi Alba, Iniesta, Coutinho, Suárez), a right unit (Messi, Sergi Roberto, Semedo, Dembélé) and the back line.
  - **Modularity says nothing about success** (correlation with league points −0.03).
  - **Highest betweenness = deep playmakers** (Banega, Parejo, Seri, Demme, Maxime Lopez), as expected.
- **Network features improve similarity search:** adding 5 network features (strength share, betweenness, PageRank, clustering, give/receive share) raises stability **top-1 from 29.3% to 33.0%** and top-5 from 52.9% to 55.9%.

## Expected threat (built): `xt.py` + `04_expected_threat.ipynb` (method from outside the course)
- **Karun Singh's xT model, implemented from scratch:** a 16 × 12 grid, fitted as a Markov chain on 1.58M moves (passes + carries) and all shots. Each successful move is worth xT(end) − xT(start).
- **The surface looks right:** ~0.005 deep in a team's own half, rising to **0.41** in the cell right in front of goal.
- **Top threat creators by passing (per 90):** Marcelo, De Bruyne, Neymar, Fàbregas, Alexis Sánchez. **Top receivers:** Giroud, Lewandowski, Cristiano Ronaldo (strikers who get the ball in the box). Full-backs and creators add the most xT by passing; target forwards receive the most.
- **Limitation:** carries add little because Wyscout's "Acceleration" events are rare and short.
- **Stability test, all features so far:** baseline 29.3% → + xT 30.5% → + network 33.0% → **+ network + xT 33.9% top-1** (top-5 56.7%). This **full profile** is the one to use for the transfer tests.

## Market values for every player (built): `market_values.py`
- **Why:** the moneyball test needs a market value for *every* candidate, not just the 267 transferred players.
- **Not scraped by us:** Transfermarkt's robots.txt blocks AI agents (incl. Anthropic's) from the whole site, and blocks *all* crawlers from its search and market-value endpoints. So the values come from the public **transfermarkt-datasets** project ([GitHub](https://github.com/dcaribou/transfermarkt-datasets), also on Kaggle as `davidcariboo/player-scores`), downloaded into `data/transfermarkt/`. Cite it in the report. It does **not** count as your own scraping.
- **Matching:** same birth date + at least one shared name word (filler words like "de"/"da" ignored), with a fallback on a unique full name for 37 players whose birth dates differ between providers. Single-word matches are kept only if Transfermarkt's club agrees with the Wyscout team.
- **Result:** **1,504 of 1,513 players matched; 1,503 have a market value on or before 1 July 2018** (median €6m, max €180m). 9 unmatched.
- **Validation:** for the 142 players transferred in 2018, these values agree with your own earlier Transfermarkt scrape at **correlation 0.989**. Where the club disagrees (6 cases), it's a loan or a mid-season move (e.g. Deulofeu to Watford in January 2018), not a wrong match.
- Examples (1 July 2018): Mahrez €50m, Malcom €45m, **Ghezzal €4m**, Salah €150m, Kane €150m, Kanté €60m.

## Transfer tests (built): `transfer_tests.py` + `05_transfer_tests.ipynb`
Uses the full profile (per-90 + tokens + network + xT) and 2018 market values.
- **Moneyball:** for every €50m+ signing in 2018, the 5 most similar players in the same role costing ≤ 25% of the fee. **Two real club decisions are the model's #1 picks:** Leicester replaced Mahrez (€67.8m) with **Ghezzal** (€4m value, signed for €14m), and Real Madrid brought back **Mariano Díaz** (€22m) when Ronaldo left. Limitations: age is ignored (Joaquín, 37, appears for Lemar), and some profiles have no close match (Keïta, best similarity 0.61).
- **Style explains price:** R² of log market value goes from **0.40** (league × role × age, minutes) to **0.58** with the average value of each player's 10 most similar players added. Style neighbours alone: 0.30.
- **The market corrects mispricing:** players the model rated cheap in 2018 lost less value by 2020 (median ×0.80 for the most "undervalued" fifth vs. ×0.61 for the most "overvalued"; values fell overall, partly because of COVID-19). Age-controlled slope −0.18 with style vs. −0.13 with context only, so style adds predictive power. Caveat: part of this is regression to the mean.
- **Replacement test (honest negative result):** for 190 sold players, the club's most similar purchase was **not** closer than random purchases from other clubs (p = 0.27; p = 0.67 for €20m+ sales). But the clearest cases are textbook replacements within the closest 0.1–0.5% of all players: Mahrez → Ghezzal, Fàbregas → Jorginho, Morata → Higuaín, Ronaldo → Mariano, Falcao → Ben Yedder, Nainggolan → Eriksen.

## Player or team? (built): `context_test.py` + `06_player_or_team.ipynb`
The central question that ties the project together: **how much of a player's style is the player, and how much is the team?** The same players are profiled at the World Cup 2018 (165 players with 180+ min) and Euro 2016 (118), i.e. in a different team. Each player's club season is split into a small sample S with the same minutes as his tournament and the rest R; both S and the tournament profile try to find R among all 1,513 club profiles (3 random splits).
- **Style mostly belongs to the player, but the team matters:** with the full profile, R is in the top 5 for **47%** of same-team club samples vs **25%** of World Cup profiles (median rank 6 vs 25 of 1,513) and **20%** for Euro 2016 (also two seasons earlier). Only ~25% of players are found more easily from the tournament (Wilcoxon p < 10⁻⁶).
- **Player-owned features** (retention ≥ 0.9): pitch height, dribbling, crossing, long and progressive passing, carrying (xT), give/receive balance in the passing network. **Team-owned:** involvement (actions and passes per 90, ~0.8), flank (`avg_y` 0.75), and outcomes (assists 0.13, goals 0.69).
- **Biggest changers are role changes** (Sabaly: right-back for Bordeaux, left-back for Senegal; England's back three); the most stable play the same role for club and country (Marcelo, Kroos, Isco, Neymar, Iniesta).
- Links to the transfer tests: clubs don't buy like-for-like, and part of a profile is the team; scouting should match on player-owned features.
- Caveats: the tournament also changes opponents and comes at the end of a long season; network and xT features are weak identifiers at 180 minutes even within one team. `sliding_tackles_p90` is always zero (the Wyscout tag is never set).
