# Reading texts for 12_pressing.ipynb (read by make_nb12.py). Numbers are from the run of 2026-11-24.
R = {
"link": """**Reading it**
- **2,237 of 2,651 StatsBomb matches link to an Opta match**, and **5,772 players** link to a pannadata id; the spot checks are clean (e.g. *José Rodolfo Pires Ribeiro* "Dodô" → Dodô, *Alisson Ramsés Becker* → Alisson Becker).
- **74–83% of player-matches attach to a reliable main-club season** in the club competitions. The rest are players without a reliable profile that season (too few minutes, loan spells, goalkeepers).
- **The full 2015/16 big-five seasons are what make this work:** about 1,500 matches and most of the 1,368 measured club seasons. Barcelona, PSG and Leverkusen add 2016–2024 seasons of those teams and their opponents.
- Matches before 2015 cannot attach (our profiles start in 2015/16), and Opta has no Indian Super League. Tournaments attach less often (43–74%) because many national-team players have no reliable club season in our leagues.""",

"reliability": """**Reading it**
- **Pressing volume is a stable trait:** pressures per 90 correlate 0.90 between a player's odd and even matches, and the share in the attacking third 0.93. **Regain rate is mostly noise** (0.51), and press resistance is in between (0.68).
- **Club and national-team pressing differ** (r = 0.61–0.70 for 33 players with both): the national team plays a different system. So we keep them apart and use only club matches as the target.""",

"who": """**Reading it**
- The top of the list is what a football reader expects: Vidal at Barcelona, Rabiot, Verratti and Matuidi at PSG, Pedri, Allan, Firmino (Klopp's first season), Koziello at Nice. Possession adjustment moves the possession teams (Barcelona, PSG) up.
- **Position explains part of it:** midfielders press most (median ≈ 20 adjusted pressures per 90), defenders least (≈ 11). Strikers are in between with a wide spread, from pressing forwards (Firmino, 32) to forwards who wait for the ball.""",

"predict": """**Reading it**
- **The Opta profile predicts club pressing well:** ridge explains **77–79%** of the variance in pressures per 90 out of fold (folds by player), against 38–41% for the position mean. Split-half reliability (0.90) is the ceiling, so most of the predictable part is captured.
- **The LSH neighbour average is clearly worse (R² 0.59–0.61).** It still beats the position mean by 20 points, but averaging the 10 most similar reference players blurs individual differences, and the 1,368 reference seasons are thin in style space (mean neighbour cosine 0.64, vs 0.75 in notebook 11, where 52,099 valued seasons can be neighbours). A blend does not help either (0.772 → 0.768 at 80/20), so the final estimates use ridge.
- Attacking-third share is the most predictable (0.92): the profile knows where a player's defensive actions happen. Regain rate (0.64) and press resistance (0.76) are higher than their split-half reliability would suggest for single seasons, because they are partly team traits (team style is in the profile).
- **International matches are much harder** (R² ≤ 0.45): national-team roles differ from club roles, and the samples are short (3–7 matches).""",

"coefs": """**Reading it:** the profile "sees" pressing through its footprints in Opta's on-ball events. **Fouls, lost challenges and tackles (especially in midfield)** go with pressing: a player who closes down often ends up in duels and commits fouls. Receiving the ball in threatening areas (xT received) and many passes also go with it, a sign of active roles in possession teams. **Aerial duels, clearances and defending in the own box** go with less pressing: those are deep defenders' actions.""",

"everyone": """**Reading it**
- **Every one of the 71,580 player-seasons now has pressing estimates** (pressures, possession-adjusted pressures, attacking-third share, regain rate, press resistance).
- **2024/25 top pressers** are the expected profiles: Mac Allister, Ugarte, Tyler Adams, João Gomes, Laimer, Baumgartner (Leipzig). Among forwards it is Luis Díaz, Saka, Brennan Johnson and Kleindienst, with high attacking-third shares (0.36–0.45). None of these seasons has StatsBomb data; the estimates come from the Opta profile alone.
- **Leverkusen, out of fold:** most players are within ±3 pressures per 90. The model under-predicts the most extreme pressers (Wirtz 32 measured vs 22 predicted, Hofmann 29 vs 16) and over-predicts Xhaka and Kossounou. Like every regression it pulls extremes towards the middle.""",

"summary": """## Summary
| | Result |
|---|---|
| StatsBomb data | 2,651 men's matches streamed (≈ 9 GB, not stored); 74,937 player-match rows kept |
| Link to pannadata | 2,237 matches (date + teams), 5,772 players (names within shared matches) |
| Measured | 1,368 club player-seasons (mostly the full 2015/16 big five) and 685 international |
| Reliability (split-half) | pressures/90 0.90, attacking-third share 0.93, regain rate 0.51; club vs national team 0.61–0.70 |
| Prediction from the Opta profile (out-of-fold R², club) | adj. pressures/90: position 0.38, **LSH neighbours 0.59**, **ridge 0.77**; attacking-third share 0.75 / 0.86 / 0.92 |
| Coverage | Pressing estimates for **all 71,580** player-seasons of notebook 11 |

**Course topics:** finding similar items. The LSH index of notebook 11 supplies the neighbour model, tested honestly against ridge regression, which wins. **Outside method:** StatsBomb event parsing, record linkage across two providers.

**Limitations**
- Most measured seasons are from 2015/16, so the estimates for 2024/25 assume that the relation between Opta footprints and pressing has not changed.
- Pressing depends on the team's system. The profile contains team style only indirectly, so a player who moves to a pressing team will press more than his estimate.
- Regain rate and press resistance are noisy and should not be used for single players.""",
}
