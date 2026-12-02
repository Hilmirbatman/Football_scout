"""Signing backtest: if a small club had used the finder in past windows, what would it have got?

    OMP_NUM_THREADS=2 /opt/anaconda3/bin/python3 analysis/backtest.py      -> results/backtest.pkl, backtest_picks.csv
    (needs PROCESSED/moneyball_all.parquet from analysis/moneyball.py)

Every summer window t = 2016..2023, for each position group, a club with a EUR 5m budget picks 10 players from the
pool: value <= EUR 5m, age 21-28, a regular starter in t (>= 10 starts, so a plus-minus rating exists), not in the top
10. Strategies (only information available at the window is used):
    star-like            highest similarity to the average profile of the group's 10 most valuable players
    rating               highest current plus-minus rating (the "just use the model" answer)
    star-like + rating   sum of both z-scores
    overlooked markets   star-like, but only from leagues the transfer graph found under-priced
    pool average         what a random signing from the same pool gets (the baseline)
    top 10 (reference)   the stars themselves, at their price
Outcomes one season later (t+1):
    resale   value growth (value 1 July after t+1 / value 1 July after t - 1) and the EUR gain, for players with a value
    points   plus-minus over his starts in t+1, in points per 38 full matches (x0.4 calibration, 24.75 points per xG/90)
    step_up  his club in t+1 has a squad value >= 1.5x his club in t
Uncertainty: bootstrap over players (2,000 draws); consistency = share of the 48 windows (8 seasons x 6 groups) in
which the strategy beats the pool average.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd

from panna.download import PROCESSED

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
BUDGET, N_PICK, AGES = 5e6, 10, (21, 28)
PTS = 0.4 * 24.75                                         # points per 38 per xG/90 of net rating (calibrated)
CHEAP = ["Allsvenskan", "Eliteserien", "Scottish_Premiership", "League_One", "Primeira_Liga"]   # transfer_graph.py
rng = np.random.default_rng(0)

P = pd.read_parquet(os.path.join(PROCESSED, "moneyball_all.parquet"))
P = P[P.season_start.between(2016, 2023)]
# Also fix old cached inputs, without requiring the expensive moneyball rebuild.
from panna.valuation_history import followup
vnext = followup(P, pd.read_csv(os.path.join(PROCESSED, "tm_link.csv"), dtype=str))
P["value_next"] = vnext.observed_value
P["value_next_date"] = vnext.observed_date
P["growth"] = P.value_next / P.value - 1
P["gain_m"] = (P.value_next - P.value) / 1e6
P["pts"] = P.net_next * PTS
P["pts_now"] = P.net * PTS

pool = P[(P.value <= BUDGET) & ~P.is_top & P.age.between(*AGES) & P.net.notna() & P.sim_star_z.notna()].copy()
pool["net_z"] = pool.groupby(["season_start", "group"]).net.transform(lambda x: (x - x.mean()) / x.std())
pool["combo"] = pool.sim_star_z + pool.net_z
print(f"pool: {len(pool)} player-seasons, {pool.player_id.nunique()} players")

STRATS = {"star-like": ("sim_star_z", None), "rating": ("net", None), "star-like + rating": ("combo", None),
          "overlooked markets (star-like)": ("sim_star_z", CHEAP)}
picks = []
for (s, g), d in pool.groupby(["season_start", "group"]):
    for name, (col, leagues) in STRATS.items():
        dd = d if leagues is None else d[d.competition.isin(leagues)]
        picks.append(dd.nlargest(N_PICK, col).assign(strategy=name))
    picks.append(d.assign(strategy="pool average"))
tops = P[P.is_top & P.net.notna()].assign(strategy="top 10 (reference)")
B = pd.concat(picks + [tops], ignore_index=True)
B["window"] = B.season_start.astype(str) + "-" + B.group


def boot(x, f=np.mean, n=2000):
    x = np.asarray(x.dropna())
    if len(x) < 5:
        return np.nan, np.nan
    m = np.array([f(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


agg = {"growth": "median", "pts": "mean", "step_up": "mean"}                 # growth is skewed: compare medians
base = B[B.strategy == "pool average"].groupby("window").agg(agg)
rows = []
for name, d in B.groupby("strategy", sort=False):
    win = d.groupby("window").agg(agg)
    r = {"strategy": name, "n": len(d), "price_m": d.value.mean() / 1e6, "age": d.age.mean(),
         "pts_now": d.pts_now.mean(),
         "still_valued": d.value_next.notna().mean(), "growth_median": d.growth.median(),
         "gain_m_mean": d.gain_m.mean(), "gain_per_eur": d.gain_m.sum() / (d.value[d.gain_m.notna()].sum() / 1e6), "regular_next": d.pts.notna().mean(), "pts_next": d.pts.mean(),
         "step_up": d.step_up.mean()}
    r["growth_lo"], r["growth_hi"] = boot(d.growth, np.median)
    r["pts_lo"], r["pts_hi"] = boot(d.pts)
    if name not in ("pool average", "top 10 (reference)"):
        j = win.join(base, rsuffix="_b").dropna()
        r["beats_pool_growth"] = (j.growth > j.growth_b).mean()
        r["beats_pool_pts"] = (j.pts > j.pts_b).mean()
        r["beats_pool_step_up"] = (j.step_up > j.step_up_b).mean()
        r["windows"] = len(j)
    rows.append(r)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
print("\nbacktest 2016-2023 windows, outcomes one season later:\n", R.round(3).to_string(index=False))

# the headline: a star-like pick vs the real thing
st, tp, pa = (R.set_index("strategy").loc[k] for k in ["star-like + rating", "top 10 (reference)", "pool average"])
print(f"\nstar-like + rating pick vs top 10: {100 * st.price_m / tp.price_m:.1f}% of the price, "
      f"points per 38 {st.pts_next:+.2f} vs {tp.pts_next:+.2f} (pool {pa.pts_next:+.2f}), "
      f"median value growth {100 * st.growth_median:+.0f}% vs {100 * tp.growth_median:+.0f}% (pool {100 * pa.growth_median:+.0f}%)")

# by group, the combined strategy vs pool
byg = (B[B.strategy.isin(["star-like + rating", "pool average"])]
       .groupby(["group", "strategy"]).agg(growth_median=("growth", "median"), pts=("pts", "mean"), n=("player_id", "size"))
       .unstack("strategy").round(3))
print("\nby group:\n", byg.to_string())

cols = ["strategy", "season_start", "group", "player_name", "team_name", "competition", "age", "value", "value_next",
        "growth", "pts_now", "pts", "step_up"]
B[B.strategy != "pool average"][cols].to_csv(os.path.join(HERE, "backtest_picks.csv"), index=False)
pd.to_pickle({"summary": R, "by_group": byg}, os.path.join(HERE, "backtest.pkl"))
