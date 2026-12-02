"""Motivation figures for the report: the money gap between leagues, and the fate of promoted Premier League clubs.

    python3 analysis/concentration.py        # -> results/squad_values.csv (Transfermarkt squad values, 12 leagues)
    python3 analysis/motivation_figures.py   # -> results/figures/money_gap.png, promoted_fate.png, motivation_numbers.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from panna.download import fetch

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#5f5e5a", "#ecebe7"
OUT = "results/figures"
BIG4 = ["ES1", "IT1", "L1", "FR1"]


def tidy(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, length=0); ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


# ---- 1. median squad value by league group (Transfermarkt, clubs with >= 15 valued players, 1 September)
C = pd.read_csv("results/squad_values.csv")
C = C[C.year >= 2017]                       # the export covers all 12 leagues consistently from 2017
C["group"] = np.where(C.league == "GB1", "Premier League", np.where(C.league.isin(BIG4), "Other big-five leagues",
                                                                      "7 smaller European leagues"))
M = C.groupby(["year", "group"]).value.median().unstack() / 1e6
share = C[C.league == "GB1"].groupby("year").value.sum() / C.groupby("year").value.sum()

fig, ax = plt.subplots(figsize=(6.4, 3.4))
for g, c in [("Premier League", ORANGE), ("Other big-five leagues", BLUE), ("7 smaller European leagues", AQUA)]:
    ax.plot(M.index, M[g], color=c, lw=2, marker="o", ms=4)
    ax.annotate(f"{g}  €{M[g].iloc[-1]:.0f}m", (M.index[-1], M[g].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=INK)
ax.set_xlim(2016.6, 2028.6); ax.set_xticks(range(2017, 2026, 2))
ax.set_ylabel("median club squad value (€m)", color=MUTED); tidy(ax)
ax.set_title("The median Premier League squad is worth 20× a smaller-league squad", fontsize=10, loc="left", color=INK)
plt.tight_layout(); plt.savefig(f"{OUT}/money_gap.png", dpi=200); plt.close()

# ---- 2. promoted clubs: relegated straight back? (pannadata lineups: EPL season s and Championship s-1 / s+1)
O = pd.read_parquet(fetch("opta_lineups.parquet", quiet=True), columns=["competition", "season", "team_name"])
O = O[O.competition.isin(["EPL", "Championship"])]
T = O.groupby(["competition", "season"]).team_name.agg(set)
seasons = sorted(s for c, s in T.index if c == "EPL" and s >= "2011")
rows = []
for i in range(1, len(seasons) - 1):
    s, prev, nxt = seasons[i], seasons[i - 1], seasons[i + 1]
    if ("Championship", prev) not in T.index or ("Championship", nxt) not in T.index:
        continue
    for t in sorted(T["EPL", s] & T["Championship", prev]):
        rows.append(dict(season=s, team=t, relegated=t in T["Championship", nxt]))
R = pd.DataFrame(rows)
R.to_csv("results/promoted_clubs.csv", index=False)
k = R.groupby("season").relegated.agg(["sum", "size"])

fig, ax = plt.subplots(figsize=(6.4, 3.0))
lab = [s[2:4] + "/" + s[7:9] for s in k.index]
ax.bar(lab, k["sum"], color=ORANGE, width=0.62, label="relegated after one season")
ax.bar(lab, k["size"] - k["sum"], bottom=k["sum"], color=GRID, width=0.62, edgecolor="white", linewidth=1, label="stayed up")
ax.set_yticks([0, 1, 2, 3]); ax.set_ylabel("promoted clubs", color=MUTED); tidy(ax)
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.12))
ax.tick_params(axis="x", labelsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/promoted_fate.png", dpi=200); plt.close()

# ---- numbers quoted in the report
last3 = R[R.season >= "2023-2024"]
nums = {
    "EPL share of squad value, 12 leagues, 2017": share.loc[2017], "EPL share 2025": share.loc[2025],
    "median EPL squad €m 2017": M.loc[2017, "Premier League"], "median EPL squad €m 2025": M.loc[2025, "Premier League"],
    "median smaller-league squad €m 2017": M.loc[2017, "7 smaller European leagues"],
    "median smaller-league squad €m 2025": M.loc[2025, "7 smaller European leagues"],
    "EPL / smaller ratio 2017": M.loc[2017, "Premier League"] / M.loc[2017, "7 smaller European leagues"],
    "EPL / smaller ratio 2025": M.loc[2025, "Premier League"] / M.loc[2025, "7 smaller European leagues"],
    "promoted clubs": len(R), "relegated next season": int(R.relegated.sum()),
    "promoted 2023/24-2025/26": len(last3), "of which relegated": int(last3.relegated.sum()),
}
pd.Series(nums).to_csv("results/motivation_numbers.csv", header=["value"])
print(pd.Series(nums).round(3).to_string()); print(k.to_string())
