"""Money concentration in European football, from the transfermarkt-datasets export (data/transfermarkt/).

Squad value: on 1 September of each year, each player's latest valuation in the previous 12 months, summed by the club
he was at on that valuation; restricted to 12 European top divisions that the export covers in every year.
Transfer spending: fees paid per season (to_club), all clubs in the export.
"""
import pandas as pd, numpy as np
TM = "data/transfermarkt/"
LEAGUES = ["GB1", "ES1", "IT1", "L1", "FR1", "PO1", "NL1", "BE1", "TR1", "SC1", "DK1", "GR1"]
BIG5 = ["GB1", "ES1", "IT1", "L1", "FR1"]


def squad_values():
    V = pd.read_csv(TM + "player_valuations.csv.gz", parse_dates=["date"])
    out = []
    for y in range(2012, 2026):
        snap = pd.Timestamp(f"{y}-09-01")
        w = V[(V.date <= snap) & (V.date > snap - pd.Timedelta(days=365))]
        w = w.sort_values("date").drop_duplicates("player_id", keep="last")
        w = w[w.player_club_domestic_competition_id.isin(LEAGUES)]
        c = w.groupby(["current_club_id", "current_club_name", "player_club_domestic_competition_id"]).market_value_in_eur.agg(["sum", "size"])
        c = c.reset_index().rename(columns={"player_club_domestic_competition_id": "league", "sum": "value", "size": "players"})
        c = c[c.players >= 15]          # a real first-team squad (drops reserve/youth/"Unknown" entries)
        c["year"] = y
        out.append(c)
    return pd.concat(out)


def concentration(C):
    rows = []
    for y, g in C.groupby("year"):
        v = g.value.sort_values(ascending=False).values
        n = len(v)
        x = np.sort(v)
        gini = (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())
        rows.append(dict(year=y, clubs=n, total_bn=v.sum() / 1e9, top20_share=v[:20].sum() / v.sum(),
                         top20_bn=v[:20].sum() / 1e9, median_club_m=np.median(v) / 1e6,
                         top20_vs_median=v[:20].mean() / np.median(v), gini=gini))
    return pd.DataFrame(rows)


def spending():
    T = pd.read_csv(TM + "transfers.csv.gz", parse_dates=["transfer_date"])
    T = T[(T.transfer_fee > 0) & T.transfer_date.between("2012-06-01", "2025-09-30")]
    T["season"] = T.transfer_date.dt.year.where(T.transfer_date.dt.month >= 6, T.transfer_date.dt.year - 1)
    rows = []
    for s, g in T.groupby("season"):
        c = g.groupby("to_club_name").transfer_fee.sum().sort_values(ascending=False)
        rows.append(dict(season=s, fees_bn=c.sum() / 1e9, top10_share=c.head(10).sum() / c.sum(),
                         n_50m=int((g.transfer_fee >= 50e6).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    C = squad_values()
    K = concentration(C)
    print(K.round(3).to_string(index=False))
    print(C[C.year == 2025].sort_values("value", ascending=False).head(20)[["current_club_name", "league", "value"]].assign(value=lambda d: (d.value / 1e6).round(0)).to_string(index=False))
    print(spending().round(3).to_string(index=False))
    C.to_csv("results/squad_values.csv", index=False)
