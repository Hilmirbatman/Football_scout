"""Cross-check the moves inferred from pannadata line-ups against Transfermarkt's transfer records.

    /opt/anaconda3/bin/python3 analysis/transfer_crosscheck.py     (after style_fit.py and style_fit_player.py)

Transfer records: data/transfermarkt/transfers.csv.gz (dcaribou/transfermarkt-datasets, CC0, downloaded 2026-11-24
from the maintainer's published files; Transfermarkt itself is not scraped). Players linked by panna.market (tm_link).

A move is CONFIRMED if the linked player has a Transfermarkt transfer dated between 60 days before his last match for
the old club and 60 days after his first match for the new one. club_match: the record's destination club shares a
name word with ours (a check on the date window, club names differ between the sources).
Type of a confirmed move (the export has no loan flag):
    loan     a later record takes him back from the new club to the old one within 400 days
    paid     fee > 0 (not a loan)
    free     fee == 0 or unknown (free transfer, end of contract, or a loan the return rule missed)
Then the fit regressions of style_fit.py / style_fit_player.py are re-run on confirmed non-loan moves only.
"""
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from panna.download import PROCESSED

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")   # outputs
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STOP = {"fc", "afc", "cf", "sc", "ac", "fk", "sk", "if", "bk", "cd", "ca", "club", "de", "the", "1", "sv", "vfb", "vfl",
        "ud", "rc", "us", "as", "ss", "ff", "nk", "hnk", "united", "city", "football", "calcio", "real"}


def words(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return {w for w in re.split(r"[^a-z0-9]+", s) if len(w) > 2 and w not in STOP}


mv = pd.read_csv(os.path.join(HERE, "style_fit_player_moves.csv"), dtype={"player_id": str, "team_id": str, "d_team_id": str})
mv["last_date"], mv["d_first_date"] = pd.to_datetime(mv.last_date), pd.to_datetime(mv.d_first_date)
link = pd.read_csv(os.path.join(PROCESSED, "tm_link.csv"), dtype={"player_id": str})
link = link.drop_duplicates("player_id")
mv = mv.merge(link[["player_id", "tm_id"]], on="player_id", how="left")

T = pd.read_csv(os.path.join(ROOT, "data", "transfermarkt", "transfers.csv.gz"))
T["date"] = pd.to_datetime(T.transfer_date, errors="coerce")
T = T.dropna(subset=["date"]).sort_values(["player_id", "date"])
# loan heuristic: the next record for the same player goes back from to_club to from_club within 400 days
nx = T.groupby("player_id").shift(-1)
T["loan"] = ((nx.from_club_id == T.to_club_id) & (nx.to_club_id == T.from_club_id)
             & ((nx.date - T.date).dt.days <= 400)).fillna(False)
# a record that IS the return from a loan is not a new transfer either
pv = T.groupby("player_id").shift(1)
T["loan_return"] = ((pv.from_club_id == T.to_club_id) & (pv.to_club_id == T.from_club_id)
                    & ((T.date - pv.date).dt.days <= 400)).fillna(False)
byp = {k: g for k, g in T.groupby("player_id")}

rec = []
for r in mv.itertuples():
    out = {"confirmed": np.nan, "club_match": np.nan, "fee": np.nan, "tm_type": "unlinked", "tm_to": None}
    if pd.notna(r.tm_id):
        g = byp.get(int(r.tm_id))
        out["confirmed"], out["tm_type"] = 0.0, "no record"
        if g is not None:
            lo, hi = r.last_date - pd.Timedelta(days=60), r.d_first_date + pd.Timedelta(days=60)
            c = g[(g.date >= lo) & (g.date <= hi) & ~g.to_club_name.isin(["Without Club", "Retired", "Unknown"])]
            if len(c):
                dw = words(r.d_team_name)
                c = c.assign(m=[len(words(x) & dw) > 0 for x in c.to_club_name])
                best = c.sort_values(["m", "date"], ascending=[False, False]).iloc[0]
                out.update(confirmed=1.0, club_match=float(best.m), fee=best.transfer_fee, tm_to=best.to_club_name)
                out["tm_type"] = ("loan" if best.loan else "loan return" if best.loan_return
                                  else "paid" if best.transfer_fee > 0 else "free / unknown fee")
    rec.append(out)
mv = pd.concat([mv, pd.DataFrame(rec, index=mv.index)], axis=1)

print(f"moves: {len(mv)}   player linked to Transfermarkt: {mv.tm_id.notna().mean():.1%}")
lk = mv[mv.tm_id.notna()]
print(f"of linked: confirmed by a transfer record {lk.confirmed.mean():.1%}; of confirmed, destination club name agrees "
      f"{lk[lk.confirmed == 1].club_match.mean():.1%}")
print("\ntype of move:\n", mv.tm_type.value_counts().to_string())
paid = mv[mv.tm_type == "paid"]
print(f"\npaid fees: n={len(paid)}, median EUR {paid.fee.median() / 1e6:.2f}m, mean EUR {paid.fee.mean() / 1e6:.2f}m")
print("\nconfirmation by destination league (linked moves):")
t = lk.groupby("d_competition").agg(linked=("confirmed", "size"), confirmed=("confirmed", "mean"),
                                   loans=("tm_type", lambda s: (s == "loan").mean()),
                                   paid=("tm_type", lambda s: (s == "paid").mean()))
print(t.sort_values("linked", ascending=False).round(2).to_string())

# ---------------------------------------------------------------- robustness: fit test on confirmed non-loan moves
ctrl = "age + I(age**2) + C(group) + same_league + d_strength + src_rank + dst_rank + C(d_season_start)"
rows = []
for sample, D0 in [("all inferred moves", mv), ("confirmed, not loans", mv[mv.tm_type.isin(["paid", "free / unknown fee"])]),
                   ("loans only", mv[mv.tm_type.isin(["loan", "loan return"])]), ("paid only", mv[mv.tm_type == "paid"])]:
    for y, base in [("d_minutes_share", "minutes_share"), ("d_net", "net_src")]:
        for fv in ["style_dist", "fit_cos"]:
            D = D0.dropna(subset=[y, base, fv, "d_strength", "src_rank", "dst_rank", "age"])
            if len(D) < 300:
                continue
            m = smf.ols(f"{y} ~ {fv} + {base} + {ctrl}", D).fit(cov_type="cluster",
                                                                 cov_kwds={"groups": pd.factorize(D.player_id)[0]})
            sd = D[fv].std()
            lo, hi = m.conf_int().loc[fv]
            rows.append({"sample": sample, "outcome": y, "fit": fv, "effect_per_1sd": m.params[fv] * sd,
                         "lo": lo * sd, "hi": hi * sd, "n": int(m.nobs)})
Rb = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\nfit effect per +1 SD (style_dist: larger = worse fit):\n", Rb.round(4).to_string(index=False))
mv.to_csv(os.path.join(HERE, "transfer_crosscheck_moves.csv"), index=False)
Rb.to_csv(os.path.join(HERE, "transfer_crosscheck_fit.csv"), index=False)
