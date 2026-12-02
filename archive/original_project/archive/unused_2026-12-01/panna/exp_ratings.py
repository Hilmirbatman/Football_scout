"""Team-strength rating systems as pre-match features for the 1X2 model (experiment track "ratings").

    python -m panna.exp_ratings            # build the best feature set -> PROCESSED/exp/ratings_features.parquet
    python -m panna.exp_ratings tune       # re-run the hyper-parameter grids (2017-2021 fit, 2022-2023 score)

Methods (sources in experiments/ratings.md)
  pi      pi-ratings (Constantinou & Fenton 2013): separate home and away rating per team, updated by the
          (log-damped) error in the predicted goal difference; learning rates lambda (own venue) and gamma (cross
          venue). Run on goals and on a goal / normalised-xG blend.
  pois    online Poisson attack/defence ratings (dynamic Dixon-Coles / Maher model fitted by stochastic gradient,
          close to Wheatcroft's GAP ratings): log E[home goals] = mu_league + ha_league + att_home - def_away.
          League mean and home advantage are learnt online per league. Target = goals / normalised-xG blend.
  kal     Gaussian state-space (Kalman / Glicko-style) rating on the blended goal margin: each team has a mean and
          a variance; the variance grows with days of inactivity and at season start, so the model also reports
          how uncertain each rating is. Per-league home advantage learnt online.
  dc      batch time-weighted Dixon-Coles style Poisson model (Dixon & Coles 1997, exp(-xi * days) weights),
          refitted per league every week on all earlier matches of that league (ridge-penalised).

Common rules
  - Matches are processed one calendar day at a time: all pre-match values of a day are recorded before any
    result of that day is used, so same-day matches never leak (league-level parameters included).
  - xG is normalised per league by goals/xG over the previous 365 days (strictly before the match date), which
    removes the Opta tagging drift (xG per match 2.4 in 2016 -> 3.0 in 2025 while goals stay ~2.7).
  - A team new to a league (promotion / relegation) starts at the league's "entrant prior": the mean rating of
    earlier entrants to that league after their 15th match there (fallback: 30th percentile of current teams).
    Between seasons ratings regress a fraction towards the league mean.
"""
from __future__ import annotations

import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

os.environ.setdefault("OMP_NUM_THREADS", "2")

from panna.download import PROCESSED  # noqa: E402

OUT_DIR = os.path.join(PROCESSED, "exp")
OUT = os.path.join(OUT_DIR, "ratings_features.parquet")


# ---------------------------------------------------------------- data preparation
def xg_ratio(F: pd.DataFrame, window: str = "365D", min_xg: float = 100.0) -> np.ndarray:
    """Per match: league goals / league xG over the `window` before the match date (strictly earlier days).
    Falls back to the all-league ratio over the same window, then to 1.0 (first days of the data only)."""
    ok = F.home_xg.notna() & F.away_xg.notna()
    G = pd.DataFrame({"comp": F.competition, "date": F.date, "g": np.where(ok, F.hg + F.ag, 0.0),
                      "x": np.where(ok, F.home_xg + F.away_xg, 0.0)})

    def rolled(D):
        d = D.groupby("date")[["g", "x"]].sum().sort_index()
        return d.rolling(window, closed="left").sum()

    glob = rolled(G)
    glob_ratio = (glob.g / glob.x).where(glob.x >= min_xg)
    ratio = pd.Series(np.nan, index=F.index)
    for comp, D in G.groupby("comp"):
        r = rolled(D)
        rr = (r.g / r.x).where(r.x >= min_xg)
        ratio.loc[D.index] = D.date.map(rr).values
    fb = F.date.map(glob_ratio)
    return ratio.fillna(fb).fillna(1.0).values


class Data:
    """Arrays in date order + day blocks + team / league codes."""

    def __init__(self, F: pd.DataFrame):
        F = F.sort_values(["date", "match_id"], kind="stable").reset_index(drop=True)
        self.F = F
        teams = pd.Index(pd.unique(pd.concat([F.home_team_id, F.away_team_id])))
        comps = pd.Index(pd.unique(F.competition))
        self.n_teams, self.n_comps = len(teams), len(comps)
        self.h = teams.get_indexer(F.home_team_id)
        self.a = teams.get_indexer(F.away_team_id)
        self.c = comps.get_indexer(F.competition)
        self.season = F.season_start.values.astype(int)
        self.day = (F.date.values.astype("datetime64[D]").astype(np.int64))
        self.hg, self.ag = F.hg.values.astype(float), F.ag.values.astype(float)
        r = xg_ratio(F)
        self.ratio = r
        self.hx = F.home_xg.values * r
        self.ax = F.away_xg.values * r
        self.has_xg = ~(np.isnan(self.hx) | np.isnan(self.ax))
        first_season = F.groupby("competition").season_start.min()
        self.comp_first = first_season.reindex(comps).values
        b = np.flatnonzero(np.r_[True, self.day[1:] != self.day[:-1]])
        self.blocks = list(zip(b, np.r_[b[1:], len(F)]))
        self.match_id = F.match_id.values

    def target(self, w_goals: float) -> tuple[np.ndarray, np.ndarray]:
        """Blend of goals and normalised xG (goals only where xG is missing)."""
        th = np.where(self.has_xg, w_goals * self.hg + (1 - w_goals) * np.nan_to_num(self.hx), self.hg)
        ta = np.where(self.has_xg, w_goals * self.ag + (1 - w_goals) * np.nan_to_num(self.ax), self.ag)
        return th, ta


# ---------------------------------------------------------------- generic driver
def drive(D: Data, model, regress: float = 0.2, entrant_after: int = 15) -> np.ndarray:
    """Runs `model` over all matches in day blocks. Handles season regression and league entrants on the model's
    state matrix model.S (n_teams x d; columns listed in model.regress_cols are regressed / reset)."""
    S = model.S
    cols = model.state_cols
    team_comp = np.full(D.n_teams, -1)
    team_season = np.full(D.n_teams, -1)
    team_n = np.zeros(D.n_teams, int)
    team_entrant = np.zeros(D.n_teams, bool)
    comp_teams: dict = defaultdict(set)          # (comp, season) -> teams
    pool_sum = np.zeros((D.n_comps, len(cols)))
    pool_n = np.zeros(D.n_comps)
    out = None
    for s, e in D.blocks:
        for i in range(s, e):
            c, se = D.c[i], D.season[i]
            for t in (D.h[i], D.a[i]):
                if team_comp[t] == c and team_season[t] == se:
                    continue
                prev_c = team_comp[t]
                cur = [u for u in comp_teams[(c, se - 1)] if team_comp[u] == c] or \
                      [u for u in comp_teams[(c, se)] if u != t]
                if prev_c == c:                                            # same league, new season
                    if cur:
                        m = S[cur][:, cols].mean(0)
                        S[t, cols] = S[t, cols] + regress * (m - S[t, cols])
                    model.new_season(t)
                    team_entrant[t] = False
                elif se == D.comp_first[c] or not cur:                    # league's first season in data
                    model.reset(t, None)
                    team_entrant[t] = False
                else:                                                      # new to this league
                    if pool_n[c] >= 3:
                        prior = pool_sum[c] / pool_n[c]
                    else:
                        prior = np.percentile(S[cur][:, cols], 30, axis=0)
                    model.reset(t, prior)
                    team_entrant[t] = True
                team_comp[t], team_season[t] = c, se
                team_n[t] = 0
                comp_teams[(c, se)].add(t)
            f = model.pre(i)
            if out is None:
                out = np.full((len(D.h), len(f)), np.nan)
            out[i] = f
        for i in range(s, e):
            model.update(i)
            for t in (D.h[i], D.a[i]):
                team_n[t] += 1
                if team_entrant[t] and team_n[t] == entrant_after:
                    pool_sum[D.c[i]] += S[t, cols]
                    pool_n[D.c[i]] += 1
                    team_entrant[t] = False
    return out


# ---------------------------------------------------------------- 1. pi-ratings
class PiRatings:
    """Constantinou & Fenton (2013). S[:, 0] = rating at home, S[:, 1] = rating away (in log-goal units, b=10,
    c=3). Expected goal difference = g(R_home_home) - g(R_away_away), g(r) = sign(r)(10^{|r|/3} - 1)."""
    names = ["pi_home", "pi_away", "pi_exp_gd"]

    def __init__(self, D: Data, lam=0.035, gam=0.7, w_goals=1.0, b=10.0, c=3.0):
        self.D, self.lam, self.gam, self.b, self.c = D, lam, gam, b, c
        self.S = np.zeros((D.n_teams, 2))
        self.state_cols = [0, 1]
        self.th, self.ta = D.target(w_goals)

    def g(self, r):
        return np.sign(r) * (self.b ** (abs(r) / self.c) - 1)

    def new_season(self, t):
        pass

    def reset(self, t, prior):
        self.S[t] = 0.0 if prior is None else prior

    def pre(self, i):
        rh, ra = self.S[self.D.h[i], 0], self.S[self.D.a[i], 1]
        return rh, ra, self.g(rh) - self.g(ra)

    def update(self, i):
        h, a = self.D.h[i], self.D.a[i]
        exp_gd = self.g(self.S[h, 0]) - self.g(self.S[a, 1])
        obs = self.th[i] - self.ta[i]
        e = abs(obs - exp_gd)
        psi = self.c * np.log10(1 + e)
        ph = psi if exp_gd < obs else -psi
        dh, da = ph * self.lam, -ph * self.lam
        self.S[h, 0] += dh
        self.S[h, 1] += dh * self.gam
        self.S[a, 1] += da
        self.S[a, 0] += da * self.gam


# ---------------------------------------------------------------- 2. online Poisson attack / defence
def _poisson_1x2(lh, la, kmax=10):
    k = np.arange(kmax + 1)
    from scipy.stats import poisson
    ph, pa = poisson.pmf(k[None, :], lh[:, None]), poisson.pmf(k[None, :], la[:, None])
    M = ph[:, :, None] * pa[:, None, :]
    pH = np.tril(np.ones((kmax + 1, kmax + 1)), -1)
    return (M * pH).sum((1, 2)), np.einsum("nii->n", M), (M * pH.T).sum((1, 2))


class OnlinePoisson:
    """S[:, 0] = attack, S[:, 1] = defence (log scale; + = scores more / concedes less).
    log lam_home = mu[c] + ha[c] + att_h - def_a ; log lam_away = mu[c] - ha[c] + att_a - def_h.
    Stochastic gradient of the Poisson log likelihood: x += lr * (y - lam)."""
    names = ["pois_lh", "pois_la", "pois_att_h", "pois_def_h", "pois_att_a", "pois_def_a"]

    def __init__(self, D: Data, lr=0.03, lr_league=0.002, w_goals=0.3):
        self.D, self.lr, self.lrl = D, lr, lr_league
        self.S = np.zeros((D.n_teams, 2))
        self.state_cols = [0, 1]
        self.mu = np.full(D.n_comps, np.log(1.3))
        self.ha = np.full(D.n_comps, 0.12)
        self.th, self.ta = D.target(w_goals)

    def new_season(self, t):
        pass

    def reset(self, t, prior):
        self.S[t] = 0.0 if prior is None else prior

    def lams(self, i):
        h, a, c = self.D.h[i], self.D.a[i], self.D.c[i]
        lh = np.exp(self.mu[c] + self.ha[c] + self.S[h, 0] - self.S[a, 1])
        la = np.exp(self.mu[c] - self.ha[c] + self.S[a, 0] - self.S[h, 1])
        return lh, la

    def pre(self, i):
        h, a = self.D.h[i], self.D.a[i]
        lh, la = self.lams(i)
        return lh, la, self.S[h, 0], self.S[h, 1], self.S[a, 0], self.S[a, 1]

    def update(self, i):
        h, a, c = self.D.h[i], self.D.a[i], self.D.c[i]
        lh, la = self.lams(i)
        rh, ra = self.th[i] - lh, self.ta[i] - la
        self.S[h, 0] += self.lr * rh
        self.S[a, 1] -= self.lr * rh
        self.S[a, 0] += self.lr * ra
        self.S[h, 1] -= self.lr * ra
        self.mu[c] += self.lrl * (rh + ra)
        self.ha[c] += self.lrl * (rh - ra)


def pois_features(X: np.ndarray, prefix="pois") -> dict:
    lh, la = X[:, 0], X[:, 1]
    pH, pD, pA = _poisson_1x2(lh, la)
    return {f"{prefix}_lh": lh, f"{prefix}_la": la, f"{prefix}_pH": pH, f"{prefix}_pD": pD, f"{prefix}_pA": pA,
            f"{prefix}_sup": np.log(lh) - np.log(la)}


# ---------------------------------------------------------------- 3. Kalman / Glicko-style rating
class Kalman:
    """S[:, 0] = mean strength (goal-margin units), V = variance. y = m_h - m_a + ha[c] + noise(sigma2).
    Variance grows q per day since the team's last match (capped) and by q_season at a new season."""
    names = ["kal_exp_margin", "kal_sd", "kal_sd_h", "kal_sd_a"]

    def __init__(self, D: Data, q=0.0004, q_season=0.03, v0=0.15, sigma2=2.0, lr_ha=0.002, w_goals=0.3,
                 v_cap=0.5):
        self.D, self.q, self.qs, self.v0, self.s2, self.lrh, self.cap = D, q, q_season, v0, sigma2, lr_ha, v_cap
        self.S = np.zeros((D.n_teams, 1))
        self.V = np.full(D.n_teams, v0)
        self.last = np.full(D.n_teams, -1)
        self.state_cols = [0]
        self.ha = np.full(D.n_comps, 0.35)
        self.th, self.ta = D.target(w_goals)

    def new_season(self, t):
        self.V[t] = min(self.V[t] + self.qs, self.cap)

    def reset(self, t, prior):
        self.S[t] = 0.0 if prior is None else prior
        self.V[t] = self.v0

    def _age(self, t, day):
        if self.last[t] >= 0:
            self.V[t] = min(self.V[t] + self.q * (day - self.last[t]), self.cap)
        self.last[t] = day

    def pre(self, i):
        h, a, c = self.D.h[i], self.D.a[i], self.D.c[i]
        day = self.D.day[i]
        self._age(h, day)
        self._age(a, day)
        return (self.S[h, 0] - self.S[a, 0] + self.ha[c], np.sqrt(self.V[h] + self.V[a]),
                np.sqrt(self.V[h]), np.sqrt(self.V[a]))

    def update(self, i):
        h, a, c = self.D.h[i], self.D.a[i], self.D.c[i]
        pred = self.S[h, 0] - self.S[a, 0] + self.ha[c]
        r = (self.th[i] - self.ta[i]) - pred
        Sv = self.V[h] + self.V[a] + self.s2
        self.S[h, 0] += self.V[h] / Sv * r
        self.S[a, 0] -= self.V[a] / Sv * r
        self.V[h] -= self.V[h] ** 2 / Sv
        self.V[a] -= self.V[a] ** 2 / Sv
        self.ha[c] += self.lrh * r


# ---------------------------------------------------------------- 4. batch time-weighted Dixon-Coles (Maher) model
def dixon_coles_weekly(D: Data, xi=0.0019, ridge=2.0, w_goals=0.3, horizon_days=1100) -> np.ndarray:
    """Per league, refit every 7 days on all earlier matches of the league (weights exp(-xi * age in days),
    matches older than horizon_days dropped). Poisson log-likelihood with home advantage, intercept and ridge on
    attack/defence. Returns lam_home, lam_away (NaN until a team has >= 1 earlier match in the league window)."""
    from scipy.optimize import minimize
    th, ta = D.target(w_goals)
    out = np.full((len(D.h), 2), np.nan)
    for c in range(D.n_comps):
        idx = np.flatnonzero(D.c == c)
        days = D.day[idx]
        week = (days - days.min()) // 7
        x0 = None
        prev_teams = None
        for wk in np.unique(week):
            tgt = idx[week == wk]
            start = days[week == wk].min()
            hist = idx[(days < start) & (days >= start - horizon_days)]
            if len(hist) < 30:
                continue
            teams, inv = np.unique(np.r_[D.h[hist], D.a[hist]], return_inverse=True)
            nt = len(teams)
            hi, ai = inv[:len(hist)], inv[len(hist):]
            wgt = np.exp(-xi * (start - D.day[hist]))
            yh, ya = th[hist], ta[hist]

            def f(p):
                att, dfn, mu, ha = p[:nt], p[nt:2 * nt], p[-2], p[-1]
                eh = mu + ha + att[hi] - dfn[ai]
                ea = mu + att[ai] - dfn[hi]
                Lh, La = np.exp(eh), np.exp(ea)
                nll = np.sum(wgt * (Lh - yh * eh + La - ya * ea)) + ridge * (att @ att + dfn @ dfn)
                rh, ra = wgt * (Lh - yh), wgt * (La - ya)
                g_att = np.bincount(hi, rh, nt) + np.bincount(ai, ra, nt) + 2 * ridge * att
                g_def = -np.bincount(ai, rh, nt) - np.bincount(hi, ra, nt) + 2 * ridge * dfn
                return nll, np.r_[g_att, g_def, rh.sum() + ra.sum(), rh.sum()]

            p0 = np.zeros(2 * nt + 2)
            p0[-2], p0[-1] = np.log(1.3), 0.2
            if x0 is not None:                       # warm start from last week's solution
                pos = {t: j for j, t in enumerate(prev_teams)}
                for j, t in enumerate(teams):
                    if t in pos:
                        p0[j], p0[nt + j] = x0[pos[t]], x0[len(prev_teams) + pos[t]]
                p0[-2:] = x0[-2:]
            res = minimize(f, p0, jac=True, method="L-BFGS-B")
            p = res.x
            x0, prev_teams = p, teams
            tmap = {t: j for j, t in enumerate(teams)}
            att, dfn, mu, ha = p[:nt], p[nt:2 * nt], p[-2], p[-1]
            for i in tgt:
                jh, ja = tmap.get(D.h[i]), tmap.get(D.a[i])
                if jh is None or ja is None:
                    continue
                out[i, 0] = np.exp(mu + ha + att[jh] - dfn[ja])
                out[i, 1] = np.exp(mu + att[ja] - dfn[jh])
    return out


# ---------------------------------------------------------------- feature builders
def pi_feats(D, prefix="pi", regress=0.0, **kw) -> pd.DataFrame:
    X = drive(D, PiRatings(D, **kw), regress=regress)
    return pd.DataFrame({f"{prefix}_home": X[:, 0], f"{prefix}_away": X[:, 1], f"{prefix}_exp_gd": X[:, 2]},
                        index=D.match_id)


def pois_feats(D, prefix="pois", regress=0.2, **kw) -> pd.DataFrame:
    X = drive(D, OnlinePoisson(D, **kw), regress=regress)
    d = pois_features(X, prefix)
    d[f"{prefix}_att_diff"] = X[:, 2] - X[:, 4]
    d[f"{prefix}_def_diff"] = X[:, 3] - X[:, 5]
    return pd.DataFrame(d, index=D.match_id)


def kal_feats(D, prefix="kal", regress=0.2, **kw) -> pd.DataFrame:
    X = drive(D, Kalman(D, **kw), regress=regress)
    return pd.DataFrame({f"{prefix}_exp_margin": X[:, 0], f"{prefix}_sd": X[:, 1], f"{prefix}_sd_h": X[:, 2],
                         f"{prefix}_sd_a": X[:, 3]}, index=D.match_id)


def dc_feats(D, prefix="dc", **kw) -> pd.DataFrame:
    X = dixon_coles_weekly(D, **kw)
    lh, la = X[:, 0], X[:, 1]
    ok = ~np.isnan(lh)
    pH, pD, pA = (np.full(len(lh), np.nan) for _ in range(3))
    pH[ok], pD[ok], pA[ok] = _poisson_1x2(lh[ok], la[ok])
    return pd.DataFrame({f"{prefix}_lh": lh, f"{prefix}_la": la, f"{prefix}_pH": pH, f"{prefix}_pD": pD,
                         f"{prefix}_pA": pA, f"{prefix}_sup": np.log(lh) - np.log(la)}, index=D.match_id)


# ---------------------------------------------------------------- tuning criterion (never touches 2024/2025)
def quick_ll(D: Data, X: pd.DataFrame, fit=(2017, 2021), score=(2022, 2023)) -> float:
    """Multinomial logistic regression on the rating features alone (+ squares), fitted on seasons 2017-2021 and
    scored on 2022-2023. Used to pick rating hyper-parameters cheaply without the 2024 validation season."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    y = D.F.result.map({"H": 0, "D": 1, "A": 2}).values
    Z = X.reindex(D.match_id).values.astype(float)
    Z = np.c_[Z, Z ** 2]
    Z = np.where(np.isfinite(Z), Z, np.nan)
    se = D.season
    tr = (se >= fit[0]) & (se <= fit[1]) & ~np.isnan(Z).any(1)
    te = (se >= score[0]) & (se <= score[1])
    med = np.nanmedian(Z[tr], 0)
    Z = np.where(np.isnan(Z), med, Z)
    sc = StandardScaler().fit(Z[tr])
    m = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Z[tr]), y[tr])
    P = m.predict_proba(sc.transform(Z[te]))
    return float(-np.log(P[np.arange(te.sum()), y[te]]).mean())


def grid(D, builder, cols, space: dict, base: dict | None = None):
    import itertools
    base = base or {}
    keys = list(space)
    rows = []
    for vals in itertools.product(*space.values()):
        kw = dict(base, **dict(zip(keys, vals)))
        t0 = time.time()
        X = builder(D, **kw)
        ll = quick_ll(D, X[cols])
        rows.append({**kw, "ll": round(ll, 5)})
        print(rows[-1], f"{time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(rows).sort_values("ll")


# ---------------------------------------------------------------- best configuration (chosen with `tune`)
BEST = {
    "pi_g": dict(lam=0.035, gam=0.9, w_goals=1.0, regress=0.0),
    "pi_x": dict(lam=0.06, gam=0.7, w_goals=0.3, regress=0.0),
    "pois": dict(lr=0.025, lr_league=0.002, w_goals=0.3, regress=0.0),
    "kal": dict(q=0.0002, q_season=0.03, v0=0.15, sigma2=2.0, w_goals=0.3, regress=0.2),
    "dc": dict(xi=0.0019, ridge=2.0, w_goals=0.3),
}


def build_all(D: Data | None = None, best: dict = BEST, with_dc: bool = False) -> pd.DataFrame:
    if D is None:
        from panna.exp_eval import load_base
        F, _ = load_base()
        D = Data(F)
    parts = [pi_feats(D, prefix="pi_g", **best["pi_g"]), pi_feats(D, prefix="pi_x", **best["pi_x"]),
             pois_feats(D, prefix="pois", **best["pois"]), kal_feats(D, prefix="kal", **best["kal"])]
    if with_dc:                                   # not run in the reported experiment (time / CPU budget)
        parts.append(dc_feats(D, prefix="dc", **best["dc"]))
    return pd.concat(parts, axis=1)


if __name__ == "__main__":
    from panna.exp_eval import load_base
    F, _ = load_base()
    D = Data(F)
    if len(sys.argv) > 1 and sys.argv[1] == "tune":
        print(grid(D, pi_feats, ["pi_exp_gd"], {"lam": [0.02, 0.035, 0.06, 0.1], "gam": [0.3, 0.5, 0.7, 0.9],
                                                 "w_goals": [1.0, 0.5, 0.3, 0.0]}).head(5))
        print(grid(D, pois_feats, ["pois_pH", "pois_pA", "pois_sup"],
                   {"lr": [0.015, 0.025, 0.04, 0.06], "w_goals": [0.0, 0.3, 0.6], "regress": [0.0, 0.2, 0.4]}).head(5))
        print(grid(D, kal_feats, ["kal_exp_margin", "kal_sd"],
                   {"sigma2": [1.0, 2.0, 4.0], "q": [0.0002, 0.0008]}).head(5))
    else:
        X = build_all(D)
        os.makedirs(OUT_DIR, exist_ok=True)
        X.to_parquet(OUT)
        print("saved", OUT, X.shape)
