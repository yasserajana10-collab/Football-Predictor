"""Pre-match goal models.

* DixonColes: time-weighted Poisson attack/defence model with the Dixon-Coles low-score
  correction (rho), ridge-shrunk toward a prior (promoted teams start weaker).
* Elo: goal-difference-aware Elo ratings, mapped to expected goals with a fitted log-linear link.

Both produce (lambda_home, lambda_away); the agent blends them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar


def time_weights(dates: pd.Series, ref: pd.Timestamp, xi: float) -> np.ndarray:
    days = (ref - dates).dt.days.to_numpy(dtype=float)
    return np.exp(-xi * np.clip(days, 0, None))


def dc_tau(x, y, lam, mu, rho):
    """Dixon-Coles correction factor for low scores (vectorised)."""
    x = np.asarray(x); y = np.asarray(y)
    tau = np.ones(np.broadcast(x, y, lam, mu).shape, dtype=float)
    tau = np.where((x == 0) & (y == 0), 1 - lam * mu * rho, tau)
    tau = np.where((x == 0) & (y == 1), 1 + lam * rho, tau)
    tau = np.where((x == 1) & (y == 0), 1 + mu * rho, tau)
    tau = np.where((x == 1) & (y == 1), 1 - rho, tau)
    return np.clip(tau, 1e-6, None)


@dataclass
class DixonColes:
    xi: float = 0.0019          # time decay per day (half-life ~ 1 year)
    ridge: float = 2.0          # shrinkage strength toward the prior
    newcomer_prior: float = -0.18
    teams: list = field(default_factory=list)
    att: np.ndarray | None = None
    dfn: np.ndarray | None = None
    intercept: float = 0.0
    home: float = 0.25
    rho: float = -0.05
    fitted: bool = False

    def fit(self, df: pd.DataFrame, ref: pd.Timestamp | None = None) -> "DixonColes":
        if df.empty:
            return self
        ref = ref or df["date"].max()
        self.teams = sorted(set(df.home) | set(df.away))
        idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = df.home.map(idx).to_numpy(); a = df.away.map(idx).to_numpy()
        hg = df.hg.to_numpy(float); ag = df.ag.to_numpy(float)
        w = time_weights(df.date, ref, self.xi)

        # Prior: teams absent from the oldest season in the window are treated as newcomers.
        first_season = df.season.min()
        veterans = set(df.loc[df.season == first_season, "home"]) | set(df.loc[df.season == first_season, "away"])
        prior = np.array([0.0 if t in veterans else self.newcomer_prior for t in self.teams])

        def unpack(p):
            return p[0], p[1], p[2:2 + n], p[2 + n:]

        def nll(p):
            c, hm, att, dfn = unpack(p)
            ll_ = c + hm + att[h] - dfn[a]
            lm_ = c + att[a] - dfn[h]
            lam, mu = np.exp(ll_), np.exp(lm_)
            ll = np.sum(w * (hg * ll_ - lam + ag * lm_ - mu))
            pen = self.ridge * (np.sum((att - prior) ** 2) + np.sum((dfn - prior) ** 2))
            rh = w * (hg - lam); ra = w * (ag - mu)
            g = np.empty_like(p)
            g[0] = rh.sum() + ra.sum()
            g[1] = rh.sum()
            g[2:2 + n] = np.bincount(h, rh, n) + np.bincount(a, ra, n) - 2 * self.ridge * (att - prior)
            g[2 + n:] = -np.bincount(a, rh, n) - np.bincount(h, ra, n) - 2 * self.ridge * (dfn - prior)
            return -(ll - pen), -g

        p0 = np.concatenate([[0.2, 0.25], prior, prior])
        res = minimize(nll, p0, jac=True, method="L-BFGS-B")
        self.intercept, self.home, self.att, self.dfn = unpack(res.x)

        lam = np.exp(self.intercept + self.home + self.att[h] - self.dfn[a])
        mu = np.exp(self.intercept + self.att[a] - self.dfn[h])
        rres = minimize_scalar(lambda r: -np.sum(w * np.log(dc_tau(hg, ag, lam, mu, r))),
                               bounds=(-0.25, 0.25), method="bounded")
        self.rho = float(rres.x)
        self.fitted = True
        return self

    def has(self, team: str) -> bool:
        return team in self.teams

    def rates(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        i, j = self.teams.index(home), self.teams.index(away)
        hm = 0.0 if neutral else self.home
        lam = np.exp(self.intercept + hm + self.att[i] - self.dfn[j])
        mu = np.exp(self.intercept + self.att[j] - self.dfn[i])
        return float(lam), float(mu)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"team": self.teams, "attack": self.att, "defence": self.dfn}) \
            .assign(strength=lambda d: d.attack + d.defence).sort_values("strength", ascending=False)


@dataclass
class Elo:
    k: float = 20.0
    home_adv: float = 65.0
    start: float = 1500.0
    newcomer: float = 1420.0
    ratings: dict = field(default_factory=dict)
    # log-linear link from rating difference to goals: log lam = a_h + b*d, log mu = a_a - b*d
    a_h: float = 0.35
    a_a: float = 0.10
    b: float = 0.55

    def expected(self, rh: float, ra: float) -> float:
        return 1.0 / (1 + 10 ** ((ra - rh - self.home_adv) / 400))

    def fit(self, df: pd.DataFrame, xi: float = 0.0019, initial: dict | None = None) -> "Elo":
        self.ratings = {}
        seen_first = df.season.min() if not df.empty else None
        diffs = np.empty(len(df))
        neutral = df["neutral"].fillna(False).astype(bool).to_numpy() if "neutral" in df else np.zeros(len(df), bool)
        for n, row in enumerate(df.itertuples(index=False)):
            for t in (row.home, row.away):
                if t not in self.ratings:
                    if initial and t in initial:
                        self.ratings[t] = initial[t]
                    else:
                        self.ratings[t] = self.start if row.season == seen_first else self.newcomer
            rh, ra = self.ratings[row.home], self.ratings[row.away]
            hadv = 0.0 if neutral[n] else self.home_adv
            diffs[n] = (rh - ra + hadv) / 400
            e = 1.0 / (1 + 10 ** ((ra - rh - hadv) / 400))
            s = 1.0 if row.hg > row.ag else 0.5 if row.hg == row.ag else 0.0
            gd = abs(row.hg - row.ag)
            mult = 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8)
            delta = self.k * mult * (s - e)
            self.ratings[row.home] = rh + delta
            self.ratings[row.away] = ra - delta
        if len(df) > 50:
            self._fit_link(df, diffs, xi)
        return self

    def _fit_link(self, df, diffs, xi):
        w = time_weights(df.date, df.date.max(), xi)
        hg = df.hg.to_numpy(float); ag = df.ag.to_numpy(float)

        def nll(p):
            ah, aa, b = p
            ll_, lm_ = ah + b * diffs, aa - b * diffs
            return -np.sum(w * (hg * ll_ - np.exp(ll_) + ag * lm_ - np.exp(lm_)))

        self.a_h, self.a_a, self.b = minimize(nll, [self.a_h, self.a_a, self.b], method="Nelder-Mead").x

    def has(self, team: str) -> bool:
        return team in self.ratings

    def rates(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        hadv = 0.0 if neutral else self.home_adv
        d = (self.ratings[home] - self.ratings[away] + hadv) / 400
        ah, aa = ((self.a_h + self.a_a) / 2,) * 2 if neutral else (self.a_h, self.a_a)
        return float(np.exp(ah + self.b * d)), float(np.exp(aa - self.b * d))

    def table(self) -> pd.DataFrame:
        return pd.DataFrame(sorted(self.ratings.items(), key=lambda kv: -kv[1]), columns=["team", "elo"])


@dataclass
class GlobalDixonColes:
    """One Dixon-Coles model across many leagues and the European cups.

    log(goals) = intercept + home + league_attack[L_team] + team_attack[team]
                 - league_defence[L_opp] - team_defence[opp]

    League effects are what let a Portuguese side be compared with an English one: they are
    identified by European matches, while team effects are shrunk toward their league's level.
    """
    xi: float = 0.0019
    ridge_team: float = 4.0
    ridge_league: float = 0.5
    newcomer_prior: float = -0.18
    teams: list = field(default_factory=list)
    leagues: list = field(default_factory=list)
    team_league: dict = field(default_factory=dict)
    att: np.ndarray | None = None
    dfn: np.ndarray | None = None
    latt: np.ndarray | None = None
    ldfn: np.ndarray | None = None
    intercept: float = 0.0
    home: float = 0.25
    rho: float = -0.05
    fitted: bool = False

    LEAGUE_PRIOR = {"other": -0.25}

    def fit(self, df: pd.DataFrame, team_league: dict, ref: pd.Timestamp | None = None,
            newcomers: set | None = None, fit_rho: bool = True) -> "GlobalDixonColes":
        if df.empty:
            return self
        ref = ref or df["date"].max()
        self.teams = sorted(set(df.home) | set(df.away))
        self.team_league = {t: team_league.get(t, "other") for t in self.teams}
        self.leagues = sorted(set(self.team_league.values()))
        ti = {t: i for i, t in enumerate(self.teams)}
        li = {l: i for i, l in enumerate(self.leagues)}
        n, nl = len(self.teams), len(self.leagues)
        h = df.home.map(ti).to_numpy(); a = df.away.map(ti).to_numpy()
        lh = np.array([li[self.team_league[self.teams[i]]] for i in h])
        la = np.array([li[self.team_league[self.teams[i]]] for i in a])
        hg = df.hg.to_numpy(float); ag = df.ag.to_numpy(float)
        neutral = df["neutral"].fillna(False).astype(bool).to_numpy() if "neutral" in df else np.zeros(len(df), bool)
        hm_on = (~neutral).astype(float)
        w = time_weights(df.date, ref, self.xi)
        newcomers = newcomers or set()
        tprior = np.array([self.newcomer_prior if t in newcomers else 0.0 for t in self.teams])
        lprior = np.array([self.LEAGUE_PRIOR.get(l, 0.0) for l in self.leagues])

        def unpack(p):
            return p[0], p[1], p[2:2 + nl], p[2 + nl:2 + 2 * nl], p[2 + 2 * nl:2 + 2 * nl + n], p[2 + 2 * nl + n:]

        def nll(p):
            c, hmv, LA, LD, TA, TD = unpack(p)
            ll_ = c + hmv * hm_on + LA[lh] + TA[h] - LD[la] - TD[a]
            lm_ = c + LA[la] + TA[a] - LD[lh] - TD[h]
            lam, mu = np.exp(ll_), np.exp(lm_)
            ll = np.sum(w * (hg * ll_ - lam + ag * lm_ - mu))
            pen = (self.ridge_team * (np.sum((TA - tprior) ** 2) + np.sum((TD - tprior) ** 2))
                   + self.ridge_league * (np.sum((LA - lprior) ** 2) + np.sum((LD - lprior) ** 2)))
            rh = w * (hg - lam); ra = w * (ag - mu)
            g = np.empty_like(p)
            g[0] = rh.sum() + ra.sum()
            g[1] = (rh * hm_on).sum()
            g[2:2 + nl] = np.bincount(lh, rh, nl) + np.bincount(la, ra, nl) - 2 * self.ridge_league * (LA - lprior)
            g[2 + nl:2 + 2 * nl] = -np.bincount(la, rh, nl) - np.bincount(lh, ra, nl) - 2 * self.ridge_league * (LD - lprior)
            g[2 + 2 * nl:2 + 2 * nl + n] = np.bincount(h, rh, n) + np.bincount(a, ra, n) - 2 * self.ridge_team * (TA - tprior)
            g[2 + 2 * nl + n:] = -np.bincount(a, rh, n) - np.bincount(h, ra, n) - 2 * self.ridge_team * (TD - tprior)
            return -(ll - pen), -g

        p0 = np.concatenate([[0.2, 0.25], lprior, lprior, tprior, tprior])
        res = minimize(nll, p0, jac=True, method="L-BFGS-B", options={"maxiter": 3000})
        self.intercept, self.home, self.latt, self.ldfn, self.att, self.dfn = unpack(res.x)
        lam = np.exp(self.intercept + self.home * hm_on + self.latt[lh] + self.att[h] - self.ldfn[la] - self.dfn[a])
        mu = np.exp(self.intercept + self.latt[la] + self.att[a] - self.ldfn[lh] - self.dfn[h])
        if fit_rho:   # the low-score correction only makes sense for whole-number scores
            rres = minimize_scalar(lambda r: -np.sum(w * np.log(dc_tau(hg, ag, lam, mu, r))),
                                   bounds=(-0.25, 0.25), method="bounded")
            self.rho = float(rres.x)
        self._idx = ti
        self._lidx = li
        self.fitted = True
        return self

    def has(self, team: str) -> bool:
        return team in getattr(self, "_idx", {})

    def strength(self, team: str) -> tuple[float, float]:
        i = self._idx[team]; l = self._lidx[self.team_league[team]]
        return self.latt[l] + self.att[i], self.ldfn[l] + self.dfn[i]

    def rates(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        ah, dh = self.strength(home); aa, da = self.strength(away)
        hm = 0.0 if neutral else self.home
        return float(np.exp(self.intercept + hm + ah - da)), float(np.exp(self.intercept + aa - dh))

    def league_table(self) -> pd.DataFrame:
        return pd.DataFrame({"league": self.leagues, "attack": self.latt, "defence": self.ldfn}) \
            .assign(strength=lambda d: d.attack + d.defence).sort_values("strength", ascending=False)
