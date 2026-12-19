"""Discipline / officiating / set-piece incidents: VAR, penalties, cards, corners.

The open data feed has no incident data, so each rate starts from a top-5-league prior and
is learned with a Gamma-Poisson (conjugate) update every time you log real match counts
(`football-ai log-events`). Rates are then scaled to the specific match:

* box incidents (penalties, VAR reviews, disallowed goals) scale with expected total goals;
* cards scale with how even the match is (tight games are scrappier);
* corners scale with total attacking pressure.
"""
from __future__ import annotations

import math

# per-match priors (events per 90 minutes, both teams), with prior strength in "matches"
PRIORS = {
    "var_overturn":       (0.28, 40),  # on-field decision changed after an on-field review / VAR intervention
    "var_goal_disallowed": (0.11, 40),
    "var_penalty_awarded": (0.09, 40),
    "var_red_card":        (0.03, 40),
    "penalty":             (0.30, 40),
    "penalty_scored_rate": (0.77, 0),  # conversion probability, not a count
    "red_card":            (0.16, 40),
    "yellow_cards":        (4.1, 40),
    "corners":             (10.0, 40),
}
LEAGUE_AVG_GOALS = 2.85


def default_state() -> dict:
    return {k: {"sum": v * n, "n": n} for k, (v, n) in PRIORS.items() if n > 0}


def learned_rate(state: dict, key: str) -> float:
    s = state.get(key) or {"sum": PRIORS[key][0] * PRIORS[key][1], "n": PRIORS[key][1]}
    return s["sum"] / s["n"]


def log_match(state: dict, counts: dict) -> dict:
    """Conjugate update: add observed counts for one match."""
    for k, v in counts.items():
        if k in state:
            state[k]["sum"] += float(v)
            state[k]["n"] += 1
    return state


def _p_at_least_one(rate: float) -> float:
    return 1 - math.exp(-max(rate, 0.0))


def incident_markets(state: dict, lam: float, mu: float, p_home: float, p_away: float,
                     remaining_fraction: float = 1.0) -> dict:
    total = lam + mu
    box = (total / LEAGUE_AVG_GOALS) ** 0.6
    closeness = 1 - abs(p_home - p_away)          # 1 = coin flip, 0 = mismatch
    card_scale = 0.85 + 0.3 * closeness
    rf = remaining_fraction

    r = {k: learned_rate(state, k) for k in state}
    pen = r["penalty"] * box * rf
    var_any = r["var_overturn"] * box * rf
    home_share = lam / total if total else 0.5

    yellows = r["yellow_cards"] * card_scale * rf
    corners = r["corners"] * (total / LEAGUE_AVG_GOALS) ** 0.35 * rf
    return {
        "var": {
            "any_overturn": _p_at_least_one(var_any),
            "expected_overturns": var_any,
            "goal_disallowed": _p_at_least_one(r["var_goal_disallowed"] * box * rf),
            "penalty_awarded_via_var": _p_at_least_one(r["var_penalty_awarded"] * box * rf),
            "red_card_via_var": _p_at_least_one(r["var_red_card"] * card_scale * rf),
        },
        "penalty": {
            "any": _p_at_least_one(pen),
            "home_awarded": _p_at_least_one(pen * home_share),
            "away_awarded": _p_at_least_one(pen * (1 - home_share)),
            "scored_if_awarded": PRIORS["penalty_scored_rate"][0],
        },
        "cards": {
            "red_any": _p_at_least_one(r["red_card"] * card_scale * rf),
            "expected_yellows": yellows,
            "yellows_over_3.5": _poisson_over(yellows, 3),
            "yellows_over_4.5": _poisson_over(yellows, 4),
        },
        "corners": {
            "expected": corners,
            "expected_home": corners * (0.35 + 0.3 * home_share),
            "over_8.5": _poisson_over(corners, 8, dispersion=1.3),
            "over_9.5": _poisson_over(corners, 9, dispersion=1.3),
            "over_10.5": _poisson_over(corners, 10, dispersion=1.3),
        },
    }


def _poisson_over(rate: float, k: int, dispersion: float = 1.0) -> float:
    """P(X > k). With dispersion > 1 uses a negative binomial (corners are overdispersed)."""
    if rate <= 0:
        return 0.0
    if dispersion <= 1.0:
        from scipy.stats import poisson
        return float(poisson.sf(k, rate))
    from scipy.stats import nbinom
    n = rate / (dispersion - 1)
    return float(nbinom.sf(k, n, n / (n + rate)))
