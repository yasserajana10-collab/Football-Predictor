"""In-play engine: exact dynamic programme over the remaining minutes.

State = minute, score, red cards, optional live stats (xG or shots / shots on target).
Each minute both teams score with a time-varying, state-dependent Poisson intensity:

  rate = pre-match lambda * time profile g(t) * game-state factor * red-card factor * live-form factor

* g(t): goals become more frequent as the match goes on (~55% after the break) plus stoppage time.
* game state: the trailing side pushes (rate up), the leader sits deeper (rate down), stronger late on.
* red cards: a side down a man scores ~33% less, its opponent ~50% more (per card).
* live form: Gamma-Poisson update of each side's attacking multiplier from live xG vs expected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import markets as mk

# Fitted on 1,383 league matches of 2025-26 (goal + red-card timelines), cross-validated on time halves.
C_PROFILE = 0.56          # g(t) ∝ 1 + C*t/90  -> ~55.5% of goals in the 2nd half
STOPPAGE = 7.3            # expected 2nd-half added time (min): longer since the stricter added-time rules
RED_OWN, RED_OPP = 0.67, 1.50
TRAIL_BOOST, LEAD_DAMP = 0.15, 0.17
PRIOR_STRENGTH = 4.0      # live-form prior worth ~4 goals of xG
XG_PER_SHOT, XG_PER_SOT = 0.035, 0.22  # fallback when only shot counts are known


def _g(t: float) -> float:
    return 1 + C_PROFILE * min(t, 90) / 90


_Z = sum(_g(t + 0.5) for t in range(90)) + STOPPAGE * _g(90)


def exposure(start: float, end: float) -> float:
    """Share of a full match's goal expectation that falls between two minutes (end may exceed 90)."""
    total, t = 0.0, start
    while t < end - 1e-9:
        step = min(1.0, end - t)
        total += _g(t + step / 2) * step
        t += step
    return total / _Z


@dataclass
class LiveState:
    minute: float = 0.0
    home_goals: int = 0
    away_goals: int = 0
    home_reds: int = 0
    away_reds: int = 0
    home_xg: float | None = None
    away_xg: float | None = None
    home_shots: int | None = None
    away_shots: int | None = None
    home_sot: int | None = None
    away_sot: int | None = None
    added_time: float | None = None   # announced 2nd-half stoppage
    events: list = field(default_factory=list)

    def end_minute(self) -> float:
        return 90 + (self.added_time if self.added_time is not None else STOPPAGE)

    def observed_xg(self, side: str) -> float | None:
        xg = getattr(self, f"{side}_xg")
        if xg is not None:
            return xg
        shots, sot = getattr(self, f"{side}_shots"), getattr(self, f"{side}_sot")
        if shots is None and sot is None:
            return None
        sot = sot or 0
        off = max((shots or sot) - sot, 0)
        return off * XG_PER_SHOT + sot * XG_PER_SOT


def form_multiplier(pre_rate: float, observed_xg: float | None, minute: float) -> float:
    if observed_xg is None or minute <= 0:
        return 1.0
    expected = pre_rate * exposure(0, minute)
    return (PRIOR_STRENGTH + observed_xg) / (PRIOR_STRENGTH + expected)


def _state_factor(diff: int, t: float, side: int) -> float:
    """diff = home - away goals; side = +1 home, -1 away."""
    lead = diff * side
    if lead == 0:
        return 1.0
    w = 0.4 + 0.6 * min(t, 90) / 90
    return 1 + TRAIL_BOOST * w if lead < 0 else 1 - LEAD_DAMP * w


def run(lam: float, mu: float, st: LiveState, max_goals: int = mk.MAX_GOALS) -> dict:
    """Return final-score distribution and in-play markets given the current state."""
    fh = form_multiplier(lam, st.observed_xg("home"), st.minute)
    fa = form_multiplier(mu, st.observed_xg("away"), st.minute)
    red_h = RED_OWN ** st.home_reds * RED_OPP ** st.away_reds
    red_a = RED_OWN ** st.away_reds * RED_OPP ** st.home_reds
    base_h, base_a = lam * fh * red_h / _Z, mu * fa * red_a / _Z

    n = max_goals + 1
    p = np.zeros((n, n))
    p[min(st.home_goals, max_goals), min(st.away_goals, max_goals)] = 1.0
    next_home = next_away = 0.0
    no_goal_yet = 1.0
    h0, a0 = st.home_goals, st.away_goals
    gi, gj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    diff = gi - gj

    t, end = st.minute, st.end_minute()
    exp_h = exp_a = 0.0
    while t < end - 1e-9:
        step = min(1.0, end - t)
        g = _g(t + step / 2) * step
        w = 0.4 + 0.6 * min(t, 90) / 90
        sf_h = np.where(diff < 0, 1 + TRAIL_BOOST * w, np.where(diff > 0, 1 - LEAD_DAMP * w, 1.0))
        sf_a = np.where(diff > 0, 1 + TRAIL_BOOST * w, np.where(diff < 0, 1 - LEAD_DAMP * w, 1.0))
        rh = base_h * g * sf_h; ra = base_a * g * sf_a
        exp_h += float((p * rh).sum()); exp_a += float((p * ra).sum())
        ph, pa = 1 - np.exp(-rh), 1 - np.exp(-ra)
        # next-goal tracking from the current score
        cur_ph, cur_pa = ph[min(h0, max_goals), min(a0, max_goals)], pa[min(h0, max_goals), min(a0, max_goals)]
        next_home += no_goal_yet * cur_ph * (1 - cur_pa / 2)
        next_away += no_goal_yet * cur_pa * (1 - cur_ph / 2)
        no_goal_yet *= (1 - cur_ph) * (1 - cur_pa)

        new = p * (1 - ph) * (1 - pa)
        new[1:, :] += (p * ph * (1 - pa))[:-1, :]
        new[:, 1:] += (p * pa * (1 - ph))[:, :-1]
        new[1:, 1:] += (p * ph * pa)[:-1, :-1]
        p = new / new.sum()
        t += step

    res = mk.matrix_markets(p)
    rem = exposure(st.minute, end)
    res.update({
        "minute": st.minute,
        "score": f"{st.home_goals}-{st.away_goals}",
        "remaining_xg": {"home": exp_h, "away": exp_a},
        "remaining_fraction": rem,
        "next_goal": {"home": next_home, "away": next_away, "none": no_goal_yet},
        "goal_next_10": 1 - math.exp(-(base_h + base_a) * _Z * exposure(st.minute, min(st.minute + 10, end))),
        "goal_next_15": 1 - math.exp(-(base_h + base_a) * _Z * exposure(st.minute, min(st.minute + 15, end))),
        "form_multiplier": {"home": fh, "away": fa},
        "matrix": p,
    })
    return res


def simulate_events(lam: float, mu: float, rng: np.random.Generator, red_rate: float = 0.16):
    """Generate a plausible random match (goals and red cards) for demos and testing."""
    st = LiveState()
    xg_h = xg_a = 0.0
    timeline = []
    for minute in range(1, 96):
        if minute > st.end_minute():
            break
        d = st.home_goals - st.away_goals
        g = _g(minute) / _Z
        rh = lam * g * _state_factor(d, minute, 1) * RED_OWN ** st.home_reds * RED_OPP ** st.away_reds
        ra = mu * g * _state_factor(d, minute, -1) * RED_OWN ** st.away_reds * RED_OPP ** st.home_reds
        xg_h += rh * rng.uniform(0.6, 1.4); xg_a += ra * rng.uniform(0.6, 1.4)
        if rng.random() < 1 - math.exp(-rh):
            st.home_goals += 1; timeline.append((minute, "goal", "home"))
        if rng.random() < 1 - math.exp(-ra):
            st.away_goals += 1; timeline.append((minute, "goal", "away"))
        if rng.random() < red_rate / 95:
            side = "home" if rng.random() < 0.5 else "away"
            setattr(st, f"{side}_reds", getattr(st, f"{side}_reds") + 1)
            timeline.append((minute, "red", side))
        timeline.append((minute, "xg", (round(xg_h, 2), round(xg_a, 2))))
    return timeline
