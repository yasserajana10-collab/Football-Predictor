import math

import numpy as np
import pandas as pd
import pytest

from football_ai import events as ev
from football_ai import live as lv
from football_ai import markets as mk
from football_ai import players as pl
from football_ai.brain import BrainState, Hyper, rps
from football_ai.models import DixonColes, Elo


# ---------------------------------------------------------------- markets
@pytest.mark.parametrize("lam,mu,rho", [(1.5, 1.1, -0.05), (0.6, 2.4, 0.0), (2.8, 0.4, -0.1)])
def test_markets_are_coherent(lam, mu, rho):
    m = mk.all_markets(lam, mu, rho)
    r = m["result"]
    assert sum(r.values()) == pytest.approx(1, abs=1e-9)
    assert m["matrix"].sum() == pytest.approx(1)
    for v in m["over_under"].values():
        assert v["over"] + v["under"] == pytest.approx(1)
    assert sum(m["ht_ft"].values()) == pytest.approx(1, abs=1e-6)
    assert sum(m["half_time"].values()) == pytest.approx(1, abs=1e-9)
    assert m["first_goal"]["none"] == pytest.approx(m["matrix"][0, 0])
    assert sum(m["first_goal"].values()) == pytest.approx(1)
    assert m["asian_handicap"]["-0.5"]["home"] == pytest.approx(r["home"])
    assert m["double_chance"]["1X"] == pytest.approx(r["home"] + r["draw"])
    # stronger side should be favoured
    assert (r["home"] > r["away"]) == (lam > mu)


def test_rho_moves_draws():
    more = mk.outcome_probs(mk.score_matrix(1.3, 1.1, -0.15))["draw"]
    less = mk.outcome_probs(mk.score_matrix(1.3, 1.1, 0.10))["draw"]
    assert more > less


# ---------------------------------------------------------------- live engine
def test_live_kickoff_matches_prematch():
    pre = mk.outcome_probs(mk.score_matrix(1.6, 1.0))
    live = lv.run(1.6, 1.0, lv.LiveState())["result"]
    for k in pre:
        assert live[k] == pytest.approx(pre[k], abs=0.04)


def test_live_final_whistle_locks_score():
    st = lv.LiveState(minute=99, home_goals=2, away_goals=1, added_time=5)
    out = lv.run(1.4, 1.2, st)
    assert out["result"]["home"] == pytest.approx(1, abs=1e-6)
    assert out["exact_scores"][0][0] == "2-1"


def test_red_card_and_xg_move_probabilities_the_right_way():
    base = lv.run(1.4, 1.2, lv.LiveState(minute=30))["result"]["home"]
    red = lv.run(1.4, 1.2, lv.LiveState(minute=30, home_reds=1))["result"]["home"]
    dominant = lv.run(1.4, 1.2, lv.LiveState(minute=30, home_xg=1.5, away_xg=0.1))["result"]["home"]
    assert red < base < dominant


def test_goal_increases_win_probability_and_time_decay():
    early = lv.run(1.3, 1.3, lv.LiveState(minute=20, home_goals=1))["result"]["home"]
    late = lv.run(1.3, 1.3, lv.LiveState(minute=85, home_goals=1))["result"]["home"]
    assert 0.5 < early < late


def test_exposure_sums_to_one():
    assert lv.exposure(0, 90 + lv.STOPPAGE) == pytest.approx(1)
    assert lv.exposure(45, 95) > 0.5  # more goals after the break


# ---------------------------------------------------------------- models
def _synthetic(n_rounds=6, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(10)]
    att = np.linspace(0.4, -0.4, 10); dfn = np.linspace(0.3, -0.3, 10)
    rows, d = [], pd.Timestamp("2024-08-01")
    for r in range(n_rounds):
        for i, h in enumerate(teams):
            for j, a in enumerate(teams):
                if i == j:
                    continue
                lam = math.exp(0.15 + 0.25 + att[i] - dfn[j]); mu = math.exp(0.15 + att[j] - dfn[i])
                rows.append(dict(league="x", season="2024-25", date=d, home=h, away=a,
                                 hg=rng.poisson(lam), ag=rng.poisson(mu)))
        d += pd.Timedelta(days=30)
    return pd.DataFrame(rows), att


def test_dixon_coles_recovers_ordering():
    df, att = _synthetic()
    dc = DixonColes(xi=0.0, ridge=0.5).fit(df)
    est = np.array([dc.att[dc.teams.index(f"T{i}")] for i in range(10)])
    assert np.corrcoef(est, att)[0, 1] > 0.9
    assert 0.1 < dc.home < 0.4
    lam, mu = dc.rates("T0", "T9")
    assert lam > mu


def test_elo_ranks_best_team_first():
    df, _ = _synthetic()
    elo = Elo().fit(df)
    assert elo.table().iloc[0].team in ("T0", "T1")


# ---------------------------------------------------------------- learning
def test_hedge_shifts_trust_toward_better_expert():
    st = BrainState(hyper=Hyper(hedge_eta=0.3))
    assert st.weight_dc() == pytest.approx(0.5)
    st.expert_loss = {"dc": 10.0, "elo": 12.0}
    assert st.weight_dc() > 0.6


def test_rps_rewards_near_misses():
    p_close = {"home": 0.2, "draw": 0.6, "away": 0.2}
    p_far = {"home": 0.2, "draw": 0.2, "away": 0.6}
    assert rps(p_close, "home") < rps(p_far, "home")


def test_incident_rates_learn():
    st = ev.default_state()
    before = ev.learned_rate(st, "penalty")
    for _ in range(20):
        ev.log_match(st, {"penalty": 1})
    assert ev.learned_rate(st, "penalty") > before


def test_incident_markets_scale_with_time_left():
    st = ev.default_state()
    full = ev.incident_markets(st, 1.5, 1.2, 0.45, 0.3, 1.0)
    late = ev.incident_markets(st, 1.5, 1.2, 0.45, 0.3, 0.1)
    assert late["var"]["any_overturn"] < full["var"]["any_overturn"]
    assert 0 < full["corners"]["over_9.5"] < 1


def test_scorers_from_squad_file():
    squads = {"A": [{"name": "Nine", "pos": "FW", "xg90": 0.6, "minutes": 90},
                    {"name": "Back", "pos": "DF", "xg90": 0.05, "minutes": 90}]}
    out = pl.scorer_markets("A", 1.6, 1.0, squads)
    assert out[0]["name"] == "Nine" and not out[0]["estimated"]
    assert 0.3 < out[0]["anytime"] < 0.6
    generic = pl.scorer_markets("B", 1.6, 1.0, squads)
    assert generic[0]["estimated"]
