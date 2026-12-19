"""Brain v2: odds, the cross-league model, scoped Hedge trust and stable team identities."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from football_ai import markets as mk
from football_ai.brain import Brain, BrainState
from football_ai.feeds import parse_odds
from football_ai.models import GlobalDixonColes


def test_parse_odds_removes_margin():
    raw = [{"provider": {"name": "Book"}, "moneyline": {
        "home": {"close": {"odds": "-150"}}, "draw": {"close": {"odds": "+280"}}, "away": {"close": {"odds": "+400"}}},
        "overUnder": 2.5, "total": {"over": {"close": {"odds": "-120"}}, "under": {"close": {"odds": "+100"}}}}]
    o = parse_odds(raw)
    assert o["home"] + o["draw"] + o["away"] == pytest.approx(1.0)
    assert o["home"] > o["away"] and o["margin"] > 0
    assert o["total"] == 2.5 and 0.5 < o["over"] < 0.6
    assert parse_odds([{"moneyline": {}}]) is None and parse_odds(None) is None


@pytest.mark.parametrize("lam,mu", [(1.6, 0.9), (1.1, 1.3), (2.4, 0.7)])
def test_rates_from_odds_round_trip(lam, mu):
    mat = mk.score_matrix(lam, mu, 0.0)
    p = mk.outcome_probs(mat)
    tot = np.add.outer(np.arange(mat.shape[0]), np.arange(mat.shape[0]))
    odds = {**p, "total": 2.5, "over": float(mat[tot >= 3].sum())}
    l2, m2 = mk.rates_from_odds(odds)
    assert l2 == pytest.approx(lam, abs=0.05) and m2 == pytest.approx(mu, abs=0.05)


def test_global_model_learns_league_strength_from_cup_games():
    """Two leagues of equal-looking teams; cup games show league A is stronger."""
    rng = np.random.default_rng(1)
    teams = {f"A{i}": "la" for i in range(6)} | {f"B{i}": "lb" for i in range(6)}
    strength = {t: (0.35 if lg == "la" else -0.35) for t, lg in teams.items()}
    rows, d = [], pd.Timestamp("2025-08-01")
    for k in range(900):
        if k % 3 == 0:   # cup game across leagues
            h, a = rng.choice([t for t in teams if teams[t] == "la"]), rng.choice([t for t in teams if teams[t] == "lb"])
            if rng.random() < 0.5:
                h, a = a, h
            lg = "cup"
        else:
            pool = [t for t in teams if teams[t] == ("la" if k % 2 else "lb")]
            h, a = rng.choice(pool, 2, replace=False); lg = teams[h]
        lam, mu = np.exp(0.2 + strength[h] - strength[a]), np.exp(strength[a] - strength[h])
        rows.append({"league": lg, "date": d + pd.Timedelta(days=k // 6), "home": h, "away": a,
                     "hg": rng.poisson(lam), "ag": rng.poisson(mu), "neutral": False})
    g = GlobalDixonColes(xi=0.0).fit(pd.DataFrame(rows), teams)
    l_ab, m_ab = g.rates("A0", "B0", neutral=True)
    assert l_ab > 1.4 * m_ab
    tbl = g.league_table().set_index("league")
    assert tbl.loc["la", "attack"] > tbl.loc["lb", "attack"]


def test_hedge_trust_is_scoped():
    st = BrainState()
    st.expert_loss_eur.update({"gdc": 0.0, "gelo": 10.0})
    assert st.weights(("gdc", "gelo"), "eur")["gdc"] > 0.9
    assert st.weights(("gdc", "gelo"), "dom")["gdc"] == pytest.approx(0.5)


def test_seed_hedge_reproduces_weights(tmp_path):
    b = Brain(state_path=tmp_path / "brain.json", quiet=True)
    b.seed_hedge({"dc": 0.1, "elo": 0.2, "gdc": 0.3, "gelo": 0.4})
    w = b.state.weights(("dc", "elo", "gdc", "gelo"))
    assert w["gelo"] == pytest.approx(0.4, abs=1e-6) and w["dc"] == pytest.approx(0.1, abs=1e-6)
    b.seed_hedge({"gdc": 0.75, "gelo": 0.25}, "eur")
    assert b.state.weights(("gdc", "gelo"), "eur")["gdc"] == pytest.approx(0.75, abs=1e-6)
    assert b.state.weights(("dc", "elo", "gdc", "gelo"))["gelo"] == pytest.approx(0.4, abs=1e-6)


def test_regularised_blend_weights_shrink_toward_equal():
    rng = np.random.default_rng(0)
    recs = []
    for _ in range(300):
        lam, mu = rng.uniform(0.8, 2.0), rng.uniform(0.6, 1.6)
        hg, ag = rng.poisson(lam), rng.poisson(mu)
        recs.append({"ex": {"good": (lam, mu), "noisy": (lam * rng.lognormal(0, .3), mu * rng.lognormal(0, .3))},
                     "rho": 0.0, "hg": hg, "ag": ag})
    free = Brain._opt_weights(recs, ["good", "noisy"], shrink=0.0)
    reg = Brain._opt_weights(recs, ["good", "noisy"], shrink=0.05)
    assert free["good"] > 0.5 and abs(reg["good"] - 0.5) < abs(free["good"] - 0.5)


def test_canon_remembers_feed_ids():
    from football_ai.world import canon
    brain = SimpleNamespace(state=SimpleNamespace(team_map={}))
    m = SimpleNamespace(home="Kairat Almaty", away="Real Madrid", home_id="111", away_id="86")
    brain.state.team_map["86"] = "Real Madrid CF"
    assert canon(brain, m, "away", "ucl") == "Real Madrid CF"     # same club as in La Liga
    assert canon(brain, m, "home", "ucl") == "Kairat Almaty"      # cup-only club keeps the feed name
    assert brain.state.team_map["111"] == "Kairat Almaty"
