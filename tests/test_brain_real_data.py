"""Integration tests on the cached real data (skipped when it has not been downloaded)."""
from pathlib import Path

import pytest

from football_ai.brain import Brain
from football_ai import live as lv

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
pytestmark = pytest.mark.skipif(not RAW.exists(), reason="run `python -m football_ai learn` first")


@pytest.fixture(scope="module")
def brain(tmp_path_factory):
    b = Brain(leagues=["en.1"], state_path=tmp_path_factory.mktemp("s") / "brain.json", quiet=True)
    b.load_data(refresh=False)
    b.fit(force=True)
    return b


def test_predict_full_market_set(brain):
    p = brain.predict("arsenal", "man city")
    for key in ("result", "exact_scores", "over_under", "btts", "first_goal", "ht_ft", "incidents", "scorers"):
        assert key in p
    assert sum(p["result"].values()) == pytest.approx(1)


def test_live_prediction(brain):
    p = brain.live("liverpool", "everton", lv.LiveState(minute=70, home_goals=1))
    assert p["result"]["home"] > 0.6


def test_replay_learns_and_restores_state(brain):
    before = dict(brain.state.expert_loss)
    weeks = brain.replay("2025-08-15", 4)
    assert weeks and sum(w["n"] for w in weeks) > 20
    assert brain.state.expert_loss == before          # scratch state only
    assert brain.last_replay_state.expert_loss != {"dc": 0.0, "elo": 0.0}


def test_model_beats_baseline_out_of_sample(brain):
    r = brain.backtest(step_days=35)
    assert r["blend"]["rps"] < r["base"]["rps"]


def test_feed_names_map_to_the_right_clubs(tmp_path):
    b = Brain(leagues=["es.1", "de.1", "en.1"], state_path=tmp_path / "b.json", quiet=True)
    b.load_data(refresh=False)
    assert b.resolve_feed("Deportivo") != "Deportivo Alavés"
    assert b.resolve_feed("Alavés") == "Deportivo Alavés"
    assert b.resolve_feed("Bayern Munich") == "FC Bayern München"
    assert b.resolve_feed("Atlético Madrid") == "Club Atlético de Madrid"
    assert "Manchester" not in b.resolve_feed("Coventry City")
