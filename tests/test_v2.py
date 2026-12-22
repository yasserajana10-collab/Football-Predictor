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


# ----------------------------------------------------------------------------- v3
def test_pick_score_follows_the_favourite():
    strong = mk.score_matrix(2.2, 0.7, -0.05)
    s, p = mk.pick_score(strong)
    a, b = map(int, s.split("-"))
    assert a > b and 0 < p < 0.2
    even = mk.score_matrix(1.2, 1.15, -0.05)          # coin-flip game: the draw cell is allowed
    assert mk.pick_score(even)[0] == mk.top_scores(even, 1)[0][0]


def test_pick_score_is_in_matrix_markets():
    out = mk.all_markets(1.8, 0.9, -0.05)
    assert out["pick_score"][0] in dict(out["exact_scores"])


def test_botola_event_parsing():
    from football_ai import botola
    ev = {"idEvent": "1", "dateEvent": "2026-12-20", "strTime": "16:00:00", "strTimestamp": "2026-12-20T16:00:00",
          "strHomeTeam": "Wydad AC", "strAwayTeam": "Raja CA", "intHomeScore": "2", "intAwayScore": "1",
          "strStatus": "FT", "idHomeTeam": "10", "idAwayTeam": "11"}
    m = botola.to_match(ev)
    assert (m.state, m.home_goals, m.away_goals, m.league) == ("post", 2, 1, "mar.1")
    assert m.home_id == "tsdb:10" and m.id == "tsdb:1"
    assert botola.to_match({**ev, "strStatus": "NS", "intHomeScore": None, "intAwayScore": None}).state == "pre"
    live = botola.to_match({**ev, "strStatus": "HT"})
    assert live.state == "in" and live.minute == 45
    assert botola.season_of(pd.Timestamp("2026-12-20").date()) == "2026-2027"


def test_team_rows_table_and_form(tmp_path):
    b = Brain(state_path=tmp_path / "brain.json", quiet=True)
    rows = [("A", "B", 2, 0), ("B", "C", 1, 1), ("C", "A", 0, 3), ("A", "C", 1, 0), ("B", "A", 2, 2)]
    b.matches = pd.DataFrame([{"league": "x.1", "season": "2026-27", "date": pd.Timestamp("2026-08-01") + pd.Timedelta(days=i),
                               "home": h, "away": a, "hg": hg, "ag": ag, "neutral": False}
                              for i, (h, a, hg, ag) in enumerate(rows)])
    b.stats = pd.DataFrame()
    from football_ai import teamstats
    t = teamstats.team_rows(b, "x.1")
    top = t[0]
    assert top["team"] == "A" and top["pts"] == 10 and top["form"] == "WWWD"
    assert top["clean_sheets"] == pytest.approx(0.75)
    assert [r["pos"] for r in t] == [1, 2, 3]


def test_botola_history_respects_rate_limit(tmp_path, monkeypatch):
    from football_ai import botola
    monkeypatch.setattr(botola, "RAW", tmp_path)
    monkeypatch.setattr(botola, "_limited", [True])         # API already said 429 in this run
    cur = botola.season_of(pd.Timestamp.now().date())
    (tmp_path / "2020-2021").mkdir()
    logs = []
    assert botola.history(seasons=("2020-2021", cur), log=logs.append) == []   # no crash, no calls
    assert any("rate limit" in m for m in logs)


def test_autopilot_only_runs_in_the_game_window():
    from datetime import datetime, timedelta, timezone
    from football_ai.board import next_delay
    from football_ai.gate import is_open
    now = datetime(2026, 12, 19, 12, tzinfo=timezone.utc)
    at = lambda h: {"kickoff": (now + timedelta(hours=h)).isoformat()}
    assert next_delay({"live": [{}], "upcoming": []}, now) == 300
    assert next_delay({"live": [], "upcoming": [at(1.2)]}, now) == 300         # 72 min before kick-off: on
    assert next_delay({"live": [], "upcoming": [at(1.3)]}, now) == 0           # 78 min: still asleep
    assert next_delay({"live": [], "upcoming": [at(30)], "finished": []}, now) == 0
    assert next_delay({"live": [], "upcoming": [], "finished": [at(-2)]}, now) == 300   # result still settling
    assert next_delay({"live": [], "upcoming": [], "finished": [at(-3)]}, now) == 0
    ev = lambda h, st: [(now + timedelta(hours=h), st)]
    assert is_open(ev(1.2, "pre"), now) and not is_open(ev(1.3, "pre"), now)
    assert is_open(ev(-1, "in"), now) and is_open(ev(-2, "post"), now) and not is_open(ev(-3, "post"), now)
    assert not is_open([], now)


def test_bold_call_only_against_the_table():
    from football_ai.brain import Brain
    b = Brain.__new__(Brain)
    rows = {"A": {"team": "A", "league": "x", "p": 10, "ppg": 1.0}, "B": {"team": "B", "league": "x", "p": 10, "ppg": 2.0}}
    import football_ai.teamstats as ts
    orig = ts.team_summary
    ts.team_summary = lambda brain, t: rows[t]
    try:
        bold = b.bold_call("A", "B", {"home": 0.45, "draw": 0.27, "away": 0.28})
        assert bold and bold["team"] == "A" and abs(bold["gap"] - 1.0) < 1e-9
        assert b.bold_call("A", "B", {"home": 0.25, "draw": 0.27, "away": 0.48}) is None  # backs the table
        assert b.bold_call("A", "B", {"home": 0.3, "draw": 0.4, "away": 0.3}) is None     # draw pick
    finally:
        ts.team_summary = orig


def test_same_match_logged_once_and_graded_once():
    from football_ai.brain import Brain, BrainState
    b = Brain.__new__(Brain)
    b.state = BrainState()
    snap = lambda d: {"id": f"{d}|A|B", "date": d, "home": "A", "away": "B", "league": "es.1", "graded": False}
    assert b.log_prediction(snap("2026-12-19"))
    assert not b.log_prediction(snap("2026-12-20"))     # same match, the other source's date
    assert b.log_prediction(snap("2027-04-02"))          # the return fixture months later is a new match
    assert len(b.state.predictions) == 2


def test_banker_is_the_most_informative_market_above_80():
    m = mk.score_matrix(2.6, 0.5, 0.0)                    # a big favourite
    pr = mk.banker_probs(m)
    b = mk.banker(m)
    assert b["meets"] and b["p"] >= 0.80
    assert b["p"] == min(p for p in pr.values() if p >= 0.80)   # lowest probability that still clears the bar
    even = mk.banker(mk.score_matrix(1.3, 1.2, -0.05))    # a coin-flip game: no 1X2 pick reaches 80%, a safer market does
    assert even["meets"] and even["key"] in ("o15", "u35", "u45", "home_scores", "away_scores", "1x", "x2")
    assert mk.banker_hit("1x", 1, 1) and not mk.banker_hit("1x", 0, 1) and mk.banker_hit("u45", 2, 2)


def test_banker_below_bar_is_flagged_not_hidden():
    m = np.zeros((7, 7)); m[1, 1] = 0.5; m[0, 0] = 0.25; m[2, 3] = 0.25   # nothing is 80% safe except trivial ones
    b = mk.banker(m, minimum=1.01)
    assert not b["meets"] and b["key"] in mk.BANKERS


def test_safe_slip_keeps_the_whole_slip_above_80():
    from football_ai.board import safe_slip
    items = [{"p": p} for p in (0.97, 0.96, 0.95, 0.94, 0.90, 0.85)]
    legs = safe_slip(items)
    assert np.prod([l["p"] for l in legs]) >= 0.80
    assert [l["p"] for l in legs] == [0.97, 0.96, 0.95, 0.94]     # the 5th (0.90) would drop it to 0.78
    assert safe_slip([{"p": 0.7}]) == []                           # nothing honest to offer


def test_risky_slip_puts_bold_calls_first_and_ends_with_an_exact_score():
    from football_ai.board import risky_slip, mixed_slip, fair_odds
    wins = [{"id": i, "p": 0.9 - i / 20} for i in range(6)] + [{"id": 9, "p": 0.4, "bold": True}]
    exacts = [{"id": i, "p": 0.1 + i / 100} for i in (0, 1, 2, 3, 9)]
    legs = risky_slip(wins, exacts)
    assert legs[0]["id"] == 9 and len(legs) == 5
    assert len({l["id"] for l in legs}) == 5                 # the exact score comes from a different game
    assert [l["p"] for l in mixed_slip([{"p": p} for p in (.5, .9, .6, .7, .8, .55)])] == [.9, .8, .7, .6, .55]
    assert fair_odds(0.5) == "2.00" and fair_odds(0.01) == "100"


def test_market_score_is_only_a_comparison():
    assert mk.market_score(None) is None and mk.market_score({"home": 0.5}) is None
    s = mk.market_score({"home": 0.62, "draw": 0.22, "away": 0.16}, -0.05)
    a, b = map(int, s.split("-"))
    assert a > b                                            # a heavy favourite is priced to win


def test_african_cups_are_cross_league_competitions():
    from football_ai import feeds
    from football_ai.brain import EUROPE
    from football_ai.gate import CODES
    assert feeds.ESPN_CODES["cafcl"] == "caf.champions" and feeds.ESPN_CODES["cafcc"] == "caf.confed"
    assert set(feeds.AFRICA) <= set(EUROPE)               # same logic as the European cups
    assert "caf.champions" in CODES and "caf.confed" in CODES


def test_player_table_scorers_and_cards():
    from football_ai import playerdata as pdm
    mk_ = lambda n, pos, apps, goals, sot, yel, inj=False: {"id": n, "name": n, "pos": pos, "apps": apps, "subs": 0, "goals": goals,
                                                         "shots": sot * 2, "sot": sot, "yellow": yel, "red": 0, "injured": inj}
    roster = [mk_("Striker", "F", 15, 10, 30, 1), mk_("Mid", "M", 15, 2, 8, 4), mk_("Back", "D", 15, 0, 2, 6),
              mk_("Keeper", "G", 15, 0, 0, 0), mk_("Hurt", "F", 15, 8, 25, 0, inj=True)]
    t = {r["name"]: r for r in pdm.player_table(roster, 2.0, 1.0)}
    assert t["Striker"]["anytime"] > t["Mid"]["anytime"] > t["Back"]["anytime"] > t["Keeper"]["anytime"]
    assert t["Hurt"]["anytime"] == 0.0 and t["Hurt"]["availability"] == 0.0
    assert t["Back"]["yellow"] > t["Striker"]["yellow"] > t["Keeper"]["yellow"]
    lam = sum(-__import__("math").log(1 - r["anytime"]) for r in t.values())
    assert abs(lam - 2.0 * 0.97) < 1e-6                 # the players share exactly the team's expected goals
    assert pdm.player_table([], 2.0, 1.0) == []
    assert pdm.same_player("Bukayo Saka", "B. Saka") and not pdm.same_player("Bukayo Saka", "Martin Odegaard")


def _roster():
    mk_ = lambda n, pos, apps, goals, sot, yel: {"id": n, "name": n, "pos": pos, "apps": apps, "subs": 0, "goals": goals,
                                                "shots": sot * 2, "sot": sot, "yellow": yel, "red": 0, "injured": False}
    return [mk_("Striker", "F", 15, 10, 30, 1), mk_("Rested", "F", 15, 9, 28, 2), mk_("Mid", "M", 15, 2, 8, 9),
            mk_("Back", "D", 15, 0, 2, 6), mk_("Keeper", "G", 15, 0, 0, 0)]


def test_confirmed_lineup_decides_who_can_score():
    from football_ai import playerdata as pdm
    lineup = {"xi": ["Striker", "Mid", "Back", "Keeper", "New"], "bench": ["Rested"],
              "players": [{"id": "New", "name": "New Signing", "pos": "F", "starter": True}]}
    before = {r["name"]: r for r in pdm.player_table(_roster(), 2.0, 1.0)}
    after = {r["name"]: r for r in pdm.player_table(_roster(), 2.0, 1.0, lineup)}
    assert after["Rested"]["availability"] == pdm.BENCH and after["Rested"]["anytime"] < before["Rested"]["anytime"]
    assert after["Striker"]["starting"] and not after["Rested"]["starting"] and before["Striker"]["starting"] is None
    assert after["New Signing"]["anytime"] > 0                  # a starter missing from the season roster still counts
    lam = sum(-__import__("math").log(1 - r["anytime"]) for r in after.values())
    assert abs(lam - 2.0 * 0.97) < 1e-6


def test_card_rates_are_shrunk_hard_after_the_overconfidence_study():
    from football_ai import playerdata as pdm
    t = {r["name"]: r for r in pdm.player_table(_roster(), 2.0, 1.0)}
    # 9 yellows in 15 games is 60% raw; the backtest showed such players get booked ~21% of the time
    assert 0.15 < t["Mid"]["yellow"] < 0.30


def test_parse_lineup_waits_for_starters():
    from football_ai import playerdata as pdm
    assert pdm.parse_lineup({"rosters": [{"homeAway": "home", "roster": []}]}) == {}
    raw = {"rosters": [{"homeAway": s, "roster": [{"athlete": {"id": f"{s}{i}", "displayName": f"P{i}"}, "starter": i < 11,
                                                   "position": {"abbreviation": "F"}} for i in range(18)]} for s in ("home", "away")]}
    lu = pdm.parse_lineup(raw)
    assert len(lu["home"]["xi"]) == 11 and len(lu["away"]["bench"]) == 7


def test_ungraded_prediction_is_refreshed_until_kickoff():
    b = Brain.__new__(Brain)
    b.state = BrainState()
    snap = lambda made, banker=None: {"home": "A", "away": "B", "date": "2026-12-20", "made_at": made, "graded": False,
                                      "p": {"home": .5, "draw": .3, "away": .2}, **({"banker": banker} if banker else {})}
    assert b.log_prediction(snap("2026-12-19T10:00"))
    assert not b.log_prediction(snap("2026-12-20T13:00", {"key": "u35", "p": .81, "meets": True}))   # fixture list: no rewrite
    assert "banker" not in b.state.predictions[0]
    assert not b.log_prediction(snap("2026-12-20T14:00", {"key": "o15", "p": .82, "meets": True}), refresh=True)
    (p,) = b.state.predictions
    assert p["banker"]["key"] == "o15" and p["made_at"] == "2026-12-20T14:00" and p["first_made_at"] == "2026-12-19T10:00"
    p["graded"] = True
    b.log_prediction(snap("2026-12-20T16:00"), refresh=True)
    assert b.state.predictions[0]["made_at"] == "2026-12-20T14:00"   # graded games are never rewritten


def test_every_game_gets_a_call_even_old_logs():
    b = Brain.__new__(Brain)
    b.state = BrainState()
    c = b.call_of({"lam": 1.9, "mu": 0.8, "rho": -0.05})
    assert c["rebuilt"] and c["p"] >= 0.80
    m = mk.score_matrix(1.9, 0.8, -0.05)
    assert abs(mk.call_prob(m, c["key"]) - c["p"]) < 1e-9
    assert b.call_of({"banker": {"key": "u35", "p": .8, "meets": True}})["key"] == "u35" and b.call_of(None) is None


def test_live_call_tracks_the_pre_match_call():
    from football_ai import board as bd
    b = Brain.__new__(Brain)
    b.state = BrainState()
    already = np.zeros((11, 11)); already[2, 1] = 1.0            # 2-1 with the game nearly over
    c = bd.live_call(b, {"banker": {"key": "o15", "p": .81, "meets": True}}, already, "A", "B")
    assert c["pre"] and c["now"] >= 0.995
    fresh = bd.live_call(b, None, mk.score_matrix(1.5, 1.1, -0.05), "A", "B")
    assert not fresh["pre"] and fresh["label"]


def _day(n, lam=1.5, mu=1.1):
    return [{"id": str(i), "home": f"H{i}", "away": f"A{i}", "kickoff": f"2026-12-2{i % 3}T1{i}:00:00+00:00",
             "league_name": "x", "legs": mk.slip_candidates(mk.score_matrix(lam + i * .05, mu, -0.05), f"H{i}", f"A{i}", pairs=n <= 2)}
            for i in range(n)]


@pytest.mark.parametrize("n", [1, 2, 4, 9])
def test_safe_slip_always_pays_5_5(n):
    import math
    from football_ai import board as bd
    legs = bd.odds_slip(_day(n))
    p = math.prod(l["p"] for l in legs)
    assert legs and 1 / p >= bd.SAFE_ODDS - 1e-9
    if n > bd.SAFE_MAX_LEGS:
        assert len(legs) == bd.SAFE_MAX_LEGS                        # big days: as many (safer) legs as allowed
    assert len({l["id"] for l in legs}) == len(legs)                # one leg per game


def test_leg_grading_for_pairs_and_exact_scores():
    assert mk.leg_hit("pair:home_win+o15", 2, 0) and not mk.leg_hit("pair:home_win+o15", 1, 0)
    assert mk.leg_hit("exact:2-1", 2, 1) and not mk.leg_hit("exact:2-1", 1, 2) and mk.leg_hit("u35", 1, 1)


def test_goal_factor_follows_the_season_and_never_looks_ahead():
    b = Brain.__new__(Brain)
    b.state = BrainState()
    b.state.goal_history = [["2026-09-01", 2, 1, 1.5, 0.8]] * 300
    gh, ga = b.goal_factor()
    assert 1.05 < gh < 1.25 and 1.0 < ga < 1.25                  # scoring above expectation -> scale up, shrunk
    assert b.goal_factor("2026-08-01") == (1.0, 1.0)              # nothing before that date
    b.state.goal_history = [["2026-09-01", 3, 2, 1.5, 1.0], ["2026-09-01", 0, 0, 1.5, 1.0]] * 200
    assert abs(b.goal_factor()[0] - 1.0) < 1e-9 and abs(b.goal_factor()[1] - 1.0) < 1e-9


def test_safe_slip_is_logged_frozen_at_kickoff_and_graded():
    from football_ai import board as bd
    b = Brain.__new__(Brain)
    b.state = BrainState()
    leg = {"id": "1", "home": "A", "away": "B", "kickoff": "2026-12-21T20:00:00+00:00", "key": "o15", "label": "Over 1.5 goals", "p": .4}
    bd.log_safe_slips(b, [{"day": "2026-12-21", "safe": [leg]}], [], now="2026-12-21T18:00:00+00:00")
    bd.log_safe_slips(b, [{"day": "2026-12-21", "safe": [{**leg, "key": "u35"}]}], [], now="2026-12-21T20:30:00+00:00")
    assert b.state.slips["2026-12-21"]["legs"][0]["key"] == "o15"   # frozen once its game started
    bd.log_safe_slips(b, [], [{"id": "1", "score": [2, 1]}], now="2026-12-21T23:00:00+00:00")
    assert b.state.slips["2026-12-21"]["landed"]


def test_late_logs_never_count_as_live_calls():
    b = Brain.__new__(Brain)
    b.state = BrainState()
    b.fixtures = [SimpleNamespace(league="es.1", date="2020-01-01", home="A", away="B")]
    b.leagues = ["es.1"]
    b._snapshot = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a past fixture must not be logged"))
    assert b.log_upcoming() == []


def test_late_flag_from_log_time():
    from football_ai.brain import is_late
    assert is_late({"date": "2026-10-10", "made_at": "2026-12-19T15:00:00"})
    assert not is_late({"date": "2026-12-19", "first_made_at": "2026-12-19T15:28:24", "made_at": "2026-12-21T22:03:27"})
    assert not is_late({"date": "2026-12-20", "made_at": "2026-12-21T01:00:00"})     # time zones: a day of slack


def test_botola_calibration_learns_its_own_goal_and_draw_level():
    from football_ai import brain as B
    b = Brain.__new__(Brain)
    b.state = BrainState()
    # a league that scores less than the shared model expects and draws a lot
    b.state.league_history = {"mar.1": [["2026-10-01", 1, 1, 1.4, 1.1, -0.05], ["2026-10-01", 0, 0, 1.4, 1.1, -0.05],
                                        ["2026-10-01", 1, 0, 1.4, 1.1, -0.05]] * 40}
    fh, fa, shift = b.league_cal("mar.1", "2026-12-01")
    assert fh < 1 and fa < 1 and shift < 0                      # fewer goals, more draws (negative rho = more draws)
    assert b.league_cal("mar.1", "2026-09-01") == (1.0, 1.0, 0.0)   # never uses games after the date
    assert b.league_cal("en.1") == (1.0, 1.0, 0.0)               # the big leagues keep their own correction
    assert B.LEAGUE_CAL["mar.1"]["k0"] > 0
