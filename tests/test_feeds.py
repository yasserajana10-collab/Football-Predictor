from football_ai.feeds import parse_event

EVENT = {
    "id": "999", "date": "2026-12-19T15:00Z",
    "competitions": [{
        "competitors": [
            {"id": "1", "homeAway": "home", "score": "2", "team": {"id": "1", "displayName": "Arsenal"},
             "statistics": [{"name": "totalShots", "displayValue": "14"}, {"name": "shotsOnTarget", "displayValue": "6"},
                            {"name": "wonCorners", "displayValue": "7"}, {"name": "possessionPct", "displayValue": "58.4"}]},
            {"id": "2", "homeAway": "away", "score": "1", "team": {"id": "2", "displayName": "Chelsea"},
             "statistics": [{"name": "totalShots", "displayValue": "8"}]},
        ],
        "details": [
            {"type": {"text": "Goal"}, "clock": {"displayValue": "12'"}, "team": {"id": "1"}, "scoringPlay": True,
             "athletesInvolved": [{"displayName": "Striker"}]},
            {"type": {"text": "Red Card"}, "clock": {"displayValue": "40'"}, "team": {"id": "2"}, "redCard": True},
            {"type": {"text": "Penalty - Scored"}, "clock": {"displayValue": "45'+2'"}, "team": {"id": "2"},
             "scoringPlay": True, "penaltyKick": True},
            {"type": {"text": "Yellow Card"}, "clock": {"displayValue": "50'"}, "team": {"id": "1"}, "yellowCard": True},
        ],
        "status": {"displayClock": "67'", "period": 2,
                   "type": {"state": "in", "name": "STATUS_SECOND_HALF", "shortDetail": "67'"}},
    }],
}


def test_parse_live_event():
    m = parse_event(EVENT, "en.1")
    assert (m.home, m.away, m.state, m.minute) == ("Arsenal", "Chelsea", "in", 67)
    assert (m.home_goals, m.away_goals) == (2, 1)
    assert m.away_reds == 1 and m.home_reds == 0
    assert m.count("penalty_goal") == 1 and m.count("yellow") == 1
    assert m.stats["home"]["shots"] == 14 and m.stats["home"]["possession"] == 58.4


def test_stoppage_minute_and_halftime():
    ev = {**EVENT}
    ev["competitions"] = [{**EVENT["competitions"][0], "status": {"displayClock": "90'+4'",
                           "type": {"state": "in", "name": "STATUS_SECOND_HALF"}}}]
    assert parse_event(ev, "en.1").minute == 94
    ev["competitions"] = [{**EVENT["competitions"][0], "status": {"type": {"state": "in", "name": "STATUS_HALFTIME"}}}]
    assert parse_event(ev, "en.1").minute == 45
