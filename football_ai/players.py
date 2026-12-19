"""Goalscorer markets from a squad file (data/squads.json).

Format:
{
  "Arsenal FC": [
    {"name": "Striker A", "pos": "FW", "xg90": 0.55, "minutes": 85},
    {"name": "Winger B",  "pos": "FW", "share": 0.18}
  ]
}
Per player give either `xg90` (non-penalty xG + penalty xG per 90) or `share` (share of team goals).
`minutes` = expected minutes this match (default 80 for FW, 85 others). `pen_taker: true` adds penalty share.
If a team is missing, generic position slots are used and flagged as estimates.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

GENERIC = [("Main striker (est.)", "FW", 0.30), ("Second forward/winger (est.)", "FW", 0.17),
           ("Other winger (est.)", "FW", 0.13), ("Attacking mid (est.)", "MF", 0.11),
           ("Central mid (est.)", "MF", 0.06), ("Centre back (est.)", "DF", 0.04)]
OWN_GOAL_SHARE = 0.03


def load_squads(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def scorer_markets(team: str, team_lambda: float, opp_lambda: float, squads: dict,
                   minutes_left: float = 90.0, already_scored_first: bool | None = None) -> list[dict]:
    """Anytime / first goalscorer probabilities for one team.

    team_lambda is the team's expected goals for the rest of the match.
    """
    players = squads.get(team)
    estimated = players is None
    if estimated:
        players = [{"name": n, "pos": p, "share": s} for n, p, s in GENERIC]

    # Convert to shares of team goals.
    rates = []
    for p in players:
        mins = p.get("minutes", 80 if p.get("pos") == "FW" else 85)
        frac = min(mins, minutes_left) / max(minutes_left, 1)
        if "xg90" in p:
            raw = p["xg90"] * min(mins, minutes_left) / 90
        else:
            raw = p.get("share", 0.05) * team_lambda * frac
        rates.append(raw)
    if not estimated and any("xg90" in p for p in players):
        # Scale xG-based rates so they sum to (1 - own goals) of the team expectation.
        total = sum(rates) or 1
        target = team_lambda * (1 - OWN_GOAL_SHARE)
        rates = [r * min(1.0, target / total) if total > target else r for r in rates]

    total_match = team_lambda + opp_lambda
    out = []
    for p, r in zip(players, rates):
        anytime = 1 - math.exp(-r)
        # First goalscorer: player's rate over the total goal rate of both teams, times P(any goal).
        first = (r / total_match) * (1 - math.exp(-total_match)) if total_match > 0 else 0
        brace = 1 - math.exp(-r) * (1 + r)
        out.append({"name": p["name"], "pos": p.get("pos", "?"), "anytime": anytime,
                    "first": first, "two_plus": brace, "estimated": estimated})
    return sorted(out, key=lambda d: -d["anytime"])
