"""Real player predictions (anytime scorer, yellow card) from each player's own season numbers.

Source: ESPN's team roster feed (site.api.espn.com .../teams/{id}/roster), which carries every player's
season goals, shots, shots on target, yellow cards, appearances and substitute appearances.

Scorer: a player's share of his team's attack (half real goals, half shot-based xG, so a striker who
is due isn't ignored) x how likely he is to play x the team's expected goals from the match model.
Yellow card: his cards per appearance, shrunk toward his position's norm (few games = trust the
position), x how likely he is to play. No bookmaker numbers anywhere.
"""
from __future__ import annotations

import json
import math
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

from . import feeds
from .data import DATA_DIR

CACHE = DATA_DIR / "raw" / "rosters"
CACHE_HOURS = 20
XG_SOT, XG_OFF = 0.317, 0.002                       # same shot values the performance expert uses
OWN_GOAL_SHARE = 0.03
POS_CARD = {"G": 0.03, "D": 0.19, "M": 0.16, "F": 0.10}   # yellow cards per appearance, league norms
CARD_PRIOR_GAMES = 6
POS_SCORE = {"G": 0.002, "D": 0.12, "M": 0.30, "F": 0.55}   # prior attack weight when a player has no numbers


def _stat(a: dict, name: str) -> float:
    for c in ((a.get("statistics") or {}).get("splits") or {}).get("categories", []):
        for s in c.get("stats", []):
            if s.get("name") == name:
                return float(s.get("value") or 0)
    return 0.0


def parse_roster(raw: dict) -> list[dict]:
    out = []
    for a in raw.get("athletes", []):
        pos = ((a.get("position") or {}).get("abbreviation") or "M")[:1].upper()
        out.append({"id": str(a.get("id", "")), "name": a.get("displayName") or a.get("fullName") or "?",
                    "pos": pos if pos in POS_CARD else "M", "apps": _stat(a, "appearances"), "subs": _stat(a, "subIns"),
                    "goals": _stat(a, "totalGoals"), "shots": _stat(a, "totalShots"), "sot": _stat(a, "shotsOnTarget"),
                    "yellow": _stat(a, "yellowCards"), "red": _stat(a, "redCards"),
                    "injured": bool(a.get("injuries"))})
    return out


def fetch_roster(league: str, team_id: str, hours: float = CACHE_HOURS) -> list[dict]:
    """Cached for `hours`; [] if the feed has nothing (the caller then falls back to estimates)."""
    code = feeds.ESPN_CODES.get(league)
    if not code or not team_id:
        return []
    path = CACHE / code / f"{team_id}.json"
    if path.exists():
        try:
            c = json.loads(path.read_text())
            if time.time() - c["t"] < hours * 3600:
                return c["players"]
        except Exception:
            pass
    try:
        raw = feeds._get(feeds.ESPN.format(code=code).replace("/scoreboard", f"/teams/{team_id}/roster"), timeout=25)
        players = parse_roster(raw)
    except Exception:
        return json.loads(path.read_text())["players"] if path.exists() else []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"t": time.time(), "players": players}))
    return players


def prefetch(matches) -> dict:
    """{(league, team_id): roster} for every team in these feed matches, fetched in parallel."""
    keys = sorted({(m.league, tid) for m in matches for tid in (m.home_id, m.away_id) if tid})
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(zip(keys, ex.map(lambda k: fetch_roster(*k), keys)))


def availability(p: dict, team_games: float) -> float:
    if p["injured"]:
        return 0.0
    if p["apps"] <= 0:
        return 0.05
    return max(0.0, min(1.0, (p["apps"] - 0.5 * p["subs"]) / team_games))


def player_table(roster: list[dict], team_lambda: float, opp_lambda: float) -> list[dict]:
    """Per player: anytime / first / 2+ goals and yellow card. [] when the roster is empty."""
    if not roster:
        return []
    team_games = max([p["apps"] for p in roster] + [1.0])
    have_data = sum(p["goals"] + p["sot"] for p in roster) > 0
    rows, wsum = [], 0.0
    for p in roster:
        xg = XG_SOT * p["sot"] + XG_OFF * max(p["shots"] - p["sot"], 0)
        score = (0.5 * p["goals"] + 0.5 * xg if have_data else 0.0) + POS_SCORE[p["pos"]] * (0.25 if have_data else 1.0)
        av = availability(p, team_games)
        rows.append((p, score * av, av))
        wsum += score * av
    total = team_lambda + opp_lambda
    out = []
    for p, w, av in rows:
        lam = (w / wsum if wsum else 0.0) * team_lambda * (1 - OWN_GOAL_SHARE)
        card = (p["yellow"] + CARD_PRIOR_GAMES * POS_CARD[p["pos"]]) / (p["apps"] + CARD_PRIOR_GAMES)
        out.append({"name": p["name"], "pos": p["pos"], "anytime": 1 - math.exp(-lam),
                    "first": (lam / total) * (1 - math.exp(-total)) if total > 0 else 0.0,
                    "two_plus": 1 - math.exp(-lam) * (1 + lam), "yellow": av * card, "availability": av,
                    "estimated": not have_data})
    return sorted(out, key=lambda d: -d["anytime"])


def _fold(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def same_player(pick: str, feed_name: str) -> bool:
    """'Bukayo Saka' vs the feed's 'B. Saka' / 'Saka': match on the surname."""
    a, b = _fold(pick).split(), _fold(feed_name).split()
    return bool(a and b and a[-1] == b[-1])


def grade(players: dict, incidents: list) -> dict:
    """players = {"scorers": [{name, side, p}], "cards": [...]}; incidents from the finished match."""
    goal = [i.player for i in incidents if i.kind in ("goal", "penalty_goal") and i.player]
    yel = [i.player for i in incidents if i.kind == "yellow" and i.player]
    return {"scorers": [any(same_player(s["name"], g) for g in goal) for s in players.get("scorers", [])],
            "cards": [any(same_player(c["name"], y) for y in yel) for c in players.get("cards", [])]}
