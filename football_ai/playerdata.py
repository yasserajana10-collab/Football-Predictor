"""Real player predictions (anytime scorer, yellow card) from each player's own season numbers.

Source: ESPN's team roster feed (site.api.espn.com .../teams/{id}/roster), which carries every player's
season goals, shots, shots on target, yellow cards, appearances and substitute appearances.

Scorer: a player's share of his team's attack (35% real goals, 65% shot-based xG, plus a position
prior) x how likely he is to play x the team's expected goals from the match model.
Yellow card: his cards per appearance, shrunk hard toward his position's norm, x how likely he is to play.
No bookmaker numbers anywhere.

Learned from the misses (backtest: 6,218 team-matches, top-5 leagues 2024-26, tuned on the first half,
tested on the second):
- The first version was overconfident. Cards it rated 40-60% happened 21% of the time; its top scorer
  picks said 24% and landed 18%. Card rates are now pulled 50 games toward the position norm (was 6),
  the position norms are the measured ones, and scorer shares are flatter. Now: scorers said 21.0% /
  landed 21.9%, cards said 18.7% / landed 19.4%. Log loss improved on both.
- Confirmed lineups are the biggest gain. Inside the pre-match window the board reads ESPN's lineup:
  starters count fully, the bench 30%, everyone else zero. Top scorer pick 17.8% -> 21.9%,
  top card pick 15.1% -> 19.4%.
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
LINEUP_MINUTES = 90                                  # look for confirmed lineups this close to kick-off
XG_SOT, XG_OFF = 0.317, 0.002                       # same shot values the performance expert uses
OWN_GOAL_SHARE = 0.03
POS_CARD = {"G": 0.059, "D": 0.195, "M": 0.144, "F": 0.109}   # yellow cards per appearance, measured 2024-26
CARD_PRIOR_GAMES = 50                               # was 6: raw card rates were far too confident
POS_SCORE = {"G": 0.002, "D": 0.12, "M": 0.30, "F": 0.55}   # prior attack weight by position
GOAL_W, XG_W, PRIOR_W, FLAT = 0.35, 0.65, 2.0, 0.9  # tuned out-of-sample (see above)
BENCH = 0.30                                        # a named substitute's weight once the lineup is out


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


def parse_lineup(raw: dict) -> dict:
    """{"home"/"away": {"xi": [ids], "bench": [ids], "players": [{id, name, pos}]}}; {} until lineups are out."""
    out = {}
    for r in raw.get("rosters") or []:
        side, ro = r.get("homeAway"), r.get("roster") or []
        if side not in ("home", "away") or not any(p.get("starter") for p in ro):
            continue
        players = []
        for p in ro:
            ath = p.get("athlete") or {}
            pos = ((p.get("position") or {}).get("abbreviation") or "M")[:1].upper()
            players.append({"id": str(ath.get("id", "")), "name": ath.get("displayName") or "?",
                            "pos": pos if pos in POS_CARD else "M", "starter": bool(p.get("starter"))})
        out[side] = {"xi": [p["id"] for p in players if p["starter"]],
                     "bench": [p["id"] for p in players if not p["starter"]], "players": players}
    return out


def fetch_lineup(league: str, event_id: str) -> dict:
    """Confirmed lineups from ESPN's match summary. Cached once found; {} (not cached) until then."""
    code = feeds.ESPN_CODES.get(league)
    if not code or not event_id:
        return {}
    path = CACHE / "lineups" / f"{event_id}.json"
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    try:
        url = feeds.ESPN.format(code=code).replace("/scoreboard", f"/summary?event={event_id}")
        lu = parse_lineup(feeds._get(url, timeout=20))
    except Exception:
        return {}
    if len(lu) == 2:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(lu))
    return lu


def prefetch_lineups(matches, now=None) -> dict:
    """{event_id: lineup} for feed matches kicking off within LINEUP_MINUTES."""
    from datetime import datetime, timezone
    now = now or datetime.now(timezone.utc)
    soon = [m for m in matches if 0 <= (m.kickoff - now).total_seconds() / 60 <= LINEUP_MINUTES]
    with ThreadPoolExecutor(max_workers=6) as ex:
        return dict(zip([m.id for m in soon], ex.map(lambda m: fetch_lineup(m.league, m.id), soon)))


def availability(p: dict, team_games: float) -> float:
    if p["injured"]:
        return 0.0
    if p["apps"] <= 0:
        return 0.05
    return max(0.0, min(1.0, (p["apps"] - 0.5 * p["subs"]) / team_games))


def player_table(roster: list[dict], team_lambda: float, opp_lambda: float, lineup: dict | None = None) -> list[dict]:
    """Per player: anytime / first / 2+ goals and yellow card. [] when the roster is empty.

    `lineup` = one side of fetch_lineup(): once it is known, starters play, the bench may, the rest don't."""
    if not roster and not lineup:
        return []
    roster = list(roster)
    xi, bench = set((lineup or {}).get("xi", [])), set((lineup or {}).get("bench", []))
    if lineup:
        known = {p["id"] for p in roster}
        roster += [{"id": q["id"], "name": q["name"], "pos": q["pos"], "apps": 0.0, "subs": 0.0, "goals": 0.0,
                    "shots": 0.0, "sot": 0.0, "yellow": 0.0, "red": 0.0, "injured": False}
                   for q in lineup.get("players", []) if q["id"] not in known]
    team_games = max([p["apps"] for p in roster] + [1.0])
    have_data = sum(p["goals"] + p["sot"] for p in roster) > 0
    rows, wsum = [], 0.0
    for p in roster:
        xg = XG_SOT * p["sot"] + XG_OFF * max(p["shots"] - p["sot"], 0)
        score = (GOAL_W * p["goals"] + XG_W * xg if have_data else 0.0) + PRIOR_W * POS_SCORE[p["pos"]]
        if lineup:
            av = 1.0 if p["id"] in xi else BENCH if p["id"] in bench else 0.0
        else:
            av = availability(p, team_games)
        rows.append((p, score ** FLAT * av, av))
        wsum += score ** FLAT * av
    total = team_lambda + opp_lambda
    out = []
    for p, w, av in rows:
        lam = (w / wsum if wsum else 0.0) * team_lambda * (1 - OWN_GOAL_SHARE)
        card = (p["yellow"] + CARD_PRIOR_GAMES * POS_CARD[p["pos"]]) / (p["apps"] + CARD_PRIOR_GAMES)
        out.append({"name": p["name"], "pos": p["pos"], "anytime": 1 - math.exp(-lam),
                    "first": (lam / total) * (1 - math.exp(-total)) if total > 0 else 0.0,
                    "two_plus": 1 - math.exp(-lam) * (1 + lam), "yellow": av * card, "availability": av,
                    "estimated": not have_data, "starting": (p["id"] in xi) if lineup else None})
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
