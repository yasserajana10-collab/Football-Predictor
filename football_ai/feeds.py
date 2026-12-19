"""Live scores, fixtures and recent results from ESPN's public scoreboard feed (no API key).

Endpoint: https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard?dates=YYYYMMDD[-YYYYMMDD]
It is an unofficial public endpoint: fine for education, may change without notice, so every
field is read defensively.
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard"
ESPN_CODES = {"en.1": "eng.1", "de.1": "ger.1", "es.1": "esp.1", "it.1": "ita.1", "fr.1": "fra.1"}

# ESPN display names that our name matcher can't work out on its own -> a query the brain resolves
ESPN_ALIASES = {
    "bayern munich": "bayern", "cologne": "koln", "1. fc cologne": "koln", "fc cologne": "koln",
    "borussia monchengladbach": "monchengladbach", "mainz": "mainz 05", "hoffenheim": "hoffenheim",
    "leverkusen": "bayer leverkusen", "st. pauli": "pauli", "atletico madrid": "atletico madrid",
    "athletic club": "athletic", "real betis": "betis", "celta vigo": "celta", "alaves": "alaves",
    "deportivo alaves": "alaves", "espanyol": "espanyol", "rayo vallecano": "rayo",
    "wolverhampton wanderers": "wolverhampton", "brighton & hove albion": "brighton",
    "afc bournemouth": "bournemouth", "inter milan": "internazionale", "internazionale": "internazionale",
    "ac milan": "ac milan", "as roma": "roma", "paris saint-germain": "paris saint", "union berlin": "union berlin",
    "hamburg sv": "hamburger", "hamburg": "hamburger", "real oviedo": "oviedo", "elche": "elche",
    "deportivo": "deportivo la coruna", "deportivo la coruna": "deportivo la coruna", "racing santander": "racing santander",
}


@dataclass
class Incident:
    minute: float
    kind: str          # goal, own_goal, penalty_goal, penalty_miss, yellow, red
    side: str          # home / away
    player: str = ""


@dataclass
class FeedMatch:
    id: str
    league: str
    kickoff: datetime
    home: str
    away: str
    state: str                     # pre / in / post
    status: str                    # e.g. "First Half", "Halftime", "FT", "Postponed"
    minute: float = 0.0
    home_goals: int = 0
    away_goals: int = 0
    stats: dict = field(default_factory=dict)      # side -> {shots, sot, corners, possession, ...}
    incidents: list = field(default_factory=list)
    home_form: str = ""
    away_form: str = ""

    def count(self, kind: str, side: str | None = None) -> int:
        return sum(1 for i in self.incidents if i.kind == kind and (side is None or i.side == side))

    @property
    def home_reds(self):
        return self.count("red", "home")

    @property
    def away_reds(self):
        return self.count("red", "away")


def _get(url: str, timeout: int = 20) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "match-brain-edu/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _minute(status: dict) -> float:
    st = (status.get("type") or {})
    if st.get("state") == "pre":
        return 0.0
    name = st.get("name", "")
    if "HALFTIME" in name:
        return 45.0
    if st.get("state") == "post":
        return 95.0
    disp = status.get("displayClock") or ""
    nums = [int(n) for n in re.findall(r"\d+", disp)]
    if nums:
        return float(sum(nums[:2]))        # "45'+2'" -> 47
    clock = status.get("clock")
    return float(clock) / 60 if clock else 0.0


def _num(v):
    try:
        return float(str(v).replace("%", ""))
    except (TypeError, ValueError):
        return None


STAT_KEYS = {"totalShots": "shots", "shotsOnTarget": "sot", "wonCorners": "corners",
             "possessionPct": "possession", "foulsCommitted": "fouls", "offsides": "offsides",
             "yellowCards": "yellows", "redCards": "reds", "saves": "saves"}


def parse_event(ev: dict, league: str) -> FeedMatch | None:
    comp = (ev.get("competitions") or [{}])[0]
    teams = {c.get("homeAway"): c for c in comp.get("competitors", [])}
    if "home" not in teams or "away" not in teams:
        return None
    status = comp.get("status") or ev.get("status") or {}
    st_type = status.get("type") or {}
    team_side = {teams["home"].get("id"): "home", teams["away"].get("id"): "away"}

    stats = {}
    for side in ("home", "away"):
        s = {}
        for item in teams[side].get("statistics", []) or []:
            k = STAT_KEYS.get(item.get("name"))
            if k:
                s[k] = _num(item.get("displayValue", item.get("value")))
        stats[side] = s

    incidents = []
    for d in comp.get("details", []) or []:
        side = team_side.get((d.get("team") or {}).get("id"), "home")
        minute = _num(re.sub(r"[^\d.+]", "", str((d.get("clock") or {}).get("displayValue", "0")).split("+")[0])) or 0
        text = ((d.get("type") or {}).get("text") or "").lower()
        player = ", ".join(a.get("displayName", "") for a in d.get("athletesInvolved", []) or [])
        if d.get("redCard"):
            kind = "red"
        elif d.get("yellowCard"):
            kind = "yellow"
        elif d.get("ownGoal"):
            kind = "own_goal"
        elif d.get("penaltyKick") and d.get("scoringPlay"):
            kind = "penalty_goal"
        elif "penalty" in text and ("miss" in text or "saved" in text):
            kind = "penalty_miss"
        elif d.get("scoringPlay") or "goal" in text:
            kind = "goal"
        else:
            continue
        incidents.append(Incident(minute, kind, side, player))

    def score(c):
        try:
            return int(c.get("score") or 0)
        except ValueError:
            return 0

    kick = ev.get("date") or comp.get("date")
    kickoff = datetime.fromisoformat(kick.replace("Z", "+00:00")) if kick else datetime.now(timezone.utc)
    return FeedMatch(
        id=str(ev.get("id")), league=league, kickoff=kickoff,
        home=teams["home"]["team"].get("displayName", "?"), away=teams["away"]["team"].get("displayName", "?"),
        state=st_type.get("state", "pre"), status=st_type.get("shortDetail") or st_type.get("description", ""),
        minute=_minute(status), home_goals=score(teams["home"]), away_goals=score(teams["away"]),
        stats=stats, incidents=incidents,
        home_form=teams["home"].get("form", "") or "", away_form=teams["away"].get("form", "") or "",
    )


_cache: dict = {}   # (league, day) -> (fetched_at, matches)


def scoreboard_day(league: str, day: date, max_age: float = 0) -> list[FeedMatch]:
    """One league, one day (the feed rejects date ranges). Cached for `max_age` seconds."""
    import time
    key = (league, day)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < max_age:
        return hit[1]
    url = ESPN.format(code=ESPN_CODES[league]) + f"?dates={day:%Y%m%d}"
    raw = _get(url)
    out = [m for m in (parse_event(ev, league) for ev in raw.get("events", []) or []) if m]
    _cache[key] = (time.time(), out)
    return out


def scoreboard(league: str, start: date, end: date | None = None, max_age: float = 0) -> list[FeedMatch]:
    from concurrent.futures import ThreadPoolExecutor
    end = end or start
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    with ThreadPoolExecutor(max_workers=6) as ex:
        chunks = list(ex.map(lambda d: scoreboard_day(league, d, max_age), days))
    return [m for c in chunks for m in c]


def window(leagues, days_back: int = 1, days_ahead: int = 7, other_days_max_age: float = 900) -> list[FeedMatch]:
    """Today is always fetched fresh; other days are re-used for up to 15 minutes."""
    today = datetime.now(timezone.utc).date()
    out = []
    for lg in leagues:
        try:
            out.extend(scoreboard_day(lg, today))
            out.extend(scoreboard(lg, today - timedelta(days=days_back), today - timedelta(days=1), other_days_max_age))
            out.extend(scoreboard(lg, today + timedelta(days=1), today + timedelta(days=days_ahead), other_days_max_age))
        except Exception as exc:
            print(f"  ! live feed failed for {lg}: {exc}")
    seen, uniq = set(), []
    for m in sorted(out, key=lambda m: m.kickoff):
        if m.id not in seen:
            seen.add(m.id); uniq.append(m)
    return uniq
