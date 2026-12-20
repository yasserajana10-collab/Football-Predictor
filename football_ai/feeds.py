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
ESPN_CODES = {"en.1": "eng.1", "de.1": "ger.1", "es.1": "esp.1", "it.1": "ita.1", "fr.1": "fra.1",
              # European cups and the domestic leagues of regular UCL sides (they link league strengths)
              "ucl": "uefa.champions", "uel": "uefa.europa", "uecl": "uefa.europa.conf",
              "pt.1": "por.1", "nl.1": "ned.1", "be.1": "bel.1", "sco.1": "sco.1", "tr.1": "tur.1",
              # African club cups (CAF): they link Botola and Egyptian/South African/Algerian clubs
              "cafcl": "caf.champions", "cafcc": "caf.confed"}
TOP5 = ("en.1", "de.1", "es.1", "it.1", "fr.1")
EUROPE = ("ucl", "uel", "uecl")
AFRICA = ("cafcl", "cafcc")
OTHER_DOMESTIC = ("pt.1", "nl.1", "be.1", "sco.1", "tr.1")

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
    home_id: str = ""
    away_id: str = ""
    neutral: bool = False
    odds: dict | None = None       # {"home","draw","away": implied prob (margin removed), "total": line, "over": prob}
    season: str = ""               # set when the source says which season a match belongs to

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

    odds = parse_odds(comp.get("odds"))
    kick = ev.get("date") or comp.get("date")
    kickoff = datetime.fromisoformat(kick.replace("Z", "+00:00")) if kick else datetime.now(timezone.utc)
    return FeedMatch(
        id=str(ev.get("id")), league=league, kickoff=kickoff,
        home=teams["home"]["team"].get("displayName", "?"), away=teams["away"]["team"].get("displayName", "?"),
        state=st_type.get("state", "pre"), status=st_type.get("shortDetail") or st_type.get("description", ""),
        minute=_minute(status), home_goals=score(teams["home"]), away_goals=score(teams["away"]),
        stats=stats, incidents=incidents,
        home_form=teams["home"].get("form", "") or "", away_form=teams["away"].get("form", "") or "",
        home_id=str(teams["home"].get("id") or teams["home"]["team"].get("id", "")),
        away_id=str(teams["away"].get("id") or teams["away"]["team"].get("id", "")),
        neutral=bool(comp.get("neutralSite")), odds=odds,
    )


def _american(ml) -> float | None:
    """American moneyline -> decimal odds."""
    try:
        ml = float(str(ml).replace("+", ""))
    except (TypeError, ValueError):
        return None
    if ml == 0:
        return None
    return 1 + (ml / 100 if ml > 0 else 100 / -ml)


def parse_odds(raw) -> dict | None:
    """Bookmaker 1X2 (+ total) -> fair probabilities with the bookmaker margin removed."""
    for o in raw or []:
        if not isinstance(o, dict):
            continue
        ml = o.get("moneyline") or {}
        pick = lambda side: ((ml.get(side) or {}).get("close") or (ml.get(side) or {}).get("open") or {}).get("odds")
        h = _american(pick("home") or (o.get("homeTeamOdds") or {}).get("moneyLine"))
        a = _american(pick("away") or (o.get("awayTeamOdds") or {}).get("moneyLine"))
        d = _american(pick("draw") or (o.get("drawOdds") or {}).get("moneyLine"))
        if not (h and a and d):
            continue
        inv = [1 / h, 1 / d, 1 / a]
        tot = sum(inv)
        out = {"home": inv[0] / tot, "draw": inv[1] / tot, "away": inv[2] / tot, "margin": tot - 1,
               "provider": (o.get("provider") or {}).get("name", "")}
        line = o.get("overUnder")
        ov = ((o.get("total") or {}).get("over") or {}).get("close", {}).get("odds")
        un = ((o.get("total") or {}).get("under") or {}).get("close", {}).get("odds")
        ov, un = _american(ov), _american(un)
        if line and ov and un:
            out.update(total=float(line), over=(1 / ov) / (1 / ov + 1 / un))
        return out
    return None


_cache: dict = {}   # (league, day) -> (fetched_at, matches)


def scoreboard_month(league: str, year: int, month: int, cache_dir=None, refresh: bool = False) -> list[FeedMatch]:
    """A whole month in one request. Finished months are cached on disk forever."""
    from pathlib import Path
    raw = None
    path = Path(cache_dir) / ESPN_CODES[league] / f"{year}{month:02d}.json" if cache_dir else None
    if path and path.exists() and not refresh:
        raw = json.loads(path.read_text())
    if raw is None:
        raw = _get(ESPN.format(code=ESPN_CODES[league]) + f"?dates={year}{month:02d}", timeout=40)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(raw))
    return [m for m in (parse_event(ev, league) for ev in raw.get("events", []) or []) if m]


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
            if lg == "mar.1":            # Botola Pro isn't on ESPN: TheSportsDB
                from . import botola
                out.extend(botola.window(days_back, days_ahead))
                continue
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
