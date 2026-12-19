"""Botola Pro (Morocco) from TheSportsDB's free public API.

ESPN doesn't carry the Moroccan league, so results, fixtures and live scores come from
TheSportsDB (league 4520, "Moroccan Championship" = Botola Pro). The free tier serves whole
rounds (`eventsround`), which is all we need: finished rounds are cached on disk for good,
the current and next round are re-fetched. No shot stats on the free tier, so Moroccan teams
are rated by the results-based experts only.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone

from .data import DATA_DIR
from .feeds import FeedMatch

LEAGUE = "mar.1"
TSDB_ID = 4520
API = "https://www.thesportsdb.com/api/v1/json/123"
RAW = DATA_DIR / "raw" / "tsdb" / str(TSDB_ID)
SEASONS = ("2024-2025", "2025-2026", "2026-2027")
MAX_ROUNDS = 30          # 16 teams, double round robin
LIVE = {"1H": "First Half", "HT": "Halftime", "2H": "Second Half", "ET": "Extra Time", "P": "Penalties", "LIVE": "Live"}
DONE = {"FT", "AET", "PEN", "AP", "Match Finished"}
OFF = {"PST", "CANC", "ABD", "SUSP", "AWD", "WO", "Postponed", "Cancelled"}
_last_call = [0.0]
_limited = [False]


class RateLimited(Exception):
    """The free API said "slow down": stop asking for the rest of this run."""


def _get(path: str) -> dict:
    if _limited[0]:
        raise RateLimited("TheSportsDB rate limit hit earlier in this run")
    wait = 2.1 - (time.time() - _last_call[0])      # free tier: 30 requests a minute
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(f"{API}/{path}", headers={"User-Agent": "match-brain-edu/0.3"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                _last_call[0] = time.time()
                return json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as exc:
            _last_call[0] = time.time()
            if exc.code == 429:       # be polite: no retries, no more calls this run
                _limited[0] = True
                raise RateLimited("TheSportsDB rate limit (429)") from exc
            if attempt == 2:
                raise
        except Exception:
            if attempt == 2:
                raise
        time.sleep(3 * (attempt + 1))
    return {}


def season_of(d: date) -> str:
    y = d.year if d.month >= 7 else d.year - 1
    return f"{y}-{y + 1}"


def fetch_round(season: str, rnd: int, refresh: bool = False) -> list[dict]:
    path = RAW / season / f"r{rnd:02d}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    events = _get(f"eventsround.php?id={TSDB_ID}&r={rnd}&s={season}").get("events") or []
    final = events and all(e.get("strStatus") in DONE | OFF for e in events) and \
        max(e.get("dateEvent") or "" for e in events) < str(date.today() - timedelta(days=3))
    if final or (not events and season != season_of(date.today())):   # finished: never ask again
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(events))
    return events


def _kickoff(e: dict) -> datetime:
    ts = e.get("strTimestamp")
    if ts:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    t = (e.get("strTime") or "00:00:00")[:8]
    return datetime.fromisoformat(f"{e.get('dateEvent')}T{t}+00:00")


def to_match(e: dict) -> FeedMatch | None:
    if not e.get("idEvent") or not e.get("strHomeTeam"):
        return None
    status = e.get("strStatus") or "NS"
    hg, ag = e.get("intHomeScore"), e.get("intAwayScore")
    if status in DONE and hg is not None:
        state, label = "post", "FT"
    elif status in LIVE:
        state, label = "in", LIVE[status]
    elif status in OFF:
        state, label = "post", "Postponed"
    else:
        state, label = "pre", "Scheduled"
    ko = _kickoff(e)
    minute = 0.0
    if state == "in":
        el = (datetime.now(timezone.utc) - ko).total_seconds() / 60
        minute = 45.0 if status == "HT" else min(45.0, el) if status == "1H" else min(90.0, max(46.0, el - 15))
    return FeedMatch(id=f"tsdb:{e['idEvent']}", league=LEAGUE, kickoff=ko, home=e["strHomeTeam"], away=e["strAwayTeam"],
                     state=state, status=label, minute=minute,
                     home_goals=int(hg) if hg not in (None, "") else 0, away_goals=int(ag) if ag not in (None, "") else 0,
                     home_id=f"tsdb:{e.get('idHomeTeam')}", away_id=f"tsdb:{e.get('idAwayTeam')}",
                     season=_label(e.get("strSeason")))


def _label(s: str | None) -> str:
    """"2025-2026" -> "2025-26" (seasons can run past July, e.g. around a World Cup)."""
    if not s or "-" not in s:
        return ""
    a, b = s.split("-", 1)
    return f"{a}-{b[-2:]}"


def history(seasons=SEASONS, log=print) -> list[FeedMatch]:
    """Every round of the given seasons (cached rounds are free; the rest cost ~2 s each)."""
    out = []
    cur = season_of(date.today())
    for s in seasons:
        empty_streak = 0
        for r in range(1, MAX_ROUNDS + 1):
            cached = (RAW / s / f"r{r:02d}.json").exists()
            if s != cur and not cached:
                continue              # past seasons come from the committed cache only
            try:
                evs = fetch_round(s, r, refresh=False)
            except RateLimited as exc:
                log(f"  ! botola: {exc}; using what's cached")
                break
            except Exception as exc:
                log(f"  ! botola {s} round {r}: {exc}")
                continue
            if not evs:
                empty_streak += 1
                if s == cur and empty_streak >= 2:
                    break
                continue
            empty_streak = 0
            out += [m for m in map(to_match, evs) if m]
    return out


def current_rounds() -> list[FeedMatch]:
    """The rounds being played now and next, fetched fresh (for the live board)."""
    s = season_of(date.today())
    rounds = set()
    for ep in ("eventspastleague", "eventsnextleague"):
        for e in _get(f"{ep}.php?id={TSDB_ID}").get("events") or []:
            if e.get("intRound"):
                rounds.add(int(e["intRound"]))
    if rounds:
        rounds |= {max(rounds) + 1}
    out = []
    for r in sorted(rounds):
        if 1 <= r <= MAX_ROUNDS:
            out += [m for m in map(to_match, fetch_round(s, r, refresh=True)) if m]
    return out


def window(days_back: int = 2, days_ahead: int = 7) -> list[FeedMatch]:
    now = datetime.now(timezone.utc)
    return [m for m in current_rounds()
            if now - timedelta(days=days_back) <= m.kickoff <= now + timedelta(days=days_ahead) or m.state == "in"]
