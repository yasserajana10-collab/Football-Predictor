"""World data: European cups + extra domestic leagues from the feed, with stable team identities.

Teams are keyed by the feed's team id, so "Inter" in the Champions League is the same club as
"FC Internazionale Milano" in Serie A. Top-5 clubs are named after the open-data names (so all
sources agree); everyone else keeps the feed's display name.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from . import events as ev
from . import feeds
from .data import DATA_DIR, current_season_start, season_label

WORLD_RESULTS = DATA_DIR / "world_results.csv"
RAW = DATA_DIR / "raw" / "espn"
START = (2023, 7)


def months(start=START, end: date | None = None):
    end = end or date.today()
    y, m = start
    while (y, m) <= (end.year, end.month):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def _fetch(leagues, month_list, fresh: set):
    jobs = [(lg, y, m) for lg in leagues for (y, m) in month_list]

    def one(job):
        import time
        lg, y, m = job
        for attempt in range(4):
            try:
                return lg, feeds.scoreboard_month(lg, y, m, RAW, refresh=(y, m) in fresh)
            except Exception as exc:
                if attempt == 3:
                    print(f"  ! {lg} {y}-{m:02d}: {exc}")
                    return lg, []
                time.sleep(2 * (attempt + 1))
    with ThreadPoolExecutor(max_workers=6) as ex:
        return list(ex.map(one, jobs))


def canon(brain, m, side: str, league: str) -> str:
    """Stable name for a feed team, remembered by id."""
    tid = getattr(m, f"{side}_id")
    name = getattr(m, side)
    tm = brain.state.team_map
    if tid and tid in tm:
        return tm[tid]
    if league in feeds.TOP5:
        try:
            resolved = brain.resolve_feed(name, top5_only=True)
        except KeyError:
            resolved = name
    else:
        resolved = name
    if tid:
        tm[tid] = resolved
    return resolved


def sync_world(brain, full: bool = False, log=print) -> dict:
    """Pull European cups + extra leagues month by month and store finished results."""
    today = date.today()
    existing = pd.read_csv(WORLD_RESULTS, parse_dates=["date"], dtype={"feed_id": str}) \
        if WORLD_RESULTS.exists() and not full else None
    if existing is not None and not existing.empty:
        last = existing.date.max()
        start = (last.year, last.month - 1) if last.month > 1 else (last.year - 1, 12)
    else:
        start = START
    month_list = list(months(start, today))
    prev = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    fresh = {(today.year, today.month), prev}

    # 1) top-5 first: teaches the id -> name map in a domestic context where names are unambiguous
    id_months = month_list if existing is not None else list(months((today.year - 2, 7), today))
    for lg, ms in _fetch(feeds.TOP5, id_months, fresh):
        for m in ms:
            canon(brain, m, "home", lg); canon(brain, m, "away", lg)

    order = list(feeds.OTHER_DOMESTIC) + list(feeds.EUROPE) + list(feeds.AFRICA)
    ms_all = [m for lg, ms in _fetch(order, month_list, fresh) for m in ms]
    try:
        from . import botola
        ms_all += botola.history(log=log)
    except Exception as exc:          # Botola's feed being down must not stop the rest
        log(f"  ! botola: {exc}")
    res = ingest(brain, ms_all, existing=existing)
    log(f"🌍 world: {res['results']} results refreshed ({res['stored']} stored), "
        f"incidents learned from {res['learned']} matches")
    return res


def ingest(brain, matches, existing: pd.DataFrame | None = None) -> dict:
    """Store finished non-top-5 feed matches (cups, extra leagues) and learn their incidents once."""
    if existing is None and WORLD_RESULTS.exists():
        existing = pd.read_csv(WORLD_RESULTS, parse_dates=["date"], dtype={"feed_id": str})
    rows, learned = [], 0
    done = set(brain.state.ingested)
    for m in matches:
        lg = m.league
        if lg in feeds.TOP5:
            continue
        home, away = canon(brain, m, "home", lg), canon(brain, m, "away", lg)
        if m.state != "post" or any(w in m.status.lower() for w in ("postponed", "canceled", "abandon")):
            continue
        d = m.kickoff.date()
        rows.append({"league": lg, "season": getattr(m, "season", "") or season_label(current_season_start(d)),
                     "date": pd.Timestamp(d),
                     "home": home, "away": away, "hg": m.home_goals, "ag": m.away_goals,
                     "hthg": None, "htag": None, "neutral": m.neutral, "feed_id": m.id})
        # learn incident rates only from matches that come with incident detail (TheSportsDB's
        # free tier has none: zeros there would wrongly teach "no cards, no penalties")
        if m.id not in done and (m.incidents or m.stats):
            counts = {"red_card": m.count("red"), "yellow_cards": m.count("yellow"),
                      "penalty": m.count("penalty_goal") + m.count("penalty_miss")}
            corners = [m.stats.get(s, {}).get("corners") for s in ("home", "away")]
            if all(c is not None for c in corners):
                counts["corners"] = sum(corners)
            ev.log_match(brain.state.events, counts)
            brain.state.ingested.append(m.id); done.add(m.id); learned += 1
    new = pd.DataFrame(rows)
    if existing is not None:
        new = pd.concat([existing, new], ignore_index=True)
    if rows:
        new["feed_id"] = new.feed_id.astype(str)      # ids read back from CSV as numbers must still match
        new = new.drop_duplicates("feed_id", keep="last").sort_values(["date", "feed_id"], kind="stable")
        new.to_csv(WORLD_RESULTS, index=False)
    brain.state.save(brain.state_path)
    return {"results": len(rows), "stored": len(new), "learned": learned}


# ----------------------------------------------------------------------------- match stats
MATCH_STATS = DATA_DIR / "match_stats.csv"
STAT_COLS = ("shots", "sot", "corners", "possession")


def build_stats(brain, log=print) -> pd.DataFrame:
    """Per-match performance stats (shots, on target, corners, possession) from the cached feed months.

    These say how a team *played*, not just the score: the shot-quality expert and the team
    stats page are built from them."""
    import json
    code_to_key = {v: k for k, v in feeds.ESPN_CODES.items()}
    rows = []
    # top-5 first so team ids are learned in their domestic context
    dirs = sorted(RAW.glob("*"), key=lambda p: (code_to_key.get(p.name, "zz") not in feeds.TOP5, p.name))
    for d in dirs:
        lg = code_to_key.get(d.name)
        if lg is None:
            continue
        for f in sorted(d.glob("*.json")):
            try:
                raw = json.loads(f.read_text())
            except Exception:
                continue
            for ev_ in raw.get("events", []):
                m = feeds.parse_event(ev_, lg)
                if m is None or m.state != "post" or any(w in m.status.lower() for w in ("postponed", "canceled", "abandon")):
                    continue
                st = m.stats
                if any(st.get(s, {}).get("shots") is None or st.get(s, {}).get("sot") is None for s in ("home", "away")):
                    continue
                row = {"feed_id": m.id, "league": lg, "date": pd.Timestamp(m.kickoff.date()),
                       "home": canon(brain, m, "home", lg), "away": canon(brain, m, "away", lg),
                       "hg": m.home_goals, "ag": m.away_goals, "neutral": m.neutral}
                for c in STAT_COLS:
                    row[f"h_{c}"] = st["home"].get(c); row[f"a_{c}"] = st["away"].get(c)
                rows.append(row)
    df = pd.concat([load_stats(), pd.DataFrame(rows)], ignore_index=True)   # keep history the cache no longer has
    if not df.empty:
        df["feed_id"] = df.feed_id.astype(str)
        df = df.drop_duplicates("feed_id", keep="last").sort_values(["date", "feed_id"], kind="stable")
        df.to_csv(MATCH_STATS, index=False)
    log(f"📊 match stats: {len(df)} matches with shots data")
    return df


def load_stats() -> pd.DataFrame:
    if not MATCH_STATS.exists():
        return pd.DataFrame()
    return pd.read_csv(MATCH_STATS, parse_dates=["date"], dtype={"feed_id": str})
