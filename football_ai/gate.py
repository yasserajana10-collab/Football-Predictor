"""Is it worth running the board right now? Standard library only, so the check costs seconds.

The board runs from LEAD minutes before a kick-off until its result has settled, and not at all in
between. Run as `python -m football_ai.gate`: prints `open=true|false` (and writes it to
$GITHUB_OUTPUT when set). If every feed fails it says open, so an outage never silently stops the brain.
"""
from __future__ import annotations

import json
import os
import urllib.request
from datetime import datetime, timedelta, timezone

LEAD_MIN = 75      # start this long before kick-off (line-ups are out by then)
SETTLE_MIN = 150   # keep going until this long after kick-off so the full-time result is picked up
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard?dates={d}"
CODES = ("eng.1", "ger.1", "esp.1", "ita.1", "uefa.champions", "caf.champions", "caf.confed")
TSDB = "https://www.thesportsdb.com/api/v1/json/123/eventsday.php?d={d}&l=4520"   # Botola Pro
TSDB_LIVE = {"1H", "HT", "2H", "ET", "P", "LIVE"}
TSDB_DONE = {"FT", "AET", "PEN", "AP", "Match Finished"}


def is_open(events: list[tuple[datetime, str]], now: datetime, lead: int = LEAD_MIN, settle: int = SETTLE_MIN) -> bool:
    """events: (kick-off in UTC, state in pre/in/post)."""
    for ko, state in events:
        mins = (ko - now).total_seconds() / 60          # > 0: kick-off still ahead
        if state == "in":
            return True
        if state == "pre" and mins <= lead and mins > -180:
            return True
        if state == "post" and -mins < settle:
            return True
    return False


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "match-brain-gate"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def fetch_events(now: datetime) -> tuple[list[tuple[datetime, str]], int]:
    events, ok = [], 0
    for code in CODES:
        for k in (-1, 0, 1):      # ESPN answers one day at a time
            try:
                day = (now + timedelta(days=k)).strftime("%Y%m%d")
                for e in _get(ESPN.format(code=code, d=day)).get("events", []):
                    events.append((datetime.fromisoformat(e["date"].replace("Z", "+00:00")), e["status"]["type"]["state"]))
                ok += 1
            except Exception:
                pass
    for d in ((now + timedelta(days=k)).strftime("%Y-%m-%d") for k in (-1, 0, 1)):
        try:
            for e in (_get(TSDB.format(d=d)).get("events") or []):
                ts = e.get("strTimestamp") or f"{e.get('dateEvent')}T{(e.get('strTime') or '00:00:00')[:8]}"
                ko = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                ko = ko if ko.tzinfo else ko.replace(tzinfo=timezone.utc)
                st = e.get("strStatus") or ""
                events.append((ko, "in" if st in TSDB_LIVE else "post" if st in TSDB_DONE else "pre"))
            ok += 1
        except Exception:
            pass
    return events, ok


def main():
    now = datetime.now(timezone.utc)
    events, ok = fetch_events(now)
    open_ = True if ok == 0 else is_open(events, now)
    print(f"{len(events)} fixtures seen, {ok} feeds answered -> open={str(open_).lower()}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"open={str(open_).lower()}\n")


if __name__ == "__main__":
    main()
