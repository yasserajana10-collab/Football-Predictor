"""Match data: download, cache and parse openfootball (github.com/openfootball/football.json)."""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/{league}.json"

LEAGUES = {
    "en.1": "Premier League",
    "es.1": "La Liga",
    "de.1": "Bundesliga",
    "it.1": "Serie A",
    "fr.1": "Ligue 1",
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def season_label(start_year: int) -> str:
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def current_season_start(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


@dataclass
class Fixture:
    league: str
    date: str
    home: str
    away: str


def _parse_score(score):
    """Return (ft_home, ft_away, ht_home, ht_away); None for unplayed matches."""
    if score is None:
        return None
    if isinstance(score, list) and len(score) == 2:
        return score[0], score[1], None, None
    if isinstance(score, dict) and "ft" in score:
        ht = score.get("ht") or [None, None]
        return score["ft"][0], score["ft"][1], ht[0], ht[1]
    return None


def fetch_season(league: str, season: str, refresh: bool = False) -> dict:
    """Download one league-season JSON, caching it on disk.

    Past seasons are cached forever; the current season is re-downloaded when refresh=True.
    """
    cache = DATA_DIR / "raw" / season / f"{league}.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    url = BASE_URL.format(season=season, league=league)
    with urllib.request.urlopen(url, timeout=30) as resp:
        payload = resp.read().decode("utf-8")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(payload)
    return json.loads(payload)


def parse_season(raw: dict, league: str, season: str) -> tuple[pd.DataFrame, list[Fixture]]:
    rows, fixtures = [], []
    for m in raw.get("matches", []):
        parsed = _parse_score(m.get("score"))
        if parsed is None:
            fixtures.append(Fixture(league, m["date"], m["team1"], m["team2"]))
            continue
        hg, ag, hthg, htag = parsed
        rows.append(
            dict(league=league, season=season, date=pd.Timestamp(m["date"]),
                 home=m["team1"], away=m["team2"], hg=int(hg), ag=int(ag),
                 hthg=hthg, htag=htag)
        )
    return pd.DataFrame(rows), fixtures


def load_matches(leagues=None, seasons_back: int = 3, refresh: bool = False):
    """Load played matches and upcoming fixtures for the last `seasons_back` seasons plus the current one."""
    leagues = leagues or list(LEAGUES)
    start = current_season_start()
    frames, fixtures = [], []
    for year in range(start - seasons_back, start + 1):
        season = season_label(year)
        for lg in leagues:
            try:
                raw = fetch_season(lg, season, refresh=refresh and year == start)
            except Exception as exc:  # network or missing season: carry on with what we have
                print(f"  ! could not load {lg} {season}: {exc}")
                continue
            df, fx = parse_season(raw, lg, season)
            frames.append(df)
            if year == start:
                fixtures.extend(fx)
    matches = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not matches.empty:
        matches = matches.sort_values("date").reset_index(drop=True)
    return matches, fixtures
