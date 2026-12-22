"""The agent: owns the models, remembers its predictions, grades itself and adapts.

Learning loop (`Brain.learn`):
  1. refresh results (open data + any results you add by hand)
  2. grade every logged prediction whose match has now been played
  3. online learning from those grades:
       - Hedge (multiplicative weights) shifts trust between the Dixon-Coles and Elo experts
       - draw calibration nudges the low-score correction when it over/under-predicts draws
  4. refit both experts on all data (time-decayed, so recent form counts most)
  5. log fresh pre-match predictions for the next fixtures, to be graded later

`Brain.tune` runs walk-forward backtests and picks the hyperparameters that would have
predicted best out-of-sample (no peeking at future results).
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import pickle
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import events as ev
from . import live as lv
from . import markets as mk
from . import players as pl
from .data import DATA_DIR, LEAGUES, load_matches
from .models import DixonColes, Elo, GlobalDixonColes

STATE_PATH = DATA_DIR / "brain.json"
GOAL_SEED = DATA_DIR / "goal_seed.json"
GOAL_LEAGUES = ("en.1", "de.1", "es.1", "it.1", "fr.1")
GOAL_WINDOW, GOAL_K0, GOAL_CAP = 400, 300, (0.85, 1.25)   # tuned out-of-sample (see goal_factor)
# Leagues priced by the cross-league models get their own goal level and draw level (see league_cal).
LEAGUE_CAL = {"mar.1": {"window": 200, "k0": 120, "cap": (0.75, 1.25)}}
RHO_GRID = np.linspace(-0.12, 0.12, 13)


def is_late(p: dict) -> bool:
    """Logged more than a day after the match date: not a genuine pre-match call."""
    made = (p.get("first_made_at") or p.get("made_at") or p["date"])[:10]
    return made > str((pd.Timestamp(p["date"]) + pd.Timedelta(days=1)).date())


def _goal_seed(league: str | None = None) -> list:
    try:
        raw = json.loads(GOAL_SEED.read_text())
        return raw["leagues"].get(league, []) if league else raw["rows"]
    except Exception:
        return []
MODEL_CACHE = DATA_DIR / "models.pkl"
MANUAL_RESULTS = DATA_DIR / "manual_results.csv"
FEED_RESULTS = DATA_DIR / "feed_results.csv"
WORLD_RESULTS = DATA_DIR / "world_results.csv"
EXPERTS = ("dc", "elo", "gdc", "gelo", "gxg", "market")
EXPERT_NAMES = {"dc": "Dixon-Coles (league)", "elo": "Elo (league)", "gdc": "Dixon-Coles (global)",
                "gelo": "Elo (global)", "gxg": "Performance (shots + goals)", "market": "Betting market"}
MODEL_EXPERTS = ("dc", "elo", "gdc", "gelo", "gxg")
EUROPE_EXPERTS = ("gdc", "gelo", "gxg")
# Performance expert: target = half real goals, half shot-based expected goals (walk-forward tested).
# Goals per shot on target / per off-target shot, fitted on 10,301 feed matches.
XG_GOAL_SHARE, XG_PER_SOT, XG_PER_OFF = 0.5, 0.317, 0.002
# Cross-league club cups: the European ones plus the African ones (same logic: no domestic table, global ratings)
EUROPE = ("ucl", "uel", "uecl", "cafcl", "cafcc")
TIER_ELO = {"en.1": 1500, "es.1": 1500, "de.1": 1500, "it.1": 1500, "fr.1": 1480, "pt.1": 1440, "nl.1": 1430,
            "be.1": 1400, "tr.1": 1400, "sco.1": 1370, "mar.1": 1340, "other": 1330}
SQUADS = DATA_DIR / "squads.json"
# Cross-league games (European cups): backtests show the ratings underrate home advantage on European
# nights and miss fixture congestion. Both act on goal supremacy (log home rate minus log away rate).
EUR_HOME = 0.03          # extra log-rate for the home side in a non-neutral cross-league game
EUR_CONGESTION = 0.025   # per extra match played in the last 14 days (relative to the opponent)
# The brain forms its own view from raw results and shots. Bookmaker odds are only shown beside it
# (and scored against it), never mixed in, so every call is the brain's own.
MARKET_IN_BLEND = False
BOLD_GAP = 0.3           # points per game: how far below in the table a team must be for a "bold call"
HEDGE_SEED = DATA_DIR / "hedge_seed.json"   # committed backtest result: starting trust for each brain version
OUTCOMES = ("home", "draw", "away")


def _fold(s: str) -> str:
    """Lower-case and strip accents ("Atlético" -> "atletico")."""
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


# ----------------------------------------------------------------------------- scoring rules
def rps(p: dict, outcome: str) -> float:
    """Ranked probability score for 1X2 (lower is better; ordinal, so near-misses cost less)."""
    o = [1.0 if outcome == k else 0.0 for k in OUTCOMES]
    cp = np.cumsum([p[k] for k in OUTCOMES]); co = np.cumsum(o)
    return float(np.sum((cp[:2] - co[:2]) ** 2) / 2)


def logloss(p: dict, outcome: str) -> float:
    return -math.log(max(p[outcome], 1e-9))


def brier(p: dict, outcome: str) -> float:
    return float(sum((p[k] - (1.0 if k == outcome else 0.0)) ** 2 for k in OUTCOMES))


def outcome_of(hg: int, ag: int) -> str:
    return "home" if hg > ag else "draw" if hg == ag else "away"


def calibration(rows: list[dict], bins: int = 10) -> list[dict]:
    """Reliability table: for every forecast probability bucket, how often did it happen?"""
    pts = [(r["p"][k], r["outcome"] == k) for r in rows if "p" in r for k in OUTCOMES]
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        sel = [hit for p, hit in pts if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        mean_p = [p for p, _ in pts if lo <= p < hi]
        if sel:
            out.append({"bucket": f"{int(lo * 100)}–{int(hi * 100)}%", "n": len(sel),
                        "predicted": float(np.mean(mean_p)), "actual": float(np.mean(sel))})
    return out


def summarise(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "p"} for r in rows])
    return {
        "n": len(df),
        "rps": df.rps.mean(), "logloss": df.logloss.mean(), "brier": df.brier.mean(),
        "accuracy": df.correct.mean(),
        "exact_score_hit": df.exact_hit.mean() if "exact_hit" in df else None,
        "mode_score_hit": df.mode_hit.mean() if "mode_hit" in df else None,
        "over25_brier": df.o25_brier.mean() if "o25_brier" in df else None,
    }


# ----------------------------------------------------------------------------- state
@dataclass
class Hyper:
    xi: float = 0.0019
    ridge: float = 2.0
    elo_k: float = 20.0
    elo_home: float = 65.0
    hedge_eta: float = 0.3
    hedge_decay: float = 0.997
    draw_lr: float = 0.003


@dataclass
class BrainState:
    hyper: Hyper = field(default_factory=Hyper)
    expert_loss: dict = field(default_factory=lambda: {"dc": 0.0, "elo": 0.0})
    expert_loss_eur: dict = field(default_factory=dict)   # separate trust for European cup nights
    rho_offset: float = 0.0
    rho_offset_eur: float = 0.0          # European nights have fewer draws than league games
    events: dict = field(default_factory=ev.default_state)
    predictions: list = field(default_factory=list)
    metrics_history: list = field(default_factory=list)
    journal: list = field(default_factory=list)
    backtest: dict = field(default_factory=dict)
    ingested: list = field(default_factory=list)
    team_map: dict = field(default_factory=dict)
    brain_version: int = 1
    goal_history: list = field(default_factory=list)     # [date, hg, ag, expected h, expected a] of graded games
    league_history: dict = field(default_factory=dict)  # per-league [date, hg, ag, exp h, exp a, rho] (LEAGUE_CAL)
    slips: dict = field(default_factory=dict)           # the logged 5.5+ safe slip of each day

    def __post_init__(self):
        for losses in (self.expert_loss, self.expert_loss_eur):
            base = [v for k, v in losses.items() if k in EXPERTS] or [0.0]
            for k in EXPERTS:
                losses.setdefault(k, float(np.mean(base)))

    def losses(self, scope: str = "dom") -> dict:
        return self.expert_loss_eur if scope == "eur" else self.expert_loss

    def weights(self, available=EXPERTS, scope: str = "dom") -> dict:
        """Hedge weights over the experts available for a match (softmax of -eta * decayed loss).

        scope "dom" = league matches, "eur" = European cups / cross-league games."""
        eta = self.hyper.hedge_eta
        L = self.losses(scope)
        z = {k: -eta * L[k] for k in available}
        m = max(z.values())
        e = {k: math.exp(v - m) for k, v in z.items()}
        tot = sum(e.values())
        return {k: v / tot for k, v in e.items()}

    def weight_dc(self) -> float:
        return self.weights(("dc", "elo"))["dc"]

    @classmethod
    def load(cls, path: Path = STATE_PATH) -> "BrainState":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text())
        raw["hyper"] = Hyper(**raw.get("hyper", {}))
        st = cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
        for k, v in ev.default_state().items():
            st.events.setdefault(k, v)
        return st

    def save(self, path: Path = STATE_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        d = asdict(self)
        path.write_text(json.dumps(d, indent=1, default=float))


# ----------------------------------------------------------------------------- brain
class Brain:
    def __init__(self, leagues=None, seasons_back: int = 3, state_path: Path = STATE_PATH, quiet=False):
        self.leagues = leagues or list(LEAGUES)
        self.seasons_back = seasons_back
        self.state_path = state_path
        self.state = BrainState.load(state_path)
        self.upgrade_state()
        self.matches = pd.DataFrame()
        self.fixtures = []
        self.dc: dict[str, DixonColes] = {}
        self.elo: dict[str, Elo] = {}
        self.gdc: GlobalDixonColes | None = None
        self.gelo: Elo | None = None
        self.gxg: GlobalDixonColes | None = None
        self.stats = pd.DataFrame()
        self.quiet = quiet

    def upgrade_state(self):
        """A brain restored from an older memory adopts the newer model's starting trust
        (from the committed backtest) while keeping its prediction history."""
        if not HEDGE_SEED.exists():
            return
        seed = json.loads(HEDGE_SEED.read_text())
        if self.state.brain_version >= seed.get("version", 0):
            return
        self.seed_hedge(seed.get("dom", {}))
        self.seed_hedge(seed.get("eur", {}), "eur")
        self.state.rho_offset_eur = seed.get("rho_eur", self.state.rho_offset_eur)
        self.state.brain_version = seed["version"]
        self.state.journal.append(f"{datetime.now().isoformat(timespec='seconds')}: upgraded to brain v{seed['version']}"
                                  f" (experts: {', '.join(EXPERT_NAMES[k] for k in seed.get('dom', {}))})")

    def write_seed(self, bt: dict, version: int):
        HEDGE_SEED.write_text(json.dumps({"version": version, "dom": bt.get("weights", {}),
                                          "eur": bt.get("weights_eur", {}),
                                          "rho_eur": bt.get("rho_eur", 0.0)}, indent=1))
        self.state.brain_version = version

    def log(self, msg: str):
        if not self.quiet:
            print(msg)

    # ------------------------------------------------------------------ data + fitting
    def load_data(self, refresh: bool = False):
        self.matches, self.fixtures = load_matches(self.leagues, self.seasons_back, refresh=refresh)
        extra = [pd.read_csv(f, parse_dates=["date"]) for f in (FEED_RESULTS, MANUAL_RESULTS) if f.exists()]
        if extra:
            man = pd.concat(extra, ignore_index=True).drop_duplicates(["home", "away", "season"], keep="last")
            man = man[man.league.isin(self.leagues)]
            if not man.empty:
                key = set(zip(self.matches.date, self.matches.home, self.matches.away))
                man = man[[k not in key for k in zip(man.date, man.home, man.away)]]
                if "season" not in man:
                    man["season"] = self.matches.season.max()
                self.matches = pd.concat([self.matches, man], ignore_index=True).sort_values("date") \
                    .reset_index(drop=True)
                played = set(zip(self.matches.home, self.matches.away, self.matches.season))
                self.fixtures = [f for f in self.fixtures
                                 if (f.home, f.away, self.matches.season.max()) not in played]
        if WORLD_RESULTS.exists():
            w = pd.read_csv(WORLD_RESULTS, parse_dates=["date"])
            w = w[w.date >= self.matches.date.min()]
            self.matches = pd.concat([self.matches, w.drop(columns=["feed_id"], errors="ignore")],
                                     ignore_index=True).sort_values("date").reset_index(drop=True)
        if "neutral" not in self.matches:
            self.matches["neutral"] = False
        from .world import load_stats
        self.stats = load_stats()
        self.matches["neutral"] = self.matches["neutral"].fillna(False).astype(bool)
        self._team_league = None
        return self

    @property
    def team_league(self) -> dict:
        """Each team's current domestic league (European cups don't count)."""
        if getattr(self, "_team_league", None) is None:
            dom = self.matches[~self.matches.league.isin(EUROPE)]
            tl = {}
            for r in dom[["league", "home", "away"]].itertuples(index=False):
                tl[r.home] = r.league; tl[r.away] = r.league
            self._team_league = tl
        return self._team_league

    def _fit_global(self, df: pd.DataFrame, ref=None):
        h = self.state.hyper
        tl = self.team_league
        first = df.season.min()
        seen_first = set(df.loc[df.season == first, "home"]) | set(df.loc[df.season == first, "away"])
        newcomers = {t for t in set(df.home) | set(df.away)
                     if t not in seen_first and tl.get(t, "other") not in ("other",)}
        gdc = GlobalDixonColes(xi=h.xi, ridge_team=h.ridge).fit(df, tl, ref=ref, newcomers=newcomers)
        initial = {t: TIER_ELO.get(tl.get(t, "other"), 1330) - (80 if t in newcomers else 0)
                   for t in set(df.home) | set(df.away)}
        gelo = Elo(k=h.elo_k, home_adv=h.elo_home).fit(df, xi=h.xi, initial=initial)
        return gdc, gelo

    def _fit_perf(self, stats: pd.DataFrame, ref=None) -> GlobalDixonColes | None:
        """Performance expert: team strengths from how they play (shots on target) and what they score."""
        if stats.empty or len(stats) < 500:
            return None
        s = stats.copy()
        hx = XG_PER_SOT * s.h_sot + XG_PER_OFF * (s.h_shots - s.h_sot)
        ax = XG_PER_SOT * s.a_sot + XG_PER_OFF * (s.a_shots - s.a_sot)
        s["hg"] = XG_GOAL_SHARE * s.hg + (1 - XG_GOAL_SHARE) * hx
        s["ag"] = XG_GOAL_SHARE * s.ag + (1 - XG_GOAL_SHARE) * ax
        tl = {**self._team_league_from(s), **self.team_league}
        return GlobalDixonColes(xi=self.state.hyper.xi, ridge_team=self.state.hyper.ridge).fit(
            s, tl, ref=ref, fit_rho=False)

    def _fingerprint(self) -> str:
        h = self.state.hyper
        key = f"v3|{len(self.matches)}|{len(self.stats)}|{self.matches.date.max()}|{h.xi}|{h.ridge}|{h.elo_k}|{h.elo_home}|{self.leagues}"
        return hashlib.md5(key.encode()).hexdigest()

    def fit(self, force: bool = False):
        fp = self._fingerprint()
        if not force and MODEL_CACHE.exists():
            try:
                cached = pickle.loads(MODEL_CACHE.read_bytes())
                if cached["fp"] == fp:
                    self.dc, self.elo = cached["dc"], cached["elo"]
                    self.gdc, self.gelo, self.gxg = cached.get("gdc"), cached.get("gelo"), cached.get("gxg")
                    return self
            except Exception:
                pass
        h = self.state.hyper
        for lg in self.leagues:
            df = self.matches[self.matches.league == lg]
            if df.empty:
                continue
            self.dc[lg] = DixonColes(xi=h.xi, ridge=h.ridge).fit(df)
            self.elo[lg] = Elo(k=h.elo_k, home_adv=h.elo_home).fit(df, xi=h.xi)
        self.gdc, self.gelo = self._fit_global(self.matches)
        self.gxg = self._fit_perf(self.stats)
        MODEL_CACHE.write_bytes(pickle.dumps({"fp": fp, "dc": self.dc, "elo": self.elo,
                                              "gdc": self.gdc, "gelo": self.gelo, "gxg": self.gxg}))
        return self

    def ready(self, refresh: bool = False):
        if self.matches.empty:
            self.load_data(refresh=refresh)
        if not self.dc:
            self.fit()
        return self

    # ------------------------------------------------------------------ lookup helpers
    def all_teams(self) -> list[str]:
        fx = {t for f in self.fixtures for t in (f.home, f.away)}
        return sorted(set(self.matches.home) | set(self.matches.away) | fx)

    ALIASES = {"spurs": "tottenham", "man utd": "manchester united", "man united": "manchester united",
               "barca": "barcelona", "psg": "paris saint", "inter": "inter milan", "atleti": "atletico",
               "bayern": "bayern", "bvb": "dortmund", "juve": "juventus", "wolves": "wolverhampton",
               "villa": "aston villa", "real": "real madrid", "om": "marseille", "ol": "lyon"}

    def resolve(self, name: str, cutoff: float = 0.5, teams: list | None = None) -> str:
        teams = teams or self.all_teams()
        if name in teams:
            return name
        low = _fold(self.ALIASES.get(name.lower().strip(), name.lower().strip()))
        # every word of the query starts a word of the team name ("man city" -> "Manchester City FC")
        words = low.replace(".", " ").split()
        pref = [t for t in teams if all(any(tw.startswith(w) for tw in _fold(t).replace(".", " ").split())
                                         for w in words)]
        if len(pref) == 1:
            return pref[0]
        exact = [t for t in teams if t.lower() == low]
        if exact:
            return exact[0]
        subs = [t for t in teams if low in t.lower()]
        if len(subs) == 1:
            return subs[0]
        if subs:  # prefer the shortest name containing the query ("Arsenal" -> "Arsenal FC")
            return sorted(subs, key=len)[0]
        close = difflib.get_close_matches(name, teams, n=1, cutoff=cutoff)
        if close:
            return close[0]
        raise KeyError(f"Unknown team '{name}'. Try `football-ai teams` to list names.")

    def league_of(self, team: str) -> str:
        """Domestic league of a team ("other" if we only see it in European cups)."""
        if team in self.team_league:
            return self.team_league[team]
        if any(f.home == team or f.away == team for f in self.fixtures):
            return next(f.league for f in self.fixtures if team in (f.home, f.away))
        return "other"

    def form(self, team: str, n: int = 5) -> str:
        rows = self.matches[(self.matches.home == team) | (self.matches.away == team)].tail(n)
        out = ""
        for r in rows.itertuples():
            gf, ga = (r.hg, r.ag) if r.home == team else (r.ag, r.hg)
            out += "W" if gf > ga else "D" if gf == ga else "L"
        return out

    # ------------------------------------------------------------------ core prediction
    def expert_rates(self, home: str, away: str, neutral: bool = False, odds: dict | None = None) -> dict:
        """Expected goals (home, away) from every expert that can price this match."""
        out = {}
        lg_h, lg_a = self.league_of(home), self.league_of(away)
        dc, elo = self.dc.get(lg_h), self.elo.get(lg_h)
        if lg_h == lg_a and dc is not None and dc.has(home) and dc.has(away) and elo.has(home) and elo.has(away):
            out["dc"] = dc.rates(home, away, neutral)
            out["elo"] = elo.rates(home, away, neutral)
        if self.gdc is not None and self.gdc.has(home) and self.gdc.has(away):
            out["gdc"] = self.gdc.rates(home, away, neutral)
        if self.gelo is not None and self.gelo.has(home) and self.gelo.has(away):
            out["gelo"] = self.gelo.rates(home, away, neutral)
        if self.gxg is not None and self.gxg.has(home) and self.gxg.has(away):
            out["gxg"] = self.gxg.rates(home, away, neutral)
        if odds and out and MARKET_IN_BLEND:
            out["market"] = mk.rates_from_odds(odds)
        return out

    def recent_load(self, team: str, date=None, days: int = 14) -> int:
        """Matches a team played (any competition) in the `days` before `date`."""
        ts = pd.Timestamp(date) if date is not None else pd.Timestamp.now()
        if ts.tzinfo is not None:
            ts = ts.tz_convert(None)
        day, m = ts.normalize(), self.matches
        recent = m[(m.date < day) & (m.date >= day - pd.Timedelta(days=days))]
        return int(((recent.home == team) | (recent.away == team)).sum())

    def supremacy_adjust(self, home: str, away: str, neutral: bool, date=None) -> float:
        """Shift in log supremacy for a cross-league game: European home advantage and fixture congestion."""
        load = self.recent_load(home, date) - self.recent_load(away, date)
        return (0.0 if neutral else EUR_HOME) - EUR_CONGESTION * load

    def goal_factor(self, date=None) -> tuple[float, float]:
        """How much to scale expected goals so they follow the season's real scoring level.

        Learned from the brain's own out-of-sample predictions (seeded with the 2026-27 walk-forward):
        actual / expected goals over the last GOAL_WINDOW games, shrunk toward 1. Backtest: neutral in the
        stable 2024-26 seasons (score log-loss 2.9048 -> 2.9047), better in hot 2026-27 (3.0613 -> 3.0581,
        Over 2.5 said 53.8% happened 58.4% -> said 56.2%)."""
        hist = self.state.goal_history or _goal_seed()
        cut = str(date)[:10] if date is not None else None
        rows = [h for h in hist if cut is None or h[0] < cut][-GOAL_WINDOW:]
        if not rows:
            return 1.0, 1.0
        a = np.array([h[1:] for h in rows], dtype=float)
        w = len(a) / (len(a) + GOAL_K0)
        f = lambda got, exp: float(np.clip(1 + w * (got / exp - 1), *GOAL_CAP)) if exp > 0 else 1.0
        return f(a[:, 0].sum(), a[:, 2].sum()), f(a[:, 1].sum(), a[:, 3].sum())

    def league_cal(self, league: str, date=None) -> tuple[float, float, float]:
        """Home-goal factor, away-goal factor and draw (rho) shift for a league the cross-league models price.

        Their goal level is shared by every league, so a low-scoring, draw-heavy league like the Botola gets
        too many goals and too few draws. Walk-forward on 299 Botola games (2025-27, each predicted from data
        before it): expected 2.50 goals vs 2.16 real, draws said 26.8% vs 33.8%. Learned from the last 200
        out-of-sample Botola predictions (shrunk): score log-loss 2.6332 -> 2.6184, 1X2 1.0664 -> 1.0629,
        Over 2.5 said 45.7% -> 40.9% (happened 36.8%), draws said 26.8% -> 29.5%."""
        cfg = LEAGUE_CAL.get(league)
        if not cfg:
            return 1.0, 1.0, 0.0
        cut = str(date)[:10] if date is not None else str(datetime.now().date())
        key = (league, cut)
        cache = self.__dict__.setdefault("_cal_cache", {})
        if key in cache:
            return cache[key]
        hist = self.state.league_history.get(league) or _goal_seed(league)
        rows = [h for h in hist if h[0] < cut][-cfg["window"]:]
        out = (1.0, 1.0, 0.0)
        if rows:
            a = np.array([h[1:] for h in rows], dtype=float)
            w = len(a) / (len(a) + cfg["k0"])
            f = lambda got, exp: float(np.clip(1 + w * (got / exp - 1), *cfg["cap"])) if exp > 0 else 1.0
            fh, fa = f(a[:, 0].sum(), a[:, 2].sum()), f(a[:, 1].sum(), a[:, 3].sum())
            shift = 0.0
            if len(a) >= 30:      # the draw level that best explains the past scores, shrunk the same way
                nll = [sum(-math.log(max(mk.score_matrix(l * fh, m * fa, float(np.clip(r + d, -.25, .25)))[min(int(h), 10), min(int(g), 10)], 1e-12))
                           for h, g, l, m, r in a) for d in RHO_GRID]
                shift = float(RHO_GRID[int(np.argmin(nll))] * w)
            out = (fh, fa, shift)
        cache[key] = out
        return out

    def rates(self, home: str, away: str, neutral: bool = False, odds: dict | None = None, date=None):
        ex = self.expert_rates(home, away, neutral, odds)
        if not ex:
            raise KeyError(f"No model can price {home} v {away} yet (no matches in the data).")
        lg_h, lg_a = self.league_of(home), self.league_of(away)
        same = lg_h == lg_a and lg_h != "other"        # a league game (any league, Botola included)
        scope = "dom" if same else "eur"
        w = self.state.weights(tuple(ex), scope)
        lam = math.exp(sum(w[k] * math.log(ex[k][0]) for k in ex))
        mu = math.exp(sum(w[k] * math.log(ex[k][1]) for k in ex))
        adj = 0.0
        if scope == "eur" and "market" not in ex:   # the market already prices both effects
            adj = self.supremacy_adjust(home, away, neutral, date)
            lam, mu = lam * math.exp(adj), mu * math.exp(-adj)
        lam_base, mu_base, shift = lam, mu, 0.0
        if same and lg_h in GOAL_LEAGUES:
            gh, ga = self.goal_factor(date)
            lam, mu = lam * gh, mu * ga
        elif same and lg_h in LEAGUE_CAL:
            gh, ga, shift = self.league_cal(lg_h, date)
            lam, mu = lam * gh, mu * ga
        base_rho = self.dc[lg_h].rho if "dc" in ex else (self.gdc.rho if self.gdc else -0.05)
        off = self.state.rho_offset_eur if scope == "eur" else self.state.rho_offset
        rho_base = float(np.clip(base_rho + off, -0.25, 0.25))
        rho = float(np.clip(rho_base + shift, -0.25, 0.25))
        return {"lam": lam, "mu": mu, "lam_base": lam_base, "mu_base": mu_base, "rho": rho, "rho_base": rho_base,
                "experts": ex, "weights": w,
                "w_dc": w.get("dc"), "dc": ex.get("dc"), "elo": ex.get("elo"),
                "league": self.league_of(home), "cross_league": not same, "scope": scope, "adjust": adj}

    def predict(self, home: str, away: str, neutral: bool = False, odds: dict | None = None, date=None) -> dict:
        self.ready()
        home, away = self.resolve(home), self.resolve(away)
        r = self.rates(home, away, neutral, odds, date)
        out = mk.all_markets(r["lam"], r["mu"], r["rho"])
        res = out["result"]
        out["incidents"] = ev.incident_markets(self.state.events, r["lam"], r["mu"], res["home"], res["away"])
        squads = pl.load_squads(SQUADS)
        out["scorers"] = {"home": pl.scorer_markets(home, r["lam"], r["mu"], squads),
                          "away": pl.scorer_markets(away, r["mu"], r["lam"], squads)}
        out["components"] = {k: r[k] for k in ("dc", "elo", "w_dc", "rho", "league", "cross_league", "experts", "weights", "scope", "adjust")}
        if odds:
            out["market_odds"] = odds
        out["teams"] = {"home": home, "away": away}
        out["context"] = self._context(home, away, r["league"])
        try:
            from . import teamstats
            out["season"] = {"home": teamstats.team_summary(self, home), "away": teamstats.team_summary(self, away)}
        except Exception:   # stats are a bonus; never block a prediction
            out["season"] = {}
        out["confidence"] = self._confidence(out)
        out["bold"] = self.bold_call(home, away, res)
        out["banker"] = self.banker(home, away, r["lam"], r["mu"], r["rho"])
        return out

    def banker_min(self) -> float:
        """80% by default. If the live bankers (30+ graded) hit less than 80%, demand more next time."""
        g = [p for p in self.state.predictions if p.get("graded") and not p.get("duplicate") and "banker_hit" in p]
        if len(g) >= 30 and np.mean([p["banker_hit"] for p in g]) < mk.BANKER_MIN:
            return 0.85
        return mk.BANKER_MIN

    def call_of(self, snap: dict | None) -> dict | None:
        """The one call for a logged game: its banker, or (older logs) rebuilt from the xG it logged pre-match."""
        if not snap:
            return None
        if snap.get("banker"):
            return snap["banker"]
        if snap.get("lam") and snap.get("mu"):
            b = mk.banker(mk.score_matrix(snap["lam"], snap["mu"], snap.get("rho", -0.05)), mk.BANKER_MIN)
            return {"key": b["key"], "p": b["p"], "meets": b["meets"], "rebuilt": True}
        return None

    def banker(self, home: str, away: str, lam: float, mu: float, rho: float) -> dict:
        b = mk.banker(mk.score_matrix(lam, mu, rho), self.banker_min())
        b["label"] = mk.banker_label(b["key"], home, away)
        return b

    def bold_call(self, home: str, away: str, result: dict) -> dict | None:
        """The brain backs the team the league table says is worse (by BOLD_GAP points per game or more).

        Backtest 2025-26 (130 such calls): brain right 42%, table pick right 30%, draws 28%."""
        if max(result, key=result.get) == "draw":
            return None
        try:
            from . import teamstats
            sh, sa = teamstats.team_summary(self, home), teamstats.team_summary(self, away)
        except Exception:
            return None
        if not sh or not sa or sh["league"] != sa["league"] or min(sh["p"], sa["p"]) < 5:
            return None
        side = "home" if result["home"] > result["away"] else "away"
        mine, theirs = (sh, sa) if side == "home" else (sa, sh)
        gap = theirs["ppg"] - mine["ppg"]
        if gap < BOLD_GAP:
            return None
        return {"side": side, "team": mine["team"], "against": theirs["team"], "gap": float(gap),
                "prob": float(result[side])}

    def _context(self, home, away, lg):
        ctx = {"form": {"home": self.form(home), "away": self.form(away)}}
        if lg in self.elo and self.elo[lg].has(home) and self.elo[lg].has(away):
            ctx["elo"] = {"home": self.elo[lg].ratings[home], "away": self.elo[lg].ratings[away]}
        dc = self.dc.get(lg)
        if dc and dc.has(home) and dc.has(away):
            i, j = dc.teams.index(home), dc.teams.index(away)
            ctx["ratings"] = {"home": {"attack": dc.att[i], "defence": dc.dfn[i]},
                              "away": {"attack": dc.att[j], "defence": dc.dfn[j]}}
        h2h = self.matches[((self.matches.home == home) & (self.matches.away == away)) |
                           ((self.matches.home == away) & (self.matches.away == home))].tail(6)
        ctx["h2h"] = [f"{r.date.date()} {r.home} {r.hg}-{r.ag} {r.away}" for r in h2h.itertuples()]
        return ctx

    def _confidence(self, out) -> dict:
        p = out["result"]
        top = max(p.values())
        entropy = -sum(v * math.log(v) for v in p.values() if v > 0) / math.log(3)
        bt = self.state.backtest.get("blend", {})
        label = "high" if top > 0.6 else "medium" if top > 0.45 else "low (open game)"
        return {"pick": max(p, key=p.get), "pick_prob": top, "uncertainty": entropy, "label": label,
                "model_backtest_accuracy": bt.get("accuracy")}

    def live(self, home: str, away: str, state: lv.LiveState, neutral: bool = False, odds: dict | None = None) -> dict:
        self.ready()
        home, away = self.resolve(home), self.resolve(away)
        r = self.rates(home, away, neutral, odds)
        out = lv.run(r["lam"], r["mu"], state)
        rem = out["remaining_fraction"]
        p = out["result"]
        out["incidents"] = ev.incident_markets(self.state.events, r["lam"], r["mu"], p["home"], p["away"], rem)
        squads = pl.load_squads(SQUADS)
        mins_left = max(state.end_minute() - state.minute, 0.5)
        out["scorers"] = {
            "home": pl.scorer_markets(home, out["remaining_xg"]["home"], out["remaining_xg"]["away"], squads, mins_left),
            "away": pl.scorer_markets(away, out["remaining_xg"]["away"], out["remaining_xg"]["home"], squads, mins_left),
        }
        out["teams"] = {"home": home, "away": away}
        out["pre_match"] = {"lam": r["lam"], "mu": r["mu"]}
        return out

    # ------------------------------------------------------------------ learning
    def _snapshot(self, home, away, league, date, odds: dict | None = None, neutral: bool = False) -> dict | None:
        try:
            r = self.rates(home, away, neutral, odds, date)
        except Exception:
            return None

        def probs(l, m, rho):
            mat = mk.score_matrix(l, m, rho)
            tot = np.add.outer(np.arange(mat.shape[0]), np.arange(mat.shape[0]))
            return mk.outcome_probs(mat), float(mat[tot >= 3].sum()), mk.pick_score(mat)[0], mk.top_scores(mat, 1)[0][0]
        pb, o25, top, mode = probs(r["lam"], r["mu"], r["rho"])
        p_exp = {k: probs(l, m, r["rho"])[0] for k, (l, m) in r["experts"].items()}
        model_keys = [k for k in r["experts"] if k != "market"]
        wm = self.state.weights(tuple(model_keys), r["scope"])
        lm = math.exp(sum(wm[k] * math.log(r["experts"][k][0]) for k in model_keys))
        mm = math.exp(sum(wm[k] * math.log(r["experts"][k][1]) for k in model_keys))
        if r["scope"] == "eur":
            a = self.supremacy_adjust(home, away, neutral, date)
            lm, mm = lm * math.exp(a), mm * math.exp(-a)
        snap = {"id": f"{date}|{home}|{away}", "league": league, "date": str(date)[:10], "home": home,
                "away": away, "lam": r["lam"], "mu": r["mu"], "lam_base": r["lam_base"], "mu_base": r["mu_base"],
                "rho_base": r["rho_base"],
                "rho": r["rho"], "p": pb, "p_experts": p_exp,
                "p_model": probs(lm, mm, r["rho"])[0], "p_over25": o25, "top_score": top, "mode_score": mode,
                "weights": r["weights"], "cross_league": r["cross_league"], "made_at": datetime.now().isoformat(timespec="seconds"), "graded": False}
        if odds:
            snap["market"] = {k: odds[k] for k in ("home", "draw", "away")}
            ms = mk.market_score(odds, r["rho"])
            if ms:
                snap["market_score"] = ms
        bold = self.bold_call(home, away, pb)
        if bold:
            snap["bold"] = bold["side"]
        b = mk.banker(mk.score_matrix(r["lam"], r["mu"], r["rho"]), self.banker_min())
        snap["banker"] = {"key": b["key"], "p": b["p"], "meets": b["meets"]}
        snap["safe"] = mk.safest(mk.score_matrix(r["lam"], r["mu"], r["rho"]))
        side = bold["side"] if bold and bold.get("side") in ("home", "away") else max(("home", "away"), key=lambda k: pb[k])
        snap["win"] = {"side": side, "p": pb[side], "bold": bool(bold)}
        mat = mk.score_matrix(r["lam"], r["mu"], r["rho"])
        snap["play"] = mk.best_play(mat)
        gh, ga = map(int, top.split("-"))
        snap["exact"] = {"score": top, "p": float(mat[gh, ga])}
        return snap

    def grade(self) -> list[dict]:
        """Grade logged predictions that now have results and learn from them."""
        st, h = self.state, self.state.hyper
        res_idx = {(str(r.date.date()), r.home, r.away): (r.hg, r.ag) for r in self.matches.itertuples()}
        by_pair = {(r.home, r.away, r.season): (r.hg, r.ag) for r in self.matches.itertuples()
                   if r.league not in EUROPE}
        season = self.matches.season.max()
        newly = []
        done = []
        for q in st.predictions:    # clean up pairs graded twice before this check existed
            if q["graded"] and not q.get("duplicate"):
                k = (q["home"], q["away"], pd.Timestamp(q["date"]))
                if any(k[:2] == d[:2] and abs((k[2] - d[2]).days) <= 3 for d in done):
                    q["duplicate"] = True
                else:
                    done.append(k)
        for q in st.predictions:    # graded before this check existed: flag predictions logged after the match
            if q["graded"] and not q.get("late") and is_late(q):
                q["late"] = True
        for q in st.predictions:    # graded before the call existed: rebuild it from the xG logged pre-match
            if q["graded"] and not q.get("duplicate") and "banker_hit" not in q and q.get("result"):
                call = self.call_of(q)
                if call:
                    hg_, ag_ = map(int, q["result"].split("-"))
                    q.update(banker=call, banker_hit=mk.banker_hit(call["key"], hg_, ag_))
        for p in st.predictions:
            if p["graded"]:
                continue
            day = pd.Timestamp(p["date"])
            if any((h_, a_) == (p["home"], p["away"]) and abs((d_ - day).days) <= 3 for h_, a_, d_ in done):
                p.update(graded=True, duplicate=True)   # same match logged twice: never count it twice
                continue
            score = res_idx.get((p["date"], p["home"], p["away"]))
            if score is None and p.get("league") not in EUROPE:
                score = by_pair.get((p["home"], p["away"], season))
            if score is None:
                continue
            hg, ag = score
            o = outcome_of(hg, ag)
            if is_late(p):
                p["late"] = True       # logged after the match was played: learn from it, never show it as a live call
            elif p.get("lam_base") and p.get("league") in GOAL_LEAGUES:
                if not st.goal_history:
                    st.goal_history = [list(h) for h in _goal_seed()]
                st.goal_history.append([p["date"], int(hg), int(ag), p["lam_base"], p["mu_base"]])
                st.goal_history = sorted(st.goal_history, key=lambda h: h[0])[-1500:]
            elif p.get("lam_base") and p.get("league") in LEAGUE_CAL:
                lh = st.league_history.setdefault(p["league"], [list(h) for h in _goal_seed(p["league"])])
                lh.append([p["date"], int(hg), int(ag), p["lam_base"], p["mu_base"], p.get("rho_base", p.get("rho", -0.05))])
                st.league_history[p["league"]] = sorted(lh, key=lambda h: h[0])[-600:]
            done.append((p["home"], p["away"], day))
            p.update(graded=True, result=f"{hg}-{ag}", outcome=o,
                     rps=rps(p["p"], o), logloss=logloss(p["p"], o), brier=brier(p["p"], o),
                     correct=max(p["p"], key=p["p"].get) == o, exact_hit=p["top_score"] == f"{hg}-{ag}",
                     o25_brier=(p["p_over25"] - (1.0 if hg + ag >= 3 else 0.0)) ** 2)
            call = self.call_of(p)
            if call:
                p["banker"] = call
                p["banker_hit"] = mk.banker_hit(call["key"], hg, ag)
            if p.get("safe"):
                p["safe_hit"] = mk.banker_hit(p["safe"]["key"], hg, ag)
            if p.get("win"):
                p["win_hit"] = o == p["win"]["side"]
            if p.get("play"):
                p["play_hit"] = mk.banker_hit(p["play"]["key"], hg, ag)
            pe = p.get("p_experts") or {k: p[f"p_{k}"] for k in ("dc", "elo") if f"p_{k}" in p}
            blend_ll = logloss(p["p"], o)
            # Hedge update with forgetting. Experts that couldn't price this match take the blend's
            # loss, so missing a match is neither rewarded nor punished.
            scope = "eur" if p.get("league") in EUROPE or p.get("cross_league") else "dom"
            L = st.losses(scope)
            for k in EXPERTS:
                L[k] = L[k] * h.hedge_decay + (logloss(pe[k], o) if k in pe else blend_ll)
            # Draw calibration: predicted more draws than happened -> raise rho (fewer draws)
            step = h.draw_lr * ((o == "draw") - p["p"]["draw"])
            if scope == "eur":
                st.rho_offset_eur = float(np.clip(st.rho_offset_eur - step, -0.25, 0.25))
            else:
                st.rho_offset = float(np.clip(st.rho_offset - step, -0.12, 0.12))
            newly.append(p)
        if newly:
            m = summarise(newly)
            m["date"] = datetime.now().isoformat(timespec="seconds")
            st.metrics_history.append(m)
            top = sorted(st.weights(MODEL_EXPERTS).items(), key=lambda kv: -kv[1])[:3]
            st.journal.append(f"{m['date']}: graded {m['n']} predictions, accuracy {m['accuracy']:.0%}, "
                              f"RPS {m['rps']:.3f}; most trusted: "
                              + ", ".join(f"{EXPERT_NAMES[k]} {v:.0%}" for k, v in top)
                              + f"; draw correction {st.rho_offset:+.3f}")
        return newly

    def log_prediction(self, snap: dict | None, refresh: bool = False) -> bool:
        """Log a pre-match prediction once per match. Sources can disagree on the date by a day
        (time zones, late kick-offs), so the same pairing within 3 days counts as the same match.

        refresh=True replaces the ungraded entry with this newer view. Only the live board passes it, and
        only for games its feed still shows as not started: the fixture list keeps a game until its result
        arrives, so refreshing from there could rewrite the call after kick-off."""
        if not snap:
            return False
        day = pd.Timestamp(snap["date"])
        for i, p in enumerate(self.state.predictions):
            if (p["home"], p["away"]) == (snap["home"], snap["away"]) and abs((pd.Timestamp(p["date"]) - day).days) <= 3:
                if refresh and not p.get("graded"):
                    # Until kick-off the newest view wins (lineups, fresh odds, the call). The first version froze
                    # the earliest snapshot, often a day old, so the call/slip/player fields never got logged.
                    # (date and id stay as first logged, so grading still finds the result the way it did before)
                    self.state.predictions[i] = {**p, **snap, "date": p["date"], "id": p.get("id", snap.get("id")),
                                                 "first_made_at": p.get("first_made_at", p.get("made_at"))}
                return False
        self.state.predictions.append(snap)
        return True

    def log_upcoming(self, per_league: int = 10, today: str | None = None) -> list[dict]:
        added = []
        today = today or str(datetime.now().date())
        for lg in self.leagues:
            # the fixture source can keep long-played games with missing results: logging those would
            # be a "prediction" made after the match (58 such entries slipped into the record in Dec 2026)
            fx = sorted([f for f in self.fixtures if f.league == lg and str(f.date)[:10] >= today],
                        key=lambda f: f.date)[:per_league]
            for f in fx:
                snap = self._snapshot(f.home, f.away, lg, f.date)
                if self.log_prediction(snap):
                    added.append(snap)
        return added

    def learn(self, refresh: bool = True) -> dict:
        self.log("🧠 Loading data...")
        self.load_data(refresh=refresh)
        self.log(f"   {len(self.matches)} matches, {len(self.fixtures)} upcoming fixtures")
        if not self.dc:
            self.fit()  # models as they were, to grade fairly
        graded = self.grade()
        self.log(f"📝 Graded {len(graded)} earlier predictions")
        self.fit(force=True)
        added = self.log_upcoming()
        self.log(f"🔮 Logged {len(added)} new pre-match predictions for grading later")
        self.state.save(self.state_path)
        return {"graded": graded, "added": added}

    def add_result(self, home: str, away: str, hg: int, ag: int, date: str | None = None):
        self.ready()
        home, away = self.resolve(home), self.resolve(away)
        row = pd.DataFrame([{"league": self.league_of(home), "season": self.matches.season.max(),
                             "date": pd.Timestamp(date or datetime.now().date()), "home": home, "away": away,
                             "hg": hg, "ag": ag, "hthg": None, "htag": None}])
        if MANUAL_RESULTS.exists():
            row = pd.concat([pd.read_csv(MANUAL_RESULTS, parse_dates=["date"]), row], ignore_index=True)
        row.to_csv(MANUAL_RESULTS, index=False)
        return home, away

    def log_events(self, counts: dict):
        ev.log_match(self.state.events, counts)
        self.state.save(self.state_path)

    def resolve_feed(self, name: str, top5_only: bool = False) -> str:
        from .feeds import ESPN_ALIASES, TOP5
        key = _fold(name).strip()
        teams = None
        if top5_only:
            top = self.matches[self.matches.league.isin(TOP5)]
            fx = {t for f in self.fixtures for t in (f.home, f.away)}
            teams = sorted(set(top.home) | set(top.away) | fx)
        return self.resolve(ESPN_ALIASES.get(key, name), cutoff=0.85, teams=teams)

    def sync_feed(self, matches) -> dict:
        """Store finished feed matches as results and learn incident rates from them (once per match)."""
        from .data import current_season_start, season_label
        rows, learned, unknown = [], 0, set()
        done = set(self.state.ingested)
        for m in matches:
            if m.state != "post" or "postponed" in m.status.lower() or "canceled" in m.status.lower():
                continue
            names = []
            for raw in (m.home, m.away):
                try:
                    names.append(self.resolve_feed(raw))
                except KeyError:       # brand-new team: learn it under the feed's name
                    names.append(raw); unknown.add(raw)
            home, away = names
            d = m.kickoff.date()
            rows.append({"league": m.league, "season": season_label(current_season_start(d)),
                         "date": pd.Timestamp(d), "home": home, "away": away,
                         "hg": m.home_goals, "ag": m.away_goals, "hthg": None, "htag": None})
            if m.id not in done:
                counts = {"red_card": m.count("red"), "yellow_cards": m.count("yellow"),
                          "penalty": m.count("penalty_goal") + m.count("penalty_miss")}
                corners = [m.stats.get(s_, {}).get("corners") for s_ in ("home", "away")]
                if all(c is not None for c in corners):
                    counts["corners"] = sum(corners)
                ev.log_match(self.state.events, counts)
                self.state.ingested.append(m.id); done.add(m.id); learned += 1
        if rows:
            new = pd.DataFrame(rows)
            if FEED_RESULTS.exists():
                new = pd.concat([pd.read_csv(FEED_RESULTS, parse_dates=["date"]), new], ignore_index=True)
            new.drop_duplicates(["home", "away", "season"], keep="last").to_csv(FEED_RESULTS, index=False)
        self.state.save(self.state_path)
        return {"results": len(rows), "incident_matches_learned": learned, "unknown_teams": sorted(unknown)}

    def replay(self, start: str, weeks: int = 10, refit_every: int = 1, callback=None) -> list[dict]:
        """Time-travel learning demo: live through past weeks as if they were the future.

        Each week the agent only sees results before that week, logs its predictions for the
        week's matches, then the results are revealed and it grades itself and adapts (Hedge
        weights + draw calibration) before moving on. Runs on a scratch copy of the state.
        """
        from .data import Fixture
        full = self.matches
        saved_state = self.state
        self.state = BrainState(hyper=saved_state.hyper, expert_loss=dict(saved_state.expert_loss),
                                expert_loss_eur=dict(saved_state.expert_loss_eur))
        t = pd.Timestamp(start)
        weekly = []
        try:
            for wk in range(weeks):
                end = t + pd.Timedelta(days=7)
                self.matches = full[full.date < t]
                if wk % refit_every == 0:
                    self.dc, self.elo = {}, {}
                    self.gdc = self.gelo = self.gxg = None
                    h = self.state.hyper
                    for lg in self.leagues:
                        df = self.matches[self.matches.league == lg]
                        if len(df) > 100:
                            self.dc[lg] = DixonColes(xi=h.xi, ridge=h.ridge).fit(df)
                            self.elo[lg] = Elo(k=h.elo_k, home_adv=h.elo_home).fit(df, xi=h.xi)
                week = full[(full.date >= t) & (full.date < end)]
                self.fixtures = [Fixture(r.league, str(r.date.date()), r.home, r.away) for r in week.itertuples()]
                self.log_upcoming(per_league=10_000, today=str(t.date()))
                self.matches = full[full.date < end]  # results revealed
                graded = self.grade()
                if graded:
                    s = summarise(graded)
                    s.update(week=str(t.date()), weight_dc=self.state.weight_dc(), rho_offset=self.state.rho_offset)
                    weekly.append(s)
                    if callback:
                        callback(s)
                t = end
        finally:
            self.matches = full
            replay_state, self.state = self.state, saved_state
            self.dc, self.elo = {}, {}
            self.fit()
        self.last_replay_state = replay_state
        return weekly

    # ------------------------------------------------------------------ evaluation + tuning
    @staticmethod
    def _team_league_from(df: pd.DataFrame) -> dict:
        tl = {}
        for r in df[~df.league.isin(EUROPE)][["league", "home", "away"]].itertuples(index=False):
            tl[r.home] = r.league; tl[r.away] = r.league
        return tl

    def backtest(self, seasons: int = 1, step_days: int = 21, hyper: Hyper | None = None,
                 leagues=None, use_global: bool = True) -> dict:
        """Walk-forward: every `step_days`, refit on data strictly before the window, predict it.

        Scores each expert, the old two-expert blend and the full blend on domestic matches, and
        the global experts on European-cup matches. Blend weights are cross-fitted (fit on one
        half of the matches, scored on the other) so the reported gain is out-of-sample.
        """
        h = hyper or self.state.hyper
        leagues = leagues or self.leagues
        dom_all = self.matches[self.matches.league.isin(leagues)]
        all_seasons = sorted(dom_all.season.unique())
        test_seasons = [s_ for s_ in all_seasons if (dom_all.season == s_).sum() > 100][-seasons - 1:-1] \
            or all_seasons[-1:]
        test = self.matches[self.matches.season.isin(test_seasons) &
                            (self.matches.league.isin(leagues) |
                             (self.matches.league.isin(EUROPE + ("mar.1",)) & use_global))]
        recs = []
        t, end = test.date.min(), test.date.max()
        while t <= end:
            window = test[(test.date >= t) & (test.date < t + pd.Timedelta(days=step_days))]
            train = self.matches[self.matches.date < t]
            t += pd.Timedelta(days=step_days)
            if window.empty or len(train) < 500:
                continue
            gdc = gelo = gxg = None
            if use_global:
                tl = self._team_league_from(train)
                saved, self._team_league = getattr(self, "_team_league", None), tl
                gdc, gelo = self._fit_global(train, ref=window.date.min())
                if not self.stats.empty:
                    gxg = self._fit_perf(self.stats[self.stats.date < window.date.min()], ref=window.date.min())
                self._team_league = saved
            local = {}
            for lg in leagues:
                tr = train[train.league == lg]
                if len(tr) > 200 and (window.league == lg).any():
                    local[lg] = (DixonColes(xi=h.xi, ridge=h.ridge).fit(tr, ref=window.date.min()),
                                 Elo(k=h.elo_k, home_adv=h.elo_home).fit(tr, xi=h.xi))
            for r in window.itertuples():
                ex, rho = {}, None
                if r.league in local:
                    dc, elo = local[r.league]
                    if dc.has(r.home) and dc.has(r.away) and elo.has(r.home) and elo.has(r.away):
                        ex["dc"] = dc.rates(r.home, r.away); ex["elo"] = elo.rates(r.home, r.away); rho = dc.rho
                if gdc is not None and gdc.has(r.home) and gdc.has(r.away):
                    ex["gdc"] = gdc.rates(r.home, r.away, bool(r.neutral))
                    rho = gdc.rho if rho is None else rho
                if gelo is not None and gelo.has(r.home) and gelo.has(r.away):
                    ex["gelo"] = gelo.rates(r.home, r.away, bool(r.neutral))
                if gxg is not None and gxg.has(r.home) and gxg.has(r.away):
                    ex["gxg"] = gxg.rates(r.home, r.away, bool(r.neutral))
                if not ex:
                    continue
                kind = "eur" if r.league in EUROPE else "mar" if r.league == "mar.1" else "dom"
                ref = train[train.league.isin(EUROPE)].tail(600) if kind == "eur" else train[train.league == r.league].tail(760)
                bp = {"home": (ref.hg > ref.ag).mean(), "draw": (ref.hg == ref.ag).mean(), "away": (ref.hg < ref.ag).mean()}
                recs.append({"ex": ex, "rho": rho, "hg": r.hg, "ag": r.ag, "kind": kind, "base": bp,
                             "date": r.date, "home": r.home, "away": r.away, "league": r.league,
                             "neutral": bool(r.neutral),
                             "sup": self.supremacy_adjust(r.home, r.away, bool(r.neutral), r.date) if kind == "eur" else 0.0})

        self._last_recs = recs
        out = {"test_seasons": list(test_seasons)}
        o_of = lambda r: outcome_of(r["hg"], r["ag"])
        for kind, keys in (("dom", MODEL_EXPERTS), ("eur", EUROPE_EXPERTS), ("mar", ("gdc", "gelo"))):
            rs = [r for r in recs if r["kind"] == kind]
            if not rs:
                continue
            res = {"base": summarise([{"rps": rps(r["base"], o_of(r)), "logloss": logloss(r["base"], o_of(r)),
                                       "brier": brier(r["base"], o_of(r)), "correct": o_of(r) == "home"} for r in rs])}
            for k in keys:
                sub = [r for r in rs if k in r["ex"]]
                if sub:
                    res[k] = summarise([self._row(mk.score_matrix(*r["ex"][k], r["rho"]), r["hg"], r["ag"]) for r in sub])
            full = [r for r in rs if all(k in r["ex"] for k in keys if k in res)]
            ks = [k for k in keys if k in res]
            blends = {"blend": ks}
            if kind == "dom":
                blends["blend_local"] = ["dc", "elo"]
            for name, bk in blends.items():
                rows_cf = []
                h2 = len(full) // 2   # cross-fit on time halves: weights from one half, scored on the other
                for fit_rs, test_rs in ((full[:h2], full[h2:]), (full[h2:], full[:h2])):
                    w = self._opt_weights(fit_rs, bk)
                    off = self._opt_rho_offset(fit_rs, w) if kind == "eur" else 0.0
                    rows_cf += [self._row(self._blend_matrix(r, w, off), r["hg"], r["ag"]) for r in test_rs]
                res[name] = summarise(rows_cf)
                res[name + "_weights"] = self._opt_weights(full, bk)
                if kind == "eur" and name == "blend":
                    res["rho_offset"] = self._opt_rho_offset(full, res[name + "_weights"])
                if name == "blend":
                    res["calibration"] = calibration(rows_cf)
            out[kind] = res
        # flat keys kept for the CLI / board / tune
        dom = out.get("dom", {})
        for k in ("base", "dc", "elo", "gdc", "gelo", "gxg", "blend", "blend_local", "calibration"):
            if k in dom:
                out[k] = dom[k]
        out["weights"] = dom.get("blend_weights", {})
        out["weights_eur"] = out.get("eur", {}).get("blend_weights", {})
        out["rho_eur"] = out.get("eur", {}).get("rho_offset", 0.0)
        out["best_blend_weight_dc"] = dom.get("blend_local_weights", {}).get("dc", 0.5)
        return out

    @staticmethod
    def _blend_matrix(r, w, rho_offset: float = 0.0):
        sup = r.get("sup", 0.0)
        l = math.exp(sum(w[k] * math.log(r["ex"][k][0]) for k in w) + sup)
        m = math.exp(sum(w[k] * math.log(r["ex"][k][1]) for k in w) - sup)
        return mk.score_matrix(l, m, float(np.clip(r["rho"] + rho_offset, -0.25, 0.25)))

    @staticmethod
    def _opt_rho_offset(rs, w) -> float:
        """Draw correction (added to rho) that minimises log loss on the given records."""
        keys = list(w)
        S = np.array([r.get("sup", 0.0) for r in rs])
        L = np.exp(np.log([[r["ex"][k][0] for k in keys] for r in rs]) @ np.array([w[k] for k in keys]) + S)
        M = np.exp(np.log([[r["ex"][k][1] for k in keys] for r in rs]) @ np.array([w[k] for k in keys]) - S)
        rho = np.array([r["rho"] for r in rs])
        idx = np.array([OUTCOMES.index(outcome_of(r["hg"], r["ag"])) for r in rs])
        grid = np.arange(-0.10, 0.2501, 0.025)
        ll = [-np.mean(np.log(mk.outcome_probs_vec(L, M, np.clip(rho + o, -0.25, 0.25))[np.arange(len(idx)), idx]))
              for o in grid]
        return float(grid[int(np.argmin(ll))])

    @staticmethod
    def _opt_weights(rs, keys, shrink: float = 0.01) -> dict:
        """Blend weights (softmax) that minimise log loss on the given records.

        A KL penalty pulls them toward equal weights: experts that look better on one stretch
        of matches rarely stay better, and unregularised weights lost out of sample."""
        from scipy.optimize import minimize
        keys = list(keys)
        if len(keys) == 1 or not rs:
            return {k: 1 / len(keys) for k in keys}
        L = np.log([[r["ex"][k][0] for k in keys] for r in rs]); M = np.log([[r["ex"][k][1] for k in keys] for r in rs])
        rho = np.array([r["rho"] for r in rs])
        S = np.array([r.get("sup", 0.0) for r in rs])
        idx = np.array([OUTCOMES.index(outcome_of(r["hg"], r["ag"])) for r in rs])

        def loss(z):
            w = np.exp(z - z.max()); w /= w.sum()
            p = mk.outcome_probs_vec(np.exp(L @ w + S), np.exp(M @ w - S), rho)
            return (-np.mean(np.log(np.clip(p[np.arange(len(idx)), idx], 1e-9, None)))
                    + shrink * float(np.sum(w * np.log(w * len(keys) + 1e-12))))
        z = minimize(loss, np.zeros(len(keys)), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-7}).x
        w = np.exp(z - z.max()); w /= w.sum()
        return {k: float(v) for k, v in zip(keys, w)}

    @staticmethod
    def _row(mat, hg, ag):
        p = mk.outcome_probs(mat)
        o = outcome_of(hg, ag)
        tot = np.add.outer(np.arange(mat.shape[0]), np.arange(mat.shape[0]))
        o25 = float(mat[tot >= 3].sum())
        return {"rps": rps(p, o), "logloss": logloss(p, o), "brier": brier(p, o), "p": p, "outcome": o,
                "correct": max(p, key=p.get) == o, "exact_hit": mk.pick_score(mat)[0] == f"{hg}-{ag}",
                "mode_hit": mk.top_scores(mat, 1)[0][0] == f"{hg}-{ag}",
                "o25_brier": (o25 - (1.0 if hg + ag >= 3 else 0.0)) ** 2}

    def seed_hedge(self, weights: dict, scope: str = "dom"):
        """Set Hedge losses so current trust equals the backtest's best blend (market starts average)."""
        if not weights:
            return
        eta = self.state.hyper.hedge_eta
        w = {k: min(max(v, 0.01), 0.99) for k, v in weights.items()}
        loss = {k: -math.log(v) / eta for k, v in w.items()}
        mean = float(np.mean(list(loss.values())))
        L = self.state.losses(scope)
        L.clear(); L.update({k: loss.get(k, mean) for k in EXPERTS})

    def tune(self, leagues=None, quick: bool = False) -> dict:
        """Grid-search hyperparameters by walk-forward RPS, then set the Hedge prior to the best blend."""
        self.ready()
        leagues = leagues or self.leagues
        base = self.state.hyper
        grid_dc = [(xi, ridge) for xi in ((0.0012, 0.0019, 0.003) if not quick else (0.0019, 0.003))
                   for ridge in ((1.0, 2.0, 4.0) if not quick else (2.0,))]
        best, best_score = None, float("inf")
        for xi, ridge in grid_dc:
            h = Hyper(**{**asdict(base), "xi": xi, "ridge": ridge})
            r = self.backtest(hyper=h, leagues=leagues, step_days=28, use_global=False)
            score = r["dc"]["rps"]
            self.log(f"   xi={xi:<7} ridge={ridge:<4} -> Dixon-Coles RPS {score:.4f}")
            if score < best_score:
                best, best_score = h, score
        for k in ((15.0, 20.0, 30.0) if not quick else (20.0, 30.0)):
            h = Hyper(**{**asdict(best), "elo_k": k})
            r = self.backtest(hyper=h, leagues=leagues, step_days=28, use_global=False)
            self.log(f"   elo_k={k:<5} -> Elo RPS {r['elo']['rps']:.4f}, blend RPS {r['blend']['rps']:.4f}")
            if r["blend"]["rps"] < best_score:
                best, best_score = h, r["blend"]["rps"]
        self.log("   full backtest with the global experts...")
        best_r = self.backtest(hyper=best, leagues=leagues, step_days=28)
        self.state.hyper = best
        self.seed_hedge(best_r["weights"])
        self.seed_hedge(best_r.get("weights_eur", {}), "eur")
        self.state.backtest = best_r
        self.state.journal.append(f"{datetime.now().isoformat(timespec='seconds')}: tuned -> {asdict(best)}, "
                                  f"blend RPS {best_r['blend']['rps']:.4f}")
        self.state.save(self.state_path)
        self.fit(force=True)
        return best_r
