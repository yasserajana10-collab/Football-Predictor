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
from .models import DixonColes, Elo

STATE_PATH = DATA_DIR / "brain.json"
MODEL_CACHE = DATA_DIR / "models.pkl"
MANUAL_RESULTS = DATA_DIR / "manual_results.csv"
FEED_RESULTS = DATA_DIR / "feed_results.csv"
SQUADS = DATA_DIR / "squads.json"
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
    rho_offset: float = 0.0
    events: dict = field(default_factory=ev.default_state)
    predictions: list = field(default_factory=list)
    metrics_history: list = field(default_factory=list)
    journal: list = field(default_factory=list)
    backtest: dict = field(default_factory=dict)
    ingested: list = field(default_factory=list)

    def weight_dc(self) -> float:
        eta = self.hyper.hedge_eta
        a, b = -eta * self.expert_loss["dc"], -eta * self.expert_loss["elo"]
        m = max(a, b)
        return math.exp(a - m) / (math.exp(a - m) + math.exp(b - m))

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
        self.matches = pd.DataFrame()
        self.fixtures = []
        self.dc: dict[str, DixonColes] = {}
        self.elo: dict[str, Elo] = {}
        self.quiet = quiet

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
        return self

    def _fingerprint(self) -> str:
        h = self.state.hyper
        key = f"{len(self.matches)}|{self.matches.date.max()}|{h.xi}|{h.ridge}|{h.elo_k}|{h.elo_home}|{self.leagues}"
        return hashlib.md5(key.encode()).hexdigest()

    def fit(self, force: bool = False):
        fp = self._fingerprint()
        if not force and MODEL_CACHE.exists():
            try:
                cached = pickle.loads(MODEL_CACHE.read_bytes())
                if cached["fp"] == fp:
                    self.dc, self.elo = cached["dc"], cached["elo"]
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
        MODEL_CACHE.write_bytes(pickle.dumps({"fp": fp, "dc": self.dc, "elo": self.elo}))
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

    def resolve(self, name: str, cutoff: float = 0.5) -> str:
        teams = self.all_teams()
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
        rows = self.matches[(self.matches.home == team) | (self.matches.away == team)]
        return rows.iloc[-1].league

    def form(self, team: str, n: int = 5) -> str:
        rows = self.matches[(self.matches.home == team) | (self.matches.away == team)].tail(n)
        out = ""
        for r in rows.itertuples():
            gf, ga = (r.hg, r.ag) if r.home == team else (r.ag, r.hg)
            out += "W" if gf > ga else "D" if gf == ga else "L"
        return out

    # ------------------------------------------------------------------ core prediction
    def rates(self, home: str, away: str, neutral: bool = False, league: str | None = None):
        lg = league or self.league_of(home)
        lg_away = self.league_of(away)
        dc, elo = self.dc.get(lg), self.elo.get(lg)
        same_league = lg == lg_away and dc is not None and dc.has(home) and dc.has(away)
        if not same_league:
            # Cross-league: use each team's own league model vs a league-average opponent.
            lh, _ = self._vs_average(home, neutral, True)
            _, la = self._vs_average(away, neutral, False)
            return {"lam": lh, "mu": la, "rho": -0.05 + self.state.rho_offset, "w_dc": None,
                    "dc": None, "elo": None, "league": lg, "cross_league": True}
        l_dc, m_dc = dc.rates(home, away, neutral)
        l_el, m_el = elo.rates(home, away, neutral)
        w = self.state.weight_dc()
        lam = math.exp(w * math.log(l_dc) + (1 - w) * math.log(l_el))
        mu = math.exp(w * math.log(m_dc) + (1 - w) * math.log(m_el))
        rho = float(np.clip(dc.rho + self.state.rho_offset, -0.25, 0.25))
        return {"lam": lam, "mu": mu, "rho": rho, "w_dc": w, "dc": (l_dc, m_dc), "elo": (l_el, m_el),
                "league": lg, "cross_league": False}

    def _vs_average(self, team, neutral, is_home):
        lg = self.league_of(team)
        dc = self.dc[lg]
        i = dc.teams.index(team)
        hm = 0 if neutral else dc.home
        if is_home:
            return math.exp(dc.intercept + hm + dc.att[i]), math.exp(dc.intercept - dc.dfn[i])
        return math.exp(dc.intercept + hm - dc.dfn[i]), math.exp(dc.intercept + dc.att[i])

    def predict(self, home: str, away: str, neutral: bool = False) -> dict:
        self.ready()
        home, away = self.resolve(home), self.resolve(away)
        r = self.rates(home, away, neutral)
        out = mk.all_markets(r["lam"], r["mu"], r["rho"])
        res = out["result"]
        out["incidents"] = ev.incident_markets(self.state.events, r["lam"], r["mu"], res["home"], res["away"])
        squads = pl.load_squads(SQUADS)
        out["scorers"] = {"home": pl.scorer_markets(home, r["lam"], r["mu"], squads),
                          "away": pl.scorer_markets(away, r["mu"], r["lam"], squads)}
        out["components"] = {k: r[k] for k in ("dc", "elo", "w_dc", "rho", "league", "cross_league")}
        out["teams"] = {"home": home, "away": away}
        out["context"] = self._context(home, away, r["league"])
        out["confidence"] = self._confidence(out)
        return out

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

    def live(self, home: str, away: str, state: lv.LiveState, neutral: bool = False) -> dict:
        self.ready()
        home, away = self.resolve(home), self.resolve(away)
        r = self.rates(home, away, neutral)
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
    def _snapshot(self, home, away, league, date) -> dict | None:
        try:
            r = self.rates(home, away)
        except Exception:
            return None
        if r["cross_league"]:
            return None
        def probs(l, m, rho):
            mat = mk.score_matrix(l, m, rho)
            o = mk.outcome_probs(mat)
            tot = np.add.outer(np.arange(mat.shape[0]), np.arange(mat.shape[0]))
            return o, float(mat[tot >= 3].sum()), mk.top_scores(mat, 1)[0][0]
        pb, o25, top = probs(r["lam"], r["mu"], r["rho"])
        pdc, _, _ = probs(*r["dc"], r["rho"])
        pel, _, _ = probs(*r["elo"], r["rho"])
        return {"id": f"{date}|{home}|{away}", "league": league, "date": str(date)[:10], "home": home,
                "away": away, "lam": r["lam"], "mu": r["mu"], "p": pb, "p_dc": pdc, "p_elo": pel,
                "p_over25": o25, "top_score": top, "w_dc": r["w_dc"],
                "made_at": datetime.now().isoformat(timespec="seconds"), "graded": False}

    def grade(self) -> list[dict]:
        """Grade logged predictions that now have results and learn from them."""
        st, h = self.state, self.state.hyper
        res_idx = {(str(r.date.date()), r.home, r.away): (r.hg, r.ag) for r in self.matches.itertuples()}
        by_pair = {(r.home, r.away, r.season): (r.hg, r.ag) for r in self.matches.itertuples()}
        season = self.matches.season.max()
        newly = []
        for p in st.predictions:
            if p["graded"]:
                continue
            score = res_idx.get((p["date"], p["home"], p["away"])) or by_pair.get((p["home"], p["away"], season))
            if score is None:
                continue
            hg, ag = score
            o = outcome_of(hg, ag)
            p.update(graded=True, result=f"{hg}-{ag}", outcome=o,
                     rps=rps(p["p"], o), logloss=logloss(p["p"], o), brier=brier(p["p"], o),
                     correct=max(p["p"], key=p["p"].get) == o, exact_hit=p["top_score"] == f"{hg}-{ag}",
                     o25_brier=(p["p_over25"] - (1.0 if hg + ag >= 3 else 0.0)) ** 2)
            # Hedge update (with forgetting, so the agent adapts if one expert goes cold)
            for k, key in (("dc", "p_dc"), ("elo", "p_elo")):
                st.expert_loss[k] = st.expert_loss[k] * h.hedge_decay + logloss(p[key], o)
            # Draw calibration: predicted more draws than happened -> raise rho (fewer draws)
            st.rho_offset = float(np.clip(st.rho_offset - h.draw_lr * ((o == "draw") - p["p"]["draw"]), -0.12, 0.12))
            newly.append(p)
        if newly:
            m = summarise(newly)
            m["date"] = datetime.now().isoformat(timespec="seconds")
            st.metrics_history.append(m)
            st.journal.append(f"{m['date']}: graded {m['n']} predictions, accuracy {m['accuracy']:.0%}, "
                              f"RPS {m['rps']:.3f}; trust in Dixon-Coles now {st.weight_dc():.0%}, "
                              f"draw correction {st.rho_offset:+.3f}")
        return newly

    def log_upcoming(self, per_league: int = 10) -> list[dict]:
        known = {p["id"] for p in self.state.predictions}
        added = []
        for lg in self.leagues:
            fx = sorted([f for f in self.fixtures if f.league == lg], key=lambda f: f.date)[:per_league]
            for f in fx:
                snap = self._snapshot(f.home, f.away, lg, f.date)
                if snap and snap["id"] not in known:
                    self.state.predictions.append(snap)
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

    def resolve_feed(self, name: str) -> str:
        from .feeds import ESPN_ALIASES
        key = _fold(name).strip()
        return self.resolve(ESPN_ALIASES.get(key, name), cutoff=0.85)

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
        self.state = BrainState(hyper=saved_state.hyper, expert_loss=dict(saved_state.expert_loss))
        t = pd.Timestamp(start)
        weekly = []
        try:
            for wk in range(weeks):
                end = t + pd.Timedelta(days=7)
                self.matches = full[full.date < t]
                if wk % refit_every == 0:
                    self.dc, self.elo = {}, {}
                    h = self.state.hyper
                    for lg in self.leagues:
                        df = self.matches[self.matches.league == lg]
                        if len(df) > 100:
                            self.dc[lg] = DixonColes(xi=h.xi, ridge=h.ridge).fit(df)
                            self.elo[lg] = Elo(k=h.elo_k, home_adv=h.elo_home).fit(df, xi=h.xi)
                week = full[(full.date >= t) & (full.date < end)]
                self.fixtures = [Fixture(r.league, str(r.date.date()), r.home, r.away) for r in week.itertuples()]
                self.log_upcoming(per_league=10_000)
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
    def backtest(self, seasons: int = 1, step_days: int = 21, hyper: Hyper | None = None,
                 leagues=None) -> dict:
        """Walk-forward: refit every `step_days` on data strictly before the window, predict it."""
        h = hyper or self.state.hyper
        leagues = leagues or self.leagues
        rows = {"dc": [], "elo": [], "blend": [], "base": []}
        lam_store = []
        all_seasons = sorted(self.matches.season.unique())
        test_seasons = [s for s in all_seasons if (self.matches.season == s).sum() > 100][-seasons - 1:-1] \
            or all_seasons[-1:]
        for lg in leagues:
            df = self.matches[self.matches.league == lg]
            test = df[df.season.isin(test_seasons)]
            if test.empty:
                continue
            start, end = test.date.min(), test.date.max()
            t = start
            while t <= end:
                train = df[df.date < t]
                window = test[(test.date >= t) & (test.date < t + pd.Timedelta(days=step_days))]
                t += pd.Timedelta(days=step_days)
                if window.empty or len(train) < 200:
                    continue
                dc = DixonColes(xi=h.xi, ridge=h.ridge).fit(train, ref=window.date.min())
                elo = Elo(k=h.elo_k, home_adv=h.elo_home).fit(train, xi=h.xi)
                base = train.tail(760)
                bp = {"home": (base.hg > base.ag).mean(), "draw": (base.hg == base.ag).mean(),
                      "away": (base.hg < base.ag).mean()}
                for r in window.itertuples():
                    if not (dc.has(r.home) and dc.has(r.away) and elo.has(r.home) and elo.has(r.away)):
                        continue
                    o = outcome_of(r.hg, r.ag)
                    ld, md = dc.rates(r.home, r.away); le, me = elo.rates(r.home, r.away)
                    lam_store.append((ld, md, le, me, dc.rho, r.hg, r.ag))
                    for name, (l, m) in (("dc", (ld, md)), ("elo", (le, me))):
                        mat = mk.score_matrix(l, m, dc.rho)
                        rows[name].append(self._row(mat, r.hg, r.ag))
                    rows["base"].append({"rps": rps(bp, o), "logloss": logloss(bp, o), "brier": brier(bp, o),
                                         "correct": o == "home"})
        # best static blend weight on the stored rates
        best_w, best_ll = 0.5, float("inf")
        for w in np.linspace(0, 1, 11):
            ll = 0.0
            for ld, md, le, me, rho, hg, ag in lam_store:
                l = math.exp(w * math.log(ld) + (1 - w) * math.log(le))
                m = math.exp(w * math.log(md) + (1 - w) * math.log(me))
                ll += logloss(mk.outcome_probs(mk.score_matrix(l, m, rho)), outcome_of(hg, ag))
            if ll < best_ll:
                best_w, best_ll = w, ll
        for ld, md, le, me, rho, hg, ag in lam_store:
            l = math.exp(best_w * math.log(ld) + (1 - best_w) * math.log(le))
            m = math.exp(best_w * math.log(md) + (1 - best_w) * math.log(me))
            rows["blend"].append(self._row(mk.score_matrix(l, m, rho), hg, ag))
        out = {k: summarise(v) for k, v in rows.items()}
        out["calibration"] = calibration(rows["blend"])
        out["best_blend_weight_dc"] = best_w
        out["test_seasons"] = list(test_seasons)
        return out

    @staticmethod
    def _row(mat, hg, ag):
        p = mk.outcome_probs(mat)
        o = outcome_of(hg, ag)
        tot = np.add.outer(np.arange(mat.shape[0]), np.arange(mat.shape[0]))
        o25 = float(mat[tot >= 3].sum())
        return {"rps": rps(p, o), "logloss": logloss(p, o), "brier": brier(p, o), "p": p, "outcome": o,
                "correct": max(p, key=p.get) == o, "exact_hit": mk.top_scores(mat, 1)[0][0] == f"{hg}-{ag}",
                "o25_brier": (o25 - (1.0 if hg + ag >= 3 else 0.0)) ** 2}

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
            r = self.backtest(hyper=h, leagues=leagues, step_days=28)
            score = r["dc"]["rps"]
            self.log(f"   xi={xi:<7} ridge={ridge:<4} -> Dixon-Coles RPS {score:.4f}")
            if score < best_score:
                best, best_score = h, score
        for k in ((15.0, 20.0, 30.0) if not quick else (20.0, 30.0)):
            h = Hyper(**{**asdict(best), "elo_k": k})
            r = self.backtest(hyper=h, leagues=leagues, step_days=28)
            self.log(f"   elo_k={k:<5} -> Elo RPS {r['elo']['rps']:.4f}, blend RPS {r['blend']['rps']:.4f}")
            if r["blend"]["rps"] < best_score:
                best, best_score, best_r = h, r["blend"]["rps"], r
        if "best_r" not in locals():
            best_r = self.backtest(hyper=best, leagues=leagues, step_days=28)
        self.state.hyper = best
        # Seed Hedge so that its weight equals the best static blend from the backtest.
        w = min(max(best_r["best_blend_weight_dc"], 0.02), 0.98)
        diff = math.log(w / (1 - w)) / best.hedge_eta
        self.state.expert_loss = {"dc": 0.0, "elo": diff}
        self.state.backtest = best_r
        self.state.journal.append(f"{datetime.now().isoformat(timespec='seconds')}: tuned -> {asdict(best)}, "
                                  f"blend RPS {best_r['blend']['rps']:.4f}")
        self.state.save(self.state_path)
        self.fit(force=True)
        return best_r
