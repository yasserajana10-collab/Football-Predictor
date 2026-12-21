"""Live board: live matches, upcoming fixtures and recent results with the brain's predictions."""
from __future__ import annotations

import html
import json
import itertools
import math
from datetime import datetime, timezone

import numpy as np

from . import live as lv
from . import markets as mk
from . import playerdata as pdm
from .data import LEAGUES

E = html.escape
LEAGUE_SHORT = {"en.1": "Premier League", "de.1": "Bundesliga", "es.1": "La Liga", "it.1": "Serie A", "fr.1": "Ligue 1",
                "ucl": "Champions League", "uel": "Europa League", "uecl": "Conference League", "mar.1": "Botola Pro",
                "cafcl": "CAF Champions League", "cafcc": "CAF Confederation Cup"}


def _logged(brain, home, away):
    for p in reversed(brain.state.predictions):     # the same entry the grading counts (never a duplicate)
        if p["home"] == home and p["away"] == away and not p.get("duplicate"):
            return p
    return None


# The Claude analyst page (analyst/): Claude researches the game and reasons out a prediction. It lives on
# claude.ai, so only people the owner shares it with can open it.
ANALYST_URL = "https://claude.ai/artifact/HfUiFN8bV1ZdL4KmAkiYwL"
ANALYST_LINK = (f'<a href="{ANALYST_URL}" target="_blank" rel="noopener" '
                'title="Claude researches the live game and team news, then reasons out a prediction (opens claude.ai)">'
                '🧠 Claude analyst ↗</a>')


def build(brain, matches, log_predictions: bool = True) -> dict:
    """Turn feed matches into board entries with predictions. Logs pre-match forecasts for grading."""
    from .world import canon
    live, upcoming, finished, problems = [], [], [], []
    known = set(brain.all_teams())
    try:
        rosters = pdm.prefetch([m for m in matches if m.state == "pre"])
    except Exception:       # player data is a bonus; the board must never depend on it
        rosters = {}
    try:
        lineups = pdm.prefetch_lineups([m for m in matches if m.state == "pre"])
    except Exception:
        lineups = {}
    for m in matches:
        home, away = canon(brain, m, "home", m.league), canon(brain, m, "away", m.league)
        if home not in known or away not in known:
            problems.append(f"{m.home} v {m.away}: no match data for this team yet")
            continue
        base = {"id": m.id, "league": m.league, "league_name": LEAGUE_SHORT.get(m.league, m.league),
                "kickoff": m.kickoff.isoformat(), "home": home, "away": away, "status": m.status,
                "feed_home": m.home, "feed_away": m.away, "market": _market(m.odds)}
        try:
            if m.state == "in":
                m.stats = {"home": {}, "away": {}, **(m.stats or {})}
                st = lv.LiveState(minute=m.minute, home_goals=m.home_goals, away_goals=m.away_goals,
                                  home_reds=m.home_reds, away_reds=m.away_reds,
                                  home_shots=_i(m.stats["home"].get("shots")), away_shots=_i(m.stats["away"].get("shots")),
                                  home_sot=_i(m.stats["home"].get("sot")), away_sot=_i(m.stats["away"].get("sot")))
                if "half" in m.status.lower() and "time" in m.status.lower():
                    st.minute = 45
                p = brain.live(home, away, st, m.neutral)
                pre = _logged(brain, home, away)
                live.append({**base, "minute": st.minute, "score": [m.home_goals, m.away_goals],
                             "result": p["result"], "top_scores": p["exact_scores"][:4], "pick_score": p["pick_score"],
                             "next_goal": p["next_goal"], "goal_next_10": p["goal_next_10"],
                             "over": {k: v["over"] for k, v in p["over_under"].items()},
                             "btts": p["btts"]["yes"], "remaining_xg": p["remaining_xg"],
                             "pre_result": pre["p"] if pre else None, "stats": m.stats,
                             "pre_score": pre["top_score"] if pre else None,
                             "incidents": [vars(i) for i in m.incidents], "call": live_call(brain, pre, p.get("matrix"), home, away),
                             "_pred": p, "_live": True})
            elif m.state == "pre":
                p = brain.predict(home, away, m.neutral, odds=m.odds, date=m.kickoff)
                lam_, mu_ = p["expected_goals"]["home"], p["expected_goals"]["away"]
                lu = lineups.get(m.id) or {}
                th = pdm.player_table(rosters.get((m.league, m.home_id), []), lam_, mu_, lu.get("home"))
                ta = pdm.player_table(rosters.get((m.league, m.away_id), []), mu_, lam_, lu.get("away"))
                if th or ta:
                    p["scorers"] = {"home": th or p["scorers"]["home"], "away": ta or p["scorers"]["away"]}
                players, special = _player_picks(home, away, th, ta), _special(p, home, away, th, ta)
                snap_ = brain._snapshot(home, away, m.league, m.kickoff.date(), odds=m.odds, neutral=m.neutral)
                if snap_ and players:
                    snap_["players"] = {**players, "lineups": bool(lu)}
                    snap_["special"] = {k: special[k] for k in ("label", "p", "side", "player") if k in special}
                if log_predictions:
                    brain.log_prediction(snap_, refresh=True)
                upcoming.append({**base, "result": p["result"], "xg": p["expected_goals"],
                                 "top_scores": p["exact_scores"][:3], "pick_score": p["pick_score"], "over25": p["over_under"]["2.5"]["over"],
                                 "btts": p["btts"]["yes"], "first_goal": p["first_goal"],
                                 "confidence": p["confidence"]["label"], "form": p["context"]["form"],
                                 "var": p["incidents"]["var"]["any_overturn"],
                                 "penalty": p["incidents"]["penalty"]["any"],
                                 "trust": p["components"]["weights"], "pre_result": p["result"],
                                 "pre_score": p["pick_score"][0], "bold": p.get("bold"), "banker": p["banker"],
                                 "safe": {"label": mk.banker_label(snap_["safe"]["key"], home, away), "p": snap_["safe"]["p"]},
                                 "win": snap_["win"],
                                 "play": {"label": mk.banker_label(snap_["play"]["key"], home, away), "p": snap_["play"]["p"]},
                                 "exact": snap_["exact"], "market_score": snap_.get("market_score"), "alts": play_alternatives(p["matrix"], home, away, th, ta),
                                 "players": players, "special": special, "lineups": bool(lu),
                                 "_pred": p, "_live": False})
            elif m.state == "post":
                pre = _logged(brain, home, away)
                hg, ag = m.home_goals, m.away_goals
                outcome = "home" if hg > ag else "draw" if hg == ag else "away"
                if pre and pre.get("players") and "players_hit" not in pre and m.incidents:
                    pre["players_hit"] = pdm.grade(pre["players"], m.incidents)
                    sp = pre.get("special") or {}
                    if sp.get("player"):
                        pre["special_hit"] = bool(outcome == sp["side"] and any(
                            pdm.same_player(sp["player"], i.player) for i in m.incidents
                            if i.kind in ("goal", "penalty_goal") and i.player))
                entry = {**base, "score": [hg, ag], "outcome": outcome,
                         "incidents": [vars(i) for i in m.incidents]}
                if pre:
                    pick = max(pre["p"], key=pre["p"].get)
                    entry.update(pre_result=pre["p"], pick=pick, correct=pick == outcome,
                                 top_score=pre["top_score"], exact_hit=pre["top_score"] == f"{hg}-{ag}",
                                 bold=pre.get("bold"))
                    bk = brain.call_of(pre)
                    if bk:
                        entry["banker"] = {"label": mk.banker_label(bk["key"], home, away), "p": bk["p"],
                                           "hit": mk.banker_hit(bk["key"], hg, ag), "rebuilt": bool(bk.get("rebuilt"))}
                finished.append(entry)
        except Exception as exc:  # one bad match must never take the board down
            problems.append(f"{home} v {away}: {exc}")
    slips = build_slips(upcoming)
    if log_predictions:
        log_safe_slips(brain, slips, finished)
        brain.state.save(brain.state_path)
    return {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "live": live, "upcoming": upcoming, "finished": finished[::-1], "problems": problems,
            "slips": slips, "track": track_record(brain)}


def log_safe_slips(brain, slips: list, finished: list, now: str | None = None):
    """Keep each day's 5.5+ safe slip as it stood when its first game kicked off, then grade it."""
    now = now or datetime.now(timezone.utc).isoformat()
    book = brain.state.slips
    for s in slips:
        legs = s.get("safe") or []
        old = book.get(s["day"])
        if not legs or (old and (old.get("graded") or any(l["kickoff"] <= now for l in old["legs"]))):
            continue        # frozen once its first game has started
        book[s["day"]] = {"legs": [{k: l[k] for k in ("id", "home", "away", "kickoff", "key", "label", "p")} for l in legs],
                          "p": float(np.prod([l["p"] for l in legs])), "made_at": now}
    score = {f["id"]: f["score"] for f in finished}
    for day, sl in book.items():
        if sl.get("graded") or not all(l["id"] in score for l in sl["legs"]):
            continue
        for l in sl["legs"]:
            l["hit"] = mk.leg_hit(l["key"], *score[l["id"]])
        sl.update(graded=True, landed=all(l["hit"] for l in sl["legs"]))


def live_call(brain, pre: dict | None, matrix, home: str, away: str) -> dict | None:
    """The one call for a game in play: the pre-match call and how it stands now. A game nobody
    logged before kick-off gets an in-play call from the live score matrix instead."""
    if matrix is None:
        return None
    c = brain.call_of(pre)
    if c:
        now = mk.call_prob(matrix, c["key"])
        return {"label": mk.banker_label(c["key"], home, away), "p": c["p"], "now": now, "pre": True}
    b = mk.banker(matrix, brain.banker_min())
    return {"label": mk.banker_label(b["key"], home, away), "p": b["p"], "now": b["p"], "pre": False}


SLIP_TARGET = 0.80
SAFE_ODDS = 5.5          # the safe slip always pays at least this (fair odds)
SAFE_MAX_LEGS = 6


def odds_slip(games: list, target: float = SAFE_ODDS, max_legs: int = SAFE_MAX_LEGS) -> list:
    """The likeliest slip that still pays `target` or more: one leg per game, as many games as possible
    (up to max_legs) so every leg is as safe as it can be, the total just over the target odds.

    `games` = [{"legs": [{key, label, p}, ...], ...game info}]. Backtest (362 match days, 2024-26): such
    slips land about as often as 1/odds says (~18%); 6+ safe legs landed 20-21%, 4-5 riskier legs 15-16%."""
    t = 1 / target
    for floor in (1.6, 1e9):                    # first stay near the target; if a day can't, take any 5.5+ slip
        for n in range(min(len(games), max_legs), 0, -1):
            legs = _odds_try(games, n, t, floor)
            if legs:
                return legs
    return []


def _odds_try(games: list, n: int, t: float, floor: float) -> list:
    """Best n-leg slip with total chance <= t (pays the target) and >= t / floor; [] if none."""
    q = t ** (1 / n)                            # the leg chance that makes n legs pay exactly the target
    cand = []
    for g in games:
        opts = sorted([l for l in g["legs"] if 0.02 < l["p"] < 0.97], key=lambda l: abs(math.log(l["p"] / q)))
        if floor > 10:                          # fallback pass: let a short day reach the target at all
            opts = [l for l in opts if l["p"] <= q] or opts
        if opts:
            cand.append((abs(math.log(opts[0]["p"] / q)), g, opts[:3]))
    best = None
    for sub in itertools.combinations(sorted(cand, key=lambda c: c[0])[:n + 2], n):
        for combo in itertools.product(*[c[2] for c in sub]):
            pr = math.prod(l["p"] for l in combo)
            if pr <= t and (best is None or pr > best[0]):
                best = (pr, [{**{k: v for k, v in c[1].items() if k != "legs"}, **l} for c, l in zip(sub, combo)])
    return best[1] if best and best[0] >= t / floor else []


def safe_slip(items: list, target: float = SLIP_TARGET, size: int = 5) -> list:
    """Safest legs first, one per game, kept only while ALL of them landing is still >= `target`."""
    legs, prob = [], 1.0
    for it in sorted(items, key=lambda i: -i["p"])[:size]:
        if prob * it["p"] < target:
            break
        prob *= it["p"]
        legs.append(it)
    return legs


def risky_slip(wins: list, exacts: list, size: int = 5, max_bold: int = 2) -> list:
    """Bold slip: the brain's against-the-table calls first (up to `max_bold`), then the surest winners,
    and the last leg is one exact score (from a different game)."""
    bold = sorted([i for i in wins if i.get("bold")], key=lambda i: -i["p"])[:max_bold]
    rest = sorted([i for i in wins if i not in bold], key=lambda i: -i["p"])
    legs = (bold + rest)[:max(size - 1, 1)]
    used = {l["id"] for l in legs}
    ex = sorted([e for e in exacts if e["id"] not in used], key=lambda e: -e["p"])[:1]
    return legs + ex


def special_slip(items: list, size: int = 5, max_bold: int = 2) -> list:
    """Player + winner specials: the brain's against-the-table calls first, then the likeliest."""
    bold = sorted([i for i in items if i.get("bold")], key=lambda i: -i["p"])[:max_bold]
    rest = sorted([i for i in items if i not in bold], key=lambda i: -i["p"])
    return (bold + rest)[:size]


def mixed_slip(items: list, size: int = 5) -> list:
    """Different plays: each game offers its favourite headline play (win, over/under 2.5, both teams to score)."""
    return sorted(items, key=lambda i: -i["p"])[:size]


def play_alternatives(matrix, home: str, away: str, th: list | None = None, ta: list | None = None) -> list[dict]:
    """Every play the slip could swap to for this game, safest first (the swap button cycles through them)."""
    alts = [{"label": mk.banker_label(k, home, away), "p": float(v), "safe": k in mk.SAFE_KEYS, "exact": False}
            for k, v in mk.banker_probs(matrix).items()]
    alts += [{"label": f"Exact score {sc}", "p": float(pr), "safe": False, "exact": True}
             for sc, pr in mk.top_scores(matrix, 3)]
    for r in sorted([r for r in (th or []) + (ta or []) if not r["estimated"]], key=lambda r: -r["anytime"])[:3]:
        alts.append({"label": f"{r['name']} to score", "p": float(r["anytime"]), "safe": False, "exact": False})
    for r in sorted([r for r in (th or []) + (ta or []) if not r["estimated"]], key=lambda r: -r["yellow"])[:2]:
        alts.append({"label": f"{r['name']} yellow card", "p": float(r["yellow"]), "safe": False, "exact": False})
    return sorted(alts, key=lambda a: -a["p"])


def fair_odds(p: float) -> str:
    o = 1 / max(p, 1e-6)
    return f"{o:.2f}" if o < 10 else f"{o:.1f}" if o < 100 else f"{o:,.0f}"


def _slip_items(m):
    base = {"id": m["id"], "home": m["home"], "away": m["away"], "league_name": m["league_name"], "kickoff": m["kickoff"]}
    w = m["win"]
    team = m["home"] if w["side"] == "home" else m["away"]
    return {"sure": {**base, "label": m["safe"]["label"], "p": m["safe"]["p"]},
            "mixed": {**base, "label": m["play"]["label"], "p": m["play"]["p"]},
            "win": {**base, "label": f"{team} to win", "p": w["p"], "bold": w["bold"]},
            "exact": {**base, "label": f"Exact score {m['exact']['score']}", "p": m["exact"]["p"]},
            "special": {**base, "label": m["special"]["label"], "p": m["special"]["p"], "bold": m["special"]["bold"]}}


def build_slips(upcoming: list, size: int = 5, days: int = 3) -> list[dict]:
    """Per day: SAFE (always 5.5+ odds, likeliest way there), SURE (whole slip >= 80%), MIXED (different
    plays), RISKY (bold winners + an exact score) and SPECIAL (player + winner)."""
    by_day = {}
    for m in upcoming:
        by_day.setdefault(m["kickoff"][:10], []).append(m)
    out = []
    for day in sorted(by_day)[:days]:
        it = [_slip_items(m) for m in by_day[day]]
        games = [{"id": m["id"], "home": m["home"], "away": m["away"], "league_name": m["league_name"], "kickoff": m["kickoff"],
                  "legs": mk.slip_candidates(m["_pred"]["matrix"], m["home"], m["away"], pairs=len(by_day[day]) <= 2)}
                 for m in by_day[day] if m.get("_pred") is not None]
        slips = {"safe": odds_slip(games),
                 "sure": safe_slip([i["sure"] for i in it], size=size),
                 "mixed": mixed_slip([i["mixed"] for i in it], size),
                 "risky": risky_slip([i["win"] for i in it], [i["exact"] for i in it], size),
                 "special": special_slip([i["special"] for i in it], size)}
        row = {"day": day, "games": len(it)}
        for k, legs in slips.items():
            row[k] = sorted(legs, key=lambda l: l["kickoff"])
            row[k + "_prob"] = float(np.prod([l["p"] for l in legs])) if legs else 0.0
        out.append(row)
    return out


def _player_picks(home: str, away: str, th: list, ta: list) -> dict | None:
    """Top 3 likely scorers and top 2 card risks across both sides (only players with real season numbers)."""
    rows = [(r, "home", home) for r in th if not r["estimated"]] + [(r, "away", away) for r in ta if not r["estimated"]]
    if not rows:
        return None
    sc = sorted(rows, key=lambda x: -x[0]["anytime"])[:3]
    cd = sorted(rows, key=lambda x: -x[0]["yellow"])[:2]
    f = lambda lst, k: [{"name": r["name"], "side": side, "team": team, "p": round(r[k], 4)} for r, side, team in lst]
    return {"scorers": f(sc, "anytime"), "cards": f(cd, "yellow")}


def _special(p: dict, home: str, away: str, th: list, ta: list) -> dict:
    """The one special call: the side the brain backs (against the table if it can) plus the player most likely to score for it."""
    res, bold = p["result"], p.get("bold")
    side = bold["side"] if bold else ("home" if res["home"] >= res["away"] else "away")
    team = home if side == "home" else away
    m = p["matrix"]
    scores = float(m[1:, :].sum() if side == "home" else m[:, 1:].sum())      # P(this side scores at least once)
    win_given_score = min(1.0, res[side] / max(scores, 1e-9))
    tab = [r for r in (th if side == "home" else ta) if not r["estimated"]]
    if not tab:
        return {"label": f"{team} to win", "p": float(res[side]), "bold": bool(bold), "side": side}
    star = tab[0]
    return {"label": f"{star['name']} to score and {team} to win", "p": float(star["anytime"] * win_given_score),
            "bold": bool(bold), "side": side, "player": star["name"]}


def _market(odds):
    return {k: odds[k] for k in ("home", "draw", "away")} if odds and all(odds.get(k) for k in ("home", "draw", "away")) else None


def _i(v):
    return None if v is None else int(v)


def track_record(brain) -> dict:
    from .brain import EUROPE, EUROPE_EXPERTS, EXPERT_NAMES, MODEL_EXPERTS, rps
    st = brain.state
    graded = [p for p in st.predictions if p.get("graded") and not p.get("duplicate") and not p.get("late")]
    trust = st.weights(MODEL_EXPERTS)
    top = max(trust, key=trust.get)
    out = {"graded": len(graded), "pending": sum(1 for p in st.predictions if not p.get("graded")),
           "trust": trust, "top_expert": EXPERT_NAMES[top], "top_trust": trust[top],
           "trust_eur": st.weights(EUROPE_EXPERTS, "eur"),
           "brain_version": st.brain_version, "rho_offset": st.rho_offset,
           "incident_evidence": st.events.get("penalty", {}).get("n", 0),
           "journal": st.journal[-4:], "backtest": {k: st.backtest.get(k) for k in ("blend", "base")},
           "calibration": st.backtest.get("calibration", [])}
    if graded:
        out.update(accuracy=float(np.mean([p["correct"] for p in graded])),
                   rps=float(np.mean([p["rps"] for p in graded])),
                   exact=float(np.mean([p["exact_hit"] for p in graded])))
        eur = [p for p in graded if p.get("league") in EUROPE]
        if eur:
            out.update(eur_n=len(eur), eur_accuracy=float(np.mean([p["correct"] for p in eur])))
    bold = [p for p in graded if p.get("bold")]
    if bold:
        out["bold"] = {"n": len(bold), "hits": sum(p["outcome"] == p["bold"] for p in bold)}
    bk = [p for p in graded if "banker_hit" in p]
    if bk:
        out["banker"] = {"n": len(bk), "hits": sum(p["banker_hit"] for p in bk),
                         "expected": float(np.mean([p["banker"]["p"] for p in bk]))}
    miss = [p for p in graded if not p["correct"]]
    if graded:
        conf = lambda L: float(np.mean([max(p["p"].values()) for p in L])) if L else 0.0
        out["misses"] = {"n": len(miss), "draws": sum(p["outcome"] == "draw" for p in miss),
                         "upsets": sum(p["outcome"] != "draw" and p["p"][p["outcome"]] < 0.30 for p in miss),
                         "conf_miss": conf(miss), "conf_hit": conf([p for p in graded if p["correct"]])}
    sf = [p for p in graded if "safe_hit" in p]
    days = {}
    for p in sf:
        days.setdefault(p["date"], []).append(p)
    safe_s = [safe_slip([{"p": q["safe"]["p"], "hit": q["safe_hit"]} for q in v]) for v in days.values()]
    safe_s = [x for x in safe_s if x]
    risky_s, mixed_s = [], []
    for v in days.values():
        legs = risky_slip([{"p": q["win"]["p"], "bold": q["win"]["bold"], "hit": q["win_hit"], "id": q["id"]} for q in v if "win_hit" in q],
                          [{"p": q["exact"]["p"], "hit": q["exact_hit"], "id": q["id"]} for q in v if q.get("exact")])
        if len(legs) >= 4:
            risky_s.append(legs)
        mx = mixed_slip([{"p": q["play"]["p"], "hit": q["play_hit"]} for q in v if "play_hit" in q])
        if len(mx) >= 4:
            mixed_s.append(mx)
    track = lambda L: {"n": len(L), "all": sum(all(l["hit"] for l in v) for v in L),
                       "legs": sum(l["hit"] for v in L for l in v), "of": sum(len(v) for v in L)}
    if safe_s:
        out["slips"] = track(safe_s)
    os_ = [v for v in st.slips.values() if v.get("graded")]
    if os_:
        out["odds_slips"] = {"n": len(os_), "landed": sum(v["landed"] for v in os_),
                             "said": float(np.mean([v["p"] for v in os_])), "legs": sum(l["hit"] for v in os_ for l in v["legs"]),
                             "of": sum(len(v["legs"]) for v in os_)}
    out["late"] = sum(1 for p in st.predictions if p.get("late"))
    try:
        gh, ga = brain.goal_factor()
        out["goal_factor"] = [gh, ga]
    except Exception:
        pass
    if mixed_s:
        out["mixed"] = track(mixed_s)
    if risky_s:
        out["risky"] = track(risky_s)
    ph = [p for p in graded if p.get("players_hit")]
    if ph:
        sc = [(h, x["p"]) for p in ph for h, x in zip(p["players_hit"]["scorers"], p["players"]["scorers"])]
        cd = [(h, x["p"]) for p in ph for h, x in zip(p["players_hit"]["cards"], p["players"]["cards"])]
        spc = [p["special_hit"] for p in graded if "special_hit" in p]
        out["players"] = {"games": len(ph), "scorer_n": len(sc), "scorer_hits": sum(h for h, _ in sc),
                          "scorer_exp": float(np.mean([q for _, q in sc])) if sc else 0.0,
                          "card_n": len(cd), "card_hits": sum(h for h, _ in cd),
                          "card_exp": float(np.mean([q for _, q in cd])) if cd else 0.0,
                          "special_n": len(spc), "special_hits": sum(spc)}
    ms = [p for p in graded if p.get("market_score")]
    if ms:
        out["own_score"] = {"n": len(ms), "own": sum(p["exact_hit"] for p in ms),
                            "market": sum(p["market_score"] == p["result"] for p in ms)}
    # Model vs bookmakers on the same matches: the honest test of "can it beat the market?"
    vs = [p for p in graded if p.get("market") and p.get("p_model")]
    if vs:
        acc = lambda key: float(np.mean([max(p[key], key=p[key].get) == p["outcome"] for p in vs]))
        out["vs_market"] = {"n": len(vs), "model_rps": float(np.mean([rps(p["p_model"], p["outcome"]) for p in vs])),
                            "market_rps": float(np.mean([rps(p["market"], p["outcome"]) for p in vs])),
                            "blend_rps": float(np.mean([p["rps"] for p in vs])),
                            "model_acc": acc("p_model"), "market_acc": acc("market"), "blend_acc": acc("p")}
    return out


def to_json(board: dict) -> str:
    clean = {k: ([{kk: vv for kk, vv in e.items() if not kk.startswith("_")} for e in v]
                 if isinstance(v, list) and v and isinstance(v[0], dict) else v) for k, v in board.items()}
    return json.dumps(clean, default=float)


# ----------------------------------------------------------------------------- HTML
CSS = """
.viz-root{color-scheme:dark;--surface-0:#0e0e0e;--surface-1:#181818;--surface-2:#202020;--line:#2a2a2a;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--home:#338ced;--away:#e76624;--draw:#5c5c5c;--track:#262626;
 --live:#dc3c3d;--good:#0aac23;}
:root[data-theme="light"] .viz-root{color-scheme:light;--surface-0:#f4f4f2;--surface-1:#ffffff;--surface-2:#f7f7f5;
 --line:#e2e2de;--text-primary:#191919;--text-secondary:#666;--home:#257de0;--away:#f47230;--draw:#b9b9b4;--track:#ececea;}
*{box-sizing:border-box}body{margin:0}a{color:inherit;text-decoration:none}
.viz-root{font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--surface-0);
 color:var(--text-primary);min-height:100vh;padding:24px}
.wrap{max-width:1280px;margin:0 auto}
.top{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;margin-bottom:22px}
.brand{font-weight:800;font-size:22px;letter-spacing:-.02em}.brand span{color:var(--text-secondary);font-weight:500}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{border:1px solid var(--line);background:var(--surface-1);color:var(--text-primary);border-radius:99px;
 padding:6px 12px;font:inherit;font-size:12px;cursor:pointer}
.nav{display:flex;flex-wrap:wrap;gap:6px}.nav a{padding:6px 12px;border-radius:99px;border:1px solid var(--line);font-size:12px}
.nav a.on{background:var(--home);border-color:var(--home);color:#fff}
.chip.on{background:var(--text-primary);color:var(--surface-0);border-color:var(--text-primary)}
.meta{color:var(--text-secondary);font-size:12px}
h2{font-size:12px;letter-spacing:.14em;text-transform:uppercase;color:var(--text-secondary);margin:30px 0 12px;
 font-weight:650;display:flex;align-items:center;gap:8px}
.pulse{width:9px;height:9px;border-radius:50%;background:var(--live);box-shadow:0 0 0 0 rgba(220,60,61,.6);
 animation:p 1.6s infinite}@keyframes p{70%{box-shadow:0 0 0 8px rgba(220,60,61,0)}100%{box-shadow:0 0 0 0 rgba(220,60,61,0)}}
@media (prefers-reduced-motion:reduce){.pulse{animation:none}}
.livegrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(380px,100%),1fr));gap:14px}
.card{background:var(--surface-1);border:1px solid var(--line);border-radius:16px;padding:16px 18px;display:block}
.ask{margin-top:12px;color:#1f6feb;font-weight:600;font-size:14px}.card.done{opacity:.85}.bold{color:#e8590c}.bank{color:#1a7f37;font-size:13px}.bank.low{color:var(--text-secondary)}
#slips .slip{display:none}#slips[data-m=safe] .sl-safe,#slips[data-m=sure] .sl-sure,#slips[data-m=mixed] .sl-mixed,#slips[data-m=risky] .sl-risky,#slips[data-m=special] .sl-special{display:block}.good{color:#1a7f37}
.leg{display:grid;grid-template-columns:3em minmax(0,1fr) 5.2em 36px;gap:8px;padding:7px 0;border-top:1px solid var(--line);align-items:baseline}.leg .n{text-align:right;font-weight:700}
.slipfoot{margin-top:10px;padding-top:10px;border-top:2px solid var(--line)}.slipfoot b{font-size:20px}.slipfoot .sub{display:block;font-size:13px;margin-top:2px}.card.done .js-min{color:var(--text-secondary)}
.card:hover{border-color:var(--text-secondary)}
.lg{font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--text-secondary)}
.minute{color:var(--live);font-weight:700;font-variant-numeric:tabular-nums}
.sb{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:10px;margin:10px 0 12px}
.sb .t{font-weight:700;font-size:16px;line-height:1.2}.sb .t.a{text-align:right}
.sb .s{font-size:34px;font-weight:800;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.bar3{display:flex;gap:2px;height:10px}
.bar3 div{height:100%}.bar3 div:first-child{border-radius:4px 0 0 4px}.bar3 div:last-child{border-radius:0 4px 4px 0}
.l3{display:flex;justify-content:space-between;font-size:12px;margin-top:5px;font-variant-numeric:tabular-nums}
.l3 b{font-size:15px}
.kv{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:12px}
.kv div{background:var(--surface-2);border-radius:10px;padding:8px 10px}
.kv small{display:block;color:var(--text-secondary);font-size:11px}.kv b{font-variant-numeric:tabular-nums}
.stat{display:grid;grid-template-columns:34px 1fr 90px 1fr 34px;align-items:center;gap:6px;font-size:12px;
 font-variant-numeric:tabular-nums;margin-top:5px}
.stat .lbl{text-align:center;color:var(--text-secondary)}
.half{height:6px;background:var(--track);border-radius:3px;overflow:hidden;display:flex}
.half.l{justify-content:flex-end}.half i{display:block;height:100%;border-radius:3px}
.tl{margin-top:10px;font-size:12px;color:var(--text-secondary);display:flex;flex-wrap:wrap;gap:4px 12px}
.sub{color:var(--text-secondary);font-size:12px}
.rows{background:var(--surface-1);border:1px solid var(--line);border-radius:16px;overflow:hidden}
.day{padding:10px 18px;font-size:12px;font-weight:650;color:var(--text-secondary);background:var(--surface-2);
 border-bottom:1px solid var(--line)}
.row{display:grid;grid-template-columns:62px minmax(200px,1.3fr) minmax(220px,1.4fr) 70px 64px 64px 22px;gap:14px;
 align-items:center;padding:11px 18px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}
.row:hover{background:var(--surface-2)}
.row .teams div{font-weight:600}.row .teams small{color:var(--text-secondary)}
.row .n{text-align:right}.row .n small{display:block;color:var(--text-secondary);font-size:11px}
.hdr{font-size:11px;color:var(--text-secondary);text-transform:uppercase;letter-spacing:.08em;padding:8px 18px}
.res{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:10px}
.res .card{padding:12px 14px}
.badge{display:inline-block;font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;background:var(--track)}
.badge.ok{color:var(--good)}.badge.no{color:var(--text-secondary)}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.kpi{background:var(--surface-1);border:1px solid var(--line);border-radius:16px;padding:16px 18px}
.kpi b{display:block;font-size:30px;font-weight:780;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.two{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;margin-top:14px}
@media (max-width:900px){.row{grid-template-columns:52px 1fr 1fr;}.row .opt{display:none}.kpis,.two{grid-template-columns:1fr 1fr}}
@media (max-width:600px){.two{grid-template-columns:minmax(0,1fr)}.kpis{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}}
.empty{padding:22px;color:var(--text-secondary);text-align:center}
.tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);padding:6px 9px;
 border-radius:6px;font-size:12px;opacity:0;z-index:9}
.note{color:var(--text-secondary);font-size:12px;line-height:1.6;margin-top:26px}
.hidden{display:none!important}
"""

JS = """
const tip=document.querySelector('.tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;tip.style.opacity=1;
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';});
 el.addEventListener('mouseleave',()=>tip.style.opacity=0);});
document.querySelectorAll('[data-utc]').forEach(el=>{const d=new Date(el.dataset.utc);
 el.textContent=el.dataset.fmt==='day'?d.toLocaleDateString([], {weekday:'long',day:'numeric',month:'long'})
 :d.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'});});
const key='mb-league';const set=lg=>{localStorage.setItem(key,lg);
 document.querySelectorAll('.chip').forEach(c=>c.classList.toggle('on',c.dataset.lg===lg));
 document.querySelectorAll('[data-league]').forEach(el=>el.classList.toggle('hidden',lg!=='all'&&el.dataset.league!==lg));
 document.querySelectorAll('.daygroup').forEach(g=>g.classList.toggle('hidden',!g.querySelector('[data-league]:not(.hidden)')));};
document.querySelectorAll('.chip[data-lg]').forEach(c=>c.onclick=()=>set(c.dataset.lg));
set(localStorage.getItem(key)||'all');
document.querySelector('#theme').onclick=()=>{const r=document.documentElement;
 r.dataset.theme=r.dataset.theme==='light'?'dark':'light';localStorage.setItem('mb-theme',r.dataset.theme);};
if(localStorage.getItem('mb-theme'))document.documentElement.dataset.theme=localStorage.getItem('mb-theme');
const REFRESH=__REFRESH__;
if(REFRESH>0){let left=REFRESH;const el=document.querySelector('#count');
 setInterval(()=>{left--;if(el)el.textContent=left+'s';if(left<=0&&!document.hidden)location.replace(location.pathname+'?t='+Date.now()+location.hash);},1000);}
"""


def pct(p, d=0):
    return f"{100 * p:.{d}f}%"


def _bar3(r, home, away, labels=True):
    s = (f"<div class='bar3'><div style='flex:{r['home']:.4f};background:var(--home)' data-tip='{E(home)} {pct(r['home'], 1)}'></div>"
         f"<div style='flex:{r['draw']:.4f};background:var(--draw)' data-tip='Draw {pct(r['draw'], 1)}'></div>"
         f"<div style='flex:{r['away']:.4f};background:var(--away)' data-tip='{E(away)} {pct(r['away'], 1)}'></div></div>")
    if labels:
        s += (f"<div class='l3'><span><b>{pct(r['home'])}</b> home</span><span><b>{pct(r['draw'])}</b> draw</span>"
              f"<span><b>{pct(r['away'])}</b> away</span></div>")
    return s


def _stat(label, h, a, fmt="{:.0f}"):
    if h is None or a is None:
        return ""
    tot = (h + a) or 1
    return (f"<div class='stat'><span>{fmt.format(h)}</span><div class='half l'><i style='width:{100 * h / tot:.0f}%;background:var(--home)'></i></div>"
            f"<span class='lbl'>{label}</span><div class='half'><i style='width:{100 * a / tot:.0f}%;background:var(--away)'></i></div>"
            f"<span style='text-align:right'>{fmt.format(a)}</span></div>")


ICON = {"goal": "⚽", "penalty_goal": "⚽ (pen)", "own_goal": "⚽ (og)", "red": "🟥", "yellow": "🟨", "penalty_miss": "✖ pen"}


def _timeline(incs, home, away):
    keep = [i for i in incs if i["kind"] != "yellow"][-8:]
    if not keep:
        return ""
    return "<div class='tl'>" + "".join(
        f"<span>{ICON.get(i['kind'], '')} {i['minute']:.0f}' {E((i['player'] or (home if i['side'] == 'home' else away)).split(',')[0])}</span>"
        for i in keep) + "</div>"


def _live_card(m, link):
    r, ng = m["result"], m["next_goal"]
    pre = (f"<div class='sub' style='margin-top:6px'>Pre-match: {pct(m['pre_result']['home'])} / {pct(m['pre_result']['draw'])} / "
           f"{pct(m['pre_result']['away'])}</div>") if m.get("pre_result") else ""
    ps = m["pick_score"]
    others = " · ".join(f"{s} {pct(p)}" for s, p in m["top_scores"][:3] if s != ps[0])
    scores = f"<b>{ps[0]}</b> {pct(ps[1])} · then {others}"
    st = m["stats"]
    stats = (_stat("Shots", st["home"].get("shots"), st["away"].get("shots"))
             + _stat("On target", st["home"].get("sot"), st["away"].get("sot"))
             + _stat("Corners", st["home"].get("corners"), st["away"].get("corners"))
             + _stat("Possession", st["home"].get("possession"), st["away"].get("possession"), "{:.0f}%"))
    nxt_over = next((k for k, v in m["over"].items() if float(k) > sum(m["score"])), None)
    over_txt = f"<div><small>Over {nxt_over}</small><b>{pct(m['over'][nxt_over])}</b></div>" if nxt_over else ""
    return f"""<a class="card" href="{link}#ask" data-league="{m['league']}" data-id="{E(m['id'])}">
<div style="display:flex;justify-content:space-between"><span class="lg">{E(m['league_name'])}</span>
<span class="minute js-min">● {E(m['status'] or str(int(m['minute'])) + "'")}</span></div>
<div class="sb"><div class="t">{E(m['home'])}</div><div class="s js-score">{m['score'][0]}–{m['score'][1]}</div><div class="t a">{E(m['away'])}</div></div>
<div class="js-bar">{_bar3(r, m['home'], m['away'])}</div>{pre}{_live_call(m)}
<div class="kv"><div><small>Next goal home · away</small><b class="js-ng"><span style="color:var(--home)">●</span> {pct(ng['home'])} · <span style="color:var(--away)">●</span> {pct(ng['away'])}</b></div>
<div><small>Goal next 10'</small><b class="js-g10">{pct(m['goal_next_10'])}</b></div><div class="js-over">{over_txt.replace("<div>", "").replace("</div>", "")}</div></div>
<div class="sub js-pred" style="margin-top:10px">Predicted final: {scores}</div>
{stats}{_timeline(m['incidents'], m['home'], m['away'])}<div class="ask">💬 Ask the brain about this game ›</div></a>"""


def _upcoming(rows, links):
    if not rows:
        return "<div class='rows'><div class='empty'>No fixtures in the window.</div></div>"
    days, out = {}, []
    for m in rows:
        days.setdefault(m["kickoff"][:10], []).append(m)
    out.append("<div class='rows'><div class='hdr row' style='padding:8px 18px'><span>Time</span><span>Match</span>"
               "<span>Win / draw / win</span><span class='n'>xG</span><span class='n opt'>O2.5</span>"
               "<span class='n opt'>BTTS</span><span></span></div>")
    for d, ms in days.items():
        out.append(f"<div class='daygroup'><div class='day' data-utc='{ms[0]['kickoff']}' data-fmt='day'>{d}</div>")
        for m in ms:
            top = m["pick_score"]
            out.append(f"""<a class="row" href="{links[m['id']]}" data-league="{m['league']}" data-id="{E(m['id'])}">
<span data-utc="{m['kickoff']}" class="sub">{m['kickoff'][11:16]}</span>
<span class="teams"><div>{E(m['home'])}</div><div>{E(m['away'])}</div><small>{E(m['league_name'])} · predicted <b>{top[0]}</b> ({pct(top[1])}){_own(m)}{_banker(m)}{_mkt(m)}{_bold(m)}{_players(m)}<br><span class="js-live"></span></small></span>
<span class="js-bar">{_bar3(m['result'], m['home'], m['away'])}</span>
<span class="n">{m['xg']['home']:.2f}<small>{m['xg']['away']:.2f}</small></span>
<span class="n opt">{pct(m['over25'])}</span><span class="n opt">{pct(m['btts'])}</span><span class="sub">›</span></a>""")
        out.append("</div>")
    out.append("</div>")
    return "".join(out)


def _own(m):
    ms = m.get("market_score")
    if not ms:
        return ""
    top = m["pick_score"][0]
    if ms == top:
        return f" <span class='sub' data-tip='Its own study lands on the same score the bookmaker prices imply'>· same as market</span>"
    return (f" <span class='bold' data-tip='The brain studied form, shots and strength itself. Bookmaker prices would point to {ms}.'>"
            f"· own view, market says {ms}</span>")


def _players(m):
    pl, sp = m.get("players"), m.get("special")
    out = ""
    if sp and sp.get("label"):
        out += (f"<br><span class='bank' data-tip='A player to score and his team to win, both from the brain's own numbers'>"
                f"⭐ Special: <b>{E(sp['label'])}</b> {pct(sp['p'])}{' 🔥 bold' if sp.get('bold') else ''}</span>")
    if pl:
        sc = " · ".join(f"{E(x['name'])} {pct(x['p'])}" for x in pl["scorers"])
        cd = " · ".join(f"{E(x['name'])} {pct(x['p'])}" for x in pl["cards"])
        xi = (" <span class='bank' data-tip='Confirmed starting lineups are out: starters count fully, the bench 30%, the rest zero'>"
              "✅ confirmed XI</span>") if m.get("lineups") else ""
        out += (f"<br><span class='sub' data-tip='Share of his team's attack this season × chance he plays × the match model's goals'>⚽ {sc}</span>{xi}"
                f"<br><span class='sub' data-tip='His yellow cards per game this season, pulled toward his position average'>🟨 {cd}</span>")
    return out


def _banker(m):
    b = m["banker"]
    tip = ("The safest useful thing to say about this game. Backtest: picks rated 80%+ came in 86% of the time. "
           "A winner pick is only ~52% reliable, so this is a safer market."
           if b["meets"] else "No market reaches 80% for this game: this is the safest one available.")
    return (f"<br><span class='bank{'' if b['meets'] else ' low'}' data-tip='{tip}'>🎯 The Call: <b>{E(b['label'])}</b> {pct(b['p'])}"
            f" · fair odds {mk.fair_odds(b['p']):.2f}{'' if b['meets'] else ' (under 80%)'}</span>")


def _live_call(m):
    c = m.get("call")
    if not c:
        return ""
    if c["now"] >= 0.995:
        state = "<span class='badge ok'>✓ landed</span>"
    elif c["now"] <= 0.005:
        state = "<span class='badge no'>✗ gone</span>"
    else:
        state = f"now <b>{pct(c['now'])}</b>"
    said = f"pre-match {pct(c['p'])} → " if c["pre"] else "in-play call · "
    return (f"<div class='bank' style='margin-top:8px' data-tip='One call per game, made before kick-off and tracked live'>"
            f"🎯 The Call: <b>{E(c['label'])}</b> · {said}{state}</div>")


MODES = {"safe": "Safe · 5.5+", "sure": "Bankers · 80%+", "mixed": "Mixed plays", "risky": "Risky", "special": "Special"}


def _slip_card(s, mode):
    legs, prob = s[mode], s[mode + "_prob"]
    day = f"<span data-utc='{s['day']}T12:00:00+00:00' data-fmt='day'>{s['day']}</span>"
    if not legs:
        body = ("<div class='sub'>No combination reaches 80% on this day's games. Better no slip than a fake one.</div>" if mode == "sure"
                else "<div class='sub'>Not enough games left this day to build this slip.</div>")
        foot = ""
    else:
        body = "".join(f"<div class='leg' data-id='{E(l['id'])}' data-label='{E(l['label'])}' data-p='{l['p']:.4f}'>"
                       f"<span class='sub' data-utc='{l['kickoff']}'>{l['kickoff'][11:16]}</span>"
                       f"<span><b class='pl'>{E(l['label'])}</b>{' 🔥' if l.get('bold') else ''}<small class='sub'> · {E(l['home'])} v {E(l['away'])}</small></span>"
                       f"<span class='n pp'>{pct(l['p'])}<small class='sub po'>@{fair_odds(l['p'])}</small></span>"
                       f"<button class='swap' title='Swap this play for the next-best one in this game' aria-label='Swap play'>🔄</button></div>" for l in legs)
        n = len(legs)
        note = {"safe": (f"Always pays {SAFE_ODDS}+. The likeliest way there: "
                         + (f"{n} legs, each as safe as it can be. " if n > 1 else "one game today, so one combined bet priced from the score grid. ") +
                         f"Honest maths: a {fair_odds(prob)} slip lands about 1 time in {round(1 / max(prob, 1e-6))} (backtest 18-21%)."),
                "sure": (f"Built so the whole slip stays above 80%: {n} of the day's {s['games']} games fit." if n < 5
                         else f"All 5 fit under the 80% rule, best of {s['games']} games."),
                "mixed": "Each game gets its favourite play: win, over/under 2.5 or both teams to score. No safety rule, so expect misses.",
                "risky": "The brain's against-the-table calls (🔥) first, then the surest winners, plus one exact score. Big risk, big pay-off.",
                "special": "A player to score AND his team to win, in each game. Bold calls (🔥) first. Both must happen, so it is a long shot."}[mode]
        foot = (f"<div class='slipfoot'>All {n} land: <b class='{'good' if prob >= SLIP_TARGET and mode == 'sure' else ''}'>{pct(prob, 1 if prob < 0.01 else 0)}</b> · "
                f"fair odds <b>@{fair_odds(prob)}</b><span class='sub'>{note}</span></div>")
    icon = {"safe": "🛡️", "sure": "🧱", "mixed": "🎲", "risky": "🔥", "special": "⭐"}[mode]
    return (f"<div class='card slip sl-{mode}'><div class='lg' style='margin-bottom:8px'>{icon} {MODES[mode]} slip · {day}</div>"
            f"{body}{foot}</div>")


def slip_alts_json(board: dict) -> str:
    days = {sl["day"] for sl in board.get("slips", [])}
    data = {m["id"]: m["alts"] for m in board["upcoming"] if m["kickoff"][:10] in days}
    return json.dumps(data, separators=(",", ":")).replace("</", "<\\/")


SLIP_JS = """
(()=>{const SAFE=5.5,A=JSON.parse(document.getElementById('slip-alts').textContent),P=x=>Math.round(x*100)+'%',
O=p=>{const o=1/Math.max(p,1e-6);return o<10?o.toFixed(2):o<100?o.toFixed(1):Math.round(o).toLocaleString('en')};
function total(card){let t=1,n=0;card.querySelectorAll('.leg').forEach(l=>{t*=+l.dataset.p;n++});
const f=card.querySelector('.slipfoot');if(!f)return;const b=f.querySelector('b'),o=f.querySelectorAll('b')[1];
b.textContent=t<0.01?(t*100).toFixed(1)+'%':P(t);o.textContent='@'+O(t);const sure=card.classList.contains('sl-sure');b.className=sure&&t>=0.8?'good':'';
let w=f.querySelector('.warn'),msg=sure&&t<0.8?'Below 80% now: that swap makes this slip riskier than the 80% rule allows.':card.classList.contains('sl-safe')&&1/t<SAFE?'Under '+SAFE+' odds now: that swap made it safer, but it no longer pays your 5.5 target.':'';
if(msg){if(!w){w=document.createElement('span');w.className='sub warn';f.appendChild(w)}w.textContent=msg}else if(w)w.remove()}
document.querySelectorAll('.leg .swap').forEach(btn=>btn.onclick=e=>{e.preventDefault();
const leg=btn.closest('.leg'),card=btn.closest('.slip'),list=(A[leg.dataset.id]||[]);
if(!list.length)return;let i=list.findIndex(a=>a.label===leg.dataset.label);i=(i+1)%list.length;
const a=list[i];leg.dataset.label=a.label;leg.dataset.p=a.p;leg.querySelector('.pl').textContent=a.label;
leg.querySelector('.pp').firstChild.textContent=P(a.p);leg.querySelector('.po').textContent='@'+O(a.p);total(card)})})();
"""


def _slips(slips):
    if not slips:
        return "<div class='rows'><div class='empty'>No fixtures to build a slip from.</div></div>"
    tog = ("<div class='nav' id='slipmode'><a href='#' data-m='safe' class='on'>🛡️ Safe · 5.5+ odds</a>"
           "<a href='#' data-m='sure'>🧱 Bankers · 80%+</a>"
           "<a href='#' data-m='mixed'>🎲 Mixed plays</a><a href='#' data-m='risky'>🔥 Risky · bold + exact score</a>"
           "<a href='#' data-m='special'>⭐ Special · player + winner</a></div>")
    cards = "".join(_slip_card(s, m) for s in slips for m in MODES)
    js = ("<script>document.querySelectorAll('#slipmode a').forEach(a=>a.onclick=e=>{e.preventDefault();"
          "document.querySelectorAll('#slipmode a').forEach(x=>x.classList.toggle('on',x===a));"
          "document.getElementById('slips').dataset.m=a.dataset.m})</script>")
    return (tog + "<div class='livegrid' id='slips' data-m='safe'>" + cards + "</div>"
            "<p class='note' style='margin-top:6px'>🔄 on any leg swaps that play for the next one the brain likes in the same game, and the slip's chance and odds update on the spot.</p>"
            + js)


def _bold(m):
    b = m.get("bold")
    if not b:
        return ""
    return (f"<br><span class='bold' data-tip='The brain backs the team lower in the table. Last season these calls "
            f"were right 42% of the time; the table pick only 30%.'>🔥 Bold call: brain backs <b>{E(b['team'])}</b> "
            f"against the table ({b['gap']:.1f} pts/game behind {E(b['against'])})</span>")


def _mkt(m):
    mk_ = m.get("market")
    if not mk_:
        return ""
    return (f"<br><span data-tip='Bookmaker closing odds, margin removed'>market {pct(mk_['home'])} / "
            f"{pct(mk_['draw'])} / {pct(mk_['away'])}</span>")


def _finished(rows):
    if not rows:
        return "<div class='rows'><div class='empty'>No recent results in the window.</div></div>"
    cards = []
    for m in rows[:24]:
        if "pick" in m:
            pick_name = {"home": m["home"], "away": m["away"], "draw": "Draw"}[m["pick"]]
            verdict = (f"<span class='badge {'ok' if m['correct'] else 'no'}'>{'✓ called it' if m['correct'] else '✗ missed'}</span>"
                       + (" <span class='badge ok'>exact score!</span>" if m.get("exact_hit") else "")
                       + (" <span class='badge'>🔥 bold</span>" if m.get("bold") else ""))
            said = f"<div class='sub' style='margin-top:6px'>Model said: {E(pick_name)} {pct(m['pre_result'][m['pick']])} · predicted {m['top_score']}</div>"
            if m.get("banker"):
                bk = m["banker"]
                tip = " data-tip='Rebuilt from the xG it logged before kick-off (logged before the call existed)'" if bk.get("rebuilt") else ""
                said += (f"<div class='bank' style='margin-top:4px'{tip}>🎯 The Call: <b>{E(bk['label'])}</b> {pct(bk['p'])} "
                         f"<span class='badge {'ok' if bk['hit'] else 'no'}'>{'✓ landed' if bk['hit'] else '✗ missed'}</span></div>")
        else:
            verdict, said = "<span class='badge'>no pre-match log</span>", ""
        cards.append(f"""<div class="card" data-league="{m['league']}"><div style="display:flex;justify-content:space-between">
<span class="lg">{E(m['league_name'])}</span>{verdict}</div>
<div class="sb" style="margin:8px 0 0"><div class="t" style="font-size:14px">{E(m['home'])}</div>
<div class="s" style="font-size:24px">{m['score'][0]}–{m['score'][1]}</div><div class="t a" style="font-size:14px">{E(m['away'])}</div></div>{said}</div>""")
    return "<div class='res'>" + "".join(cards) + "</div>"


def _calibration_svg(cal):
    if not cal:
        return "<div class='sub'>Run <code>tune</code> or <code>backtest</code> to build the calibration chart.</div>"
    W, H, P = 360, 260, 34
    sx = lambda v: P + v * (W - P - 10)
    sy = lambda v: H - P - v * (H - P - 10)
    grid = "".join(f"<line x1='{sx(v)}' y1='{sy(0)}' x2='{sx(v)}' y2='{sy(1)}' stroke='var(--line)'/>"
                   f"<text x='{sx(v)}' y='{H - 14}' font-size='10' text-anchor='middle' fill='var(--text-secondary)'>{int(v * 100)}%</text>"
                   f"<text x='{P - 6}' y='{sy(v) + 3}' font-size='10' text-anchor='end' fill='var(--text-secondary)'>{int(v * 100)}%</text>"
                   for v in (0, .25, .5, .75, 1))
    diag = f"<line x1='{sx(0)}' y1='{sy(0)}' x2='{sx(1)}' y2='{sy(1)}' stroke='var(--text-secondary)' stroke-dasharray='4 4'/>"
    pts = [(sx(c["predicted"]), sy(c["actual"]), c) for c in cal if c["n"] >= 20]
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    dots = "".join(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5' fill='var(--home)' stroke='var(--surface-1)' stroke-width='2' "
                   f"data-tip='Said {pct(c['predicted'])} → happened {pct(c['actual'])} ({c['n']} forecasts)'/>"
                   for x, y, c in pts)
    return (f"<svg viewBox='0 0 {W} {H}' width='100%' style='max-width:440px;display:block' role='img' aria-label='Calibration: predicted vs actual frequency'>"
            f"{grid}{diag}<path d='{path}' fill='none' stroke='var(--home)' stroke-width='2'/>{dots}"
            f"<text x='{sx(.5)}' y='{H - 1}' font-size='10' text-anchor='middle' fill='var(--text-secondary)'>model said</text></svg>"
            "<div class='sub'>Dots on the dashed line = honest probabilities. Hover a dot.</div>"
            "<table style='width:100%;font-size:12px;margin-top:8px;font-variant-numeric:tabular-nums'>"
            "<tr class='sub'><td>bucket</td><td>said</td><td>happened</td><td>n</td></tr>"
            + "".join(f"<tr><td>{c['bucket']}</td><td>{pct(c['predicted'])}</td><td>{pct(c['actual'])}</td><td>{c['n']}</td></tr>"
                      for c in cal) + "</table>")


def _trust(t):
    from .brain import EXPERT_NAMES
    def bars(w, title):
        return (f"<div class='card'><div class='lg' style='margin-bottom:8px'>{title}</div>" + "".join(
            f"<div class='stat' style='grid-template-columns:minmax(0,150px) minmax(0,1fr) 44px'><span>{E(EXPERT_NAMES[k])}</span>"
            f"<div class='half'><i style='width:{100 * v:.0f}%;background:var(--home)'></i></div>"
            f"<span style='text-align:right'>{pct(v)}</span></div>" for k, v in sorted(w.items(), key=lambda kv: -kv[1]))
            + "</div>")
    return ("<div class='two'>" + bars(t["trust"], "Who the brain trusts · league games")
            + bars(t["trust_eur"], "Who the brain trusts · European nights") + "</div>")


def _vs_market(t):
    v = t.get("vs_market")
    if not v:
        return ("<div class='card' style='margin-top:14px'><div class='lg'>Brain vs bookmakers</div><div class='sub' "
                "style='margin-top:6px'>Builds up as matches with odds get graded: same matches, same moment, "
                "lower RPS wins.</div></div>")
    win = v["model_rps"] < v["market_rps"]
    return (f"<div class='card' style='margin-top:14px'><div class='lg' style='margin-bottom:8px'>Brain vs bookmakers · "
            f"{v['n']} graded matches with odds</div><div class='kv' style='margin-top:0'>"
            f"<div><small>Pure model</small><b>RPS {v['model_rps']:.4f}</b><small>{pct(v['model_acc'], 1)} right</small></div>"
            f"<div><small>Bookmakers</small><b>RPS {v['market_rps']:.4f}</b><small>{pct(v['market_acc'], 1)} right</small></div>"
            f"<div><small>Brain (model + market)</small><b>RPS {v['blend_rps']:.4f}</b><small>{pct(v['blend_acc'], 1)} right</small></div>"
            f"</div><div class='sub' style='margin-top:8px'>{'The model is ahead of the market so far. Small samples lie: give it a season.' if win else 'The market is still ahead, as it is for almost every model. Lower RPS = better.'}</div></div>")


def _bold_kpi(t):
    b = t.get("bold")
    live = f"{b['hits']}/{b['n']}" if b else "—"
    return (f"<div class='kpi'><small class='sub'>🔥 Bold calls (brain vs the table)</small><b>{live}</b>"
            f"<span class='sub'>live so far · backtest: brain 42%, table 30% (130 calls)</span></div>")


def _players_kpi(t):
    o = t.get("players")
    if not o:
        return ("<div class='kpi'><small class='sub'>⚽ Player picks</small><b>—</b>"
                "<span class='sub'>graded as games with player picks finish</span></div>")
    return (f"<div class='kpi'><small class='sub'>⚽ Player picks · live</small><b>{o['scorer_hits']}/{o['scorer_n']}</b>"
            f"<span class='sub'>scorers hit (brain expected {pct(o['scorer_exp'])}, got {pct(o['scorer_hits'] / max(o['scorer_n'], 1))})<br>"
            f"🟨 cards {o['card_hits']}/{o['card_n']} (expected {pct(o['card_exp'])})<br>"
            f"⭐ specials {o['special_hits']}/{o['special_n']}</span></div>")


def _own_kpi(t):
    o = t.get("own_score")
    exact = pct(t["exact"], 1) if "exact" in t else "—"
    vs = (f"vs bookmaker-implied score on {o['n']} games with odds: brain {o['own']}, market {o['market']}" if o
          else "bookmaker comparison fills in as games with odds finish")
    return (f"<div class='kpi'><small class='sub'>🔬 Exact score · own study</small><b>{exact}</b>"
            f"<span class='sub'>live hit rate · backtest 12.3% (3,437 games) · {vs}</span></div>")


def _banker_kpi(t):
    b = t.get("banker")
    live = f"{b['hits']}/{b['n']}" if b else "—"
    f = lambda x: f"{x['all']}/{x['n']} slips ({x['legs']}/{x['of']} legs)" if x else "none graded yet"
    rate = f" ({pct(b['hits'] / b['n'])}, said {pct(b['expected'])})" if b else ""
    o = t.get("odds_slips")
    odds = (f"{o['landed']}/{o['n']} slips (said {pct(o['said'])}, {o['legs']}/{o['of']} legs)" if o else "none graded yet")
    return (f"<div class='kpi'><small class='sub'>🎯 The Call · 🎟️ slips landed</small><b>{live}</b>"
            f"<span class='sub'>calls landed{rate} · backtest 86%<br>🛡️ safe 5.5+ {odds} · backtest 18-21%<br>"
            f"🧱 bankers 80% {f(t.get('slips'))} · backtest 90%<br>"
            f"🎲 mixed {f(t.get('mixed'))} · backtest 12%<br>🔥 risky {f(t.get('risky'))} · backtest ~1%</span></div>")


def _lessons(t):
    m, b = t.get("misses"), t.get("banker")
    if not m:
        return ""
    live = (f"<li>Of its <b>{m['n']}</b> wrong winner picks, <b>{m['draws']}</b> were draws and <b>{m['upsets']}</b> were upsets "
            f"(a side it gave under 30%). It was {pct(m['conf_miss'])} sure on misses vs {pct(m['conf_hit'])} on hits, so "
            "the misses were mostly the close games, not overconfidence.</li>")
    call = (f"<li>A winner pick is a coin-flip-plus. <b>The Call</b> (one safe market per game) landed {b['hits']}/{b['n']} "
            f"({pct(b['hits'] / b['n'])}): that is why every game now gets one.</li>") if b else ""
    return ("<div class='card' style='margin-top:14px'><div class='lg' style='margin-bottom:8px'>🧠 What the misses taught it</div>"
            f"<ul class='sub' style='margin:0;padding-left:18px;line-height:1.7'>{live}{call}"
            + _goal_lesson(t) +
            "<li><b>Player picks were overconfident.</b> Cards it rated 40-60% happened 21% of the time; top scorer picks said 24%, "
            "landed 18%. Retuned on 6,218 team-games: now said 21% / landed 22% for scorers, 19% / 19% for cards.</li>"
            "<li><b>Lineups matter most for players.</b> Inside the last 90 minutes it reads the confirmed XI: top scorer pick "
            "18% → 22%, top card pick 15% → 19%.</li>"
            "<li><b>It now logs its final pre-kick-off view</b> (it used to freeze a day-old one), so every call, slip and player "
            "pick gets graded.</li>"
            "<li><b>Tried and rejected</b> (no gain on 3,437 past games): lineup strength for the result, rest days, extra draw "
            "boosts, form tweaks, league goal scaling, per-market recalibration. The match model is already honest "
            "(said 43/24/32 home/draw/away, happened 44/26/31), so it keeps what works.</li></ul></div>")


def _goal_lesson(t):
    gf, late = t.get("goal_factor"), t.get("late", 0)
    out = ""
    if gf:
        out += ("<li><b>This season scores more.</b> The top five leagues average 3.07 goals a game (2.77-2.89 the last three "
                "seasons) and the live record showed it: Over 2.5 said 54%, happened 69%. The brain now learns the goal level "
                f"from its own graded predictions: expected goals x{gf[0]:.2f} home, x{gf[1]:.2f} away right now. "
                "Walk-forward test: no change on the stable 2024-26 seasons, better goals and Over 2.5 on 2026-27.</li>")
    if late:
        out += (f"<li><b>Cleaned record.</b> {late} predictions had been logged after their games were already played "
                "(the fixture source kept them as upcoming). They no longer count anywhere: every number here is a genuine "
                "pre-match call.</li>")
    return out


def record_json(brain) -> str:
    """Every graded pre-match prediction, for studying the misses later."""
    keep = ("date", "league", "home", "away", "p", "top_score", "result", "outcome", "correct", "exact_hit", "lam", "mu",
            "banker", "banker_hit", "players", "players_hit", "special", "special_hit", "market", "made_at", "first_made_at")
    rows = [{k: p[k] for k in keep if k in p} for p in brain.state.predictions
            if p.get("graded") and not p.get("duplicate") and not p.get("late")]
    return json.dumps(rows, default=float)


def _track(t):
    bt = (t.get("backtest") or {}).get("blend") or {}
    base = (t.get("backtest") or {}).get("base") or {}
    live_acc = f"{pct(t['accuracy'], 1)}" if "accuracy" in t else "—"
    kpis = (f"<div class='kpis'><div class='kpi'><small class='sub'>Graded live predictions</small><b>{t['graded']}</b>"
            f"<span class='sub'>{t['pending']} waiting for results</span></div>"
            f"<div class='kpi'><small class='sub'>Live accuracy (1X2)</small><b>{live_acc}</b>"
            f"<span class='sub'>exact score {pct(t.get('exact', 0), 1) if 'exact' in t else '—'}</span></div>"
            f"<div class='kpi'><small class='sub'>Backtest accuracy</small><b>{pct(bt.get('accuracy', 0), 1) if bt else '—'}</b>"
            f"<span class='sub'>baseline {pct(base.get('accuracy', 0), 1) if base else '—'} · {bt.get('n', 0)} matches</span></div>"
            f"<div class='kpi'><small class='sub'>Brain v{t.get('brain_version', 1)} · most trusted expert</small>"
            f"<b>{pct(t['top_trust'])}</b><span class='sub'>{E(t['top_expert'])} · draw corr {t['rho_offset']:+.3f}</span></div>"
            + _bold_kpi(t) + _banker_kpi(t) + _own_kpi(t) + _players_kpi(t) + "</div>")
    kpis += _lessons(t) + _vs_market(t) + _trust(t)
    journal = "".join(f"<li>{E(j)}</li>" for j in t.get("journal", []))
    return (kpis + "<div class='two'><div class='card'><div class='lg' style='margin-bottom:8px'>Is it honest? Calibration</div>"
            + _calibration_svg(t.get("calibration")) + "</div><div class='card'><div class='lg' style='margin-bottom:8px'>"
            "Why not 99.99%?</div><p class='sub' style='line-height:1.7;margin:0'>A football match is a low-scoring, high-luck game: "
            "about 1 in 4 matches is decided by a single deflection, penalty or keeper error. The best models in the world "
            "(and the betting markets) pick the right result about <b>50–55%</b> of the time and the exact score about "
            "<b>12–15%</b>. Anyone claiming 99% is selling something. The real goal is <b>calibration</b>: when the brain says "
            "70%, it should happen 7 times in 10. That's what the chart on the left checks.</p>"
            f"<div class='lg' style='margin:14px 0 6px'>Learning journal</div><ul class='sub' style='margin:0;padding-left:18px'>{journal}</ul></div></div>")


LEAD_SECONDS = 75 * 60       # the autopilot wakes this long before a kick-off...
SETTLE_SECONDS = 150 * 60    # ...and sleeps again once the last result has settled


def next_delay(board: dict, now: datetime | None = None) -> int:
    """Seconds until the autopilot rebuilds, or 0 = stop (nothing is on, it will be woken 75 min before the next game)."""
    now = now or datetime.now(timezone.utc)
    if board["live"]:
        return 300
    secs = lambda m: (datetime.fromisoformat(m["kickoff"]) - now).total_seconds()
    if any(secs(m) <= LEAD_SECONDS for m in board["upcoming"]):
        return 300
    if any(-secs(m) < SETTLE_SECONDS for m in board.get("finished", [])):
        return 300
    return 0


def live_data(board: dict) -> str:
    """Pre-match expected goals + feed ids for the browser-side live engine."""
    from .feeds import ESPN_CODES
    out = {}
    for m in board["live"] + board["upcoming"]:
        src = "tsdb" if m["league"] == "mar.1" else ESPN_CODES.get(m["league"])
        p = m.get("_pred") or {}
        rates = p.get("pre_match") or ({"lam": m["xg"]["home"], "mu": m["xg"]["away"]} if m.get("xg") else None)
        if src and rates:
            pr = m.get("pre_result")
            out[m["id"]] = {"src": src, "lam": round(float(rates["lam"]), 4), "mu": round(float(rates["mu"]), 4),
                            "home": m["home"], "away": m["away"],
                            "pick": max(pr, key=pr.get) if pr else None, "score": m.get("pre_score")}
    return json.dumps(out).replace("</", "<\\/")


def render(board: dict, links: dict, refresh: int = 0, leagues=None) -> str:
    from .live_js import BOARD_LIVE, FEED_JS, LIVE_ENGINE
    leagues = leagues or sorted({m["league"] for k in ("live", "upcoming", "finished") for m in board[k]})
    chips = "<button class='chip' data-lg='all'>All</button>" + "".join(
        f"<button class='chip' data-lg='{lg}'>{E(LEAGUE_SHORT.get(lg, lg))}</button>" for lg in leagues)
    live = board["live"]
    live_html = ("<div class='livegrid'>" + "".join(_live_card(m, links[m["id"]]) for m in live) + "</div>") if live else \
        "<div class='rows'><div class='empty'>No matches being played right now. Upcoming kick-offs are below.</div></div>"
    gen = board["generated"]
    refresh_txt = f" · refresh in <span id='count'>{refresh}s</span>" if refresh else ""
    problems = ("<p class='note'>Skipped: " + E("; ".join(board["problems"][:5])) + "</p>") if board["problems"] else ""
    return f"""<!DOCTYPE html><html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Match Brain · Live board</title>
<style>{CSS}</style></head><body><div class="viz-root"><div class="wrap">
<div class="top"><div><div class="brand">Match Brain <span>· live board</span></div>
<div class="meta">Brain updated <span data-utc="{gen}">{gen[11:16]} UTC</span>{refresh_txt} ·
<span style="color:var(--live)">●</span> <span id="livestamp">live scores update every 30 s</span></div></div>
<div class="chips"><div class="nav"><a class="on" href="index.html">Live board</a><a href="teams.html">Team stats</a>{ANALYST_LINK}</div>
<span style="width:10px"></span>{chips}<button class="chip" id="theme">Light / dark</button></div></div>
<h2><span class="pulse"></span>Live now · <span id="livecount">{len(live)}</span></h2>{live_html}
<h2>🎟️ Daily bet slips</h2>{_slips(board.get('slips', []))}
<p class="note" style="margin-top:6px">Odds shown are <b>fair odds</b> (1 ÷ the brain's probability, no bookmaker margin; real bookmaker prices differ). <b>Safe</b>: the whole slip is rated 80%+, so it only uses ~95% legs: 90% of backtested slips landed, with tiny odds. <b>Mixed</b>: each game's favourite play (win, over/under 2.5, both teams to score): backtest 12% land. <b>Risky</b>: bold calls plus one exact score: expect it to miss, it pays for it. Educational, not betting advice.</p>
<h2>Coming up · {len(board['upcoming'])}</h2>{_upcoming(board['upcoming'], links)}
<h2>Results · was the brain right?</h2>{_finished(board['finished'])}
<h2>Track record</h2>{_track(board['track'])}
{problems}
<p class="note">Educational model, 100% its own view: five experts (Dixon-Coles and Elo per league and across Europe, plus a shots-based performance rating; bookmaker odds are only shown beside it, never mixed in)
weighted by how well each has predicted lately; in-play Markov chain; live data from ESPN's public scoreboard.
Probabilities, not promises. Click any match for its full dashboard (exact-score grid, scorers, VAR, cards, corners, HT/FT, handicaps).</p>
</div></div><div class="tip"></div><script id="live-data" type="application/json">{live_data(board)}</script>
<script id="slip-alts" type="application/json">{slip_alts_json(board)}</script><script>{SLIP_JS}</script>
<script>{JS.replace('__REFRESH__', str(int(refresh)))}</script><script>{LIVE_ENGINE}{FEED_JS}{BOARD_LIVE}</script></body></html>"""
