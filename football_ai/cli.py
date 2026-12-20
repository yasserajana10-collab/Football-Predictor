"""Command line: `python -m football_ai <command>` (or `football-ai <command>` once installed)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import live as lv
from . import report
from .brain import EUROPE_EXPERTS, EXPERT_NAMES, MODEL_EXPERTS, Brain
from .data import LEAGUES

W = 22


def bar(p: float, width: int = W) -> str:
    n = int(round(p * width))
    return "█" * n + "·" * (width - n)


def line(label: str, p: float, width: int = 34):
    odds = f"@{1 / p:5.2f}" if p > 0.0005 else "     —"
    print(f"  {label:<{width}} {bar(p)} {100 * p:5.1f}%  {odds}")


def show(pred: dict, live: bool = False, top: int = 8):
    h, a = pred["teams"]["home"], pred["teams"]["away"]
    print()
    if live:
        print(f"⏱  {pred['minute']:.0f}'  {h} {pred['score']} {a}")
        rx = pred["remaining_xg"]
        print(f"   remaining xG {rx['home']:.2f} – {rx['away']:.2f} · live-form multipliers "
              f"{pred['form_multiplier']['home']:.2f} / {pred['form_multiplier']['away']:.2f}")
    else:
        xg = pred["expected_goals"]
        print(f"⚽ {h} vs {a}   ({pred['components']['league']})")
        print(f"   expected goals {xg['home']:.2f} – {xg['away']:.2f}   form {pred['context']['form']['home']} | "
              f"{pred['context']['form']['away']}")
    r = pred["result"]
    print("\n RESULT (fair odds after @)")
    line(f"{h} win", r["home"]); line("Draw", r["draw"]); line(f"{a} win", r["away"])
    print(f"\n EXACT SCORE   predicted: {pred['pick_score'][0]} ({100 * pred['pick_score'][1]:.1f}%)")
    for s, p in pred["exact_scores"][:top]:
        line(s, p)
    print("\n GOALS")
    for k in ("1.5", "2.5", "3.5"):
        line(f"Over {k}", pred["over_under"][k]["over"])
    line("Both teams to score", pred["btts"]["yes"])
    line(f"Clean sheet {h}", pred["clean_sheet"]["home"]); line(f"Clean sheet {a}", pred["clean_sheet"]["away"])
    if live:
        ng = pred["next_goal"]
        print("\n NEXT GOAL")
        line(h, ng["home"]); line(a, ng["away"]); line("No more goals", ng["none"])
        line("Goal in next 10 minutes", pred["goal_next_10"])
    else:
        fg = pred["first_goal"]
        print("\n FIRST GOAL / HALF-TIME")
        line(f"{h} scores first", fg["home"]); line(f"{a} scores first", fg["away"]); line("No goals", fg["none"])
        for k, v in pred["half_time"].items():
            line(f"HT {k}", v)
        print("\n HT/FT (top 4)")
        for k, v in sorted(pred["ht_ft"].items(), key=lambda kv: -kv[1])[:4]:
            line(k, v)
    print("\n HANDICAP")
    for k in ("-1.5", "-0.5", "+0.5", "+1.5"):
        line(f"{h} {k}", pred["asian_handicap"][k]["home"])
    inc = pred["incidents"]
    print("\n VAR / PENALTIES / CARDS / CORNERS" + (" (rest of match)" if live else ""))
    line("Any VAR overturn", inc["var"]["any_overturn"])
    line("Goal disallowed by VAR", inc["var"]["goal_disallowed"])
    line("Penalty awarded via VAR", inc["var"]["penalty_awarded_via_var"])
    line("Any penalty", inc["penalty"]["any"])
    line("Any red card", inc["cards"]["red_any"])
    line("Yellow cards over 4.5", inc["cards"]["yellows_over_4.5"])
    line("Corners over 9.5", inc["corners"]["over_9.5"])
    for side, team in (("home", h), ("away", a)):
        sc = pred["scorers"][side]
        tag = " (generic estimates; add data/squads.json)" if sc and sc[0]["estimated"] else ""
        print(f"\n ANYTIME SCORER — {team}{tag}")
        for p in sc[:4]:
            line(f"{p['name']}", p["anytime"])
    if not live:
        c = pred["confidence"]
        print(f"\n 🧠 Pick: {c['pick']} ({100 * c['pick_prob']:.0f}%), confidence {c['label']}"
              + (f", model backtest accuracy {100 * c['model_backtest_accuracy']:.0f}%"
                 if c.get("model_backtest_accuracy") else ""))
        comp = pred["components"]
        print("    experts (xG · trust): " + " | ".join(
            f"{EXPERT_NAMES[k]} {l:.2f}-{m:.2f} · {100 * comp['weights'][k]:.0f}%"
            for k, (l, m) in comp["experts"].items()))
        if pred["context"]["h2h"]:
            print("    recent H2H: " + " · ".join(pred["context"]["h2h"][-3:]))
    print()


def parse_pair(s: str | None, typ=int):
    if s is None:
        return None, None
    a, b = s.replace(":", "-").split("-")
    return typ(a), typ(b)


def build_state(args) -> lv.LiveState:
    st = lv.LiveState(minute=args.minute)
    st.home_goals, st.away_goals = parse_pair(args.score) if args.score else (0, 0)
    if args.reds:
        st.home_reds, st.away_reds = parse_pair(args.reds)
    if args.xg:
        st.home_xg, st.away_xg = parse_pair(args.xg, float)
    if args.shots:
        st.home_shots, st.away_shots = parse_pair(args.shots)
    if args.sot:
        st.home_sot, st.away_sot = parse_pair(args.sot)
    st.added_time = args.added
    return st


INTERACTIVE_HELP = """Commands:  g h|a [min]   goal          r h|a [min]  red card      m <min>  set minute
           xg <h> <a>   live xG       s <h> <a>    shots         sot <h> <a> shots on target
           add <min>    added time    html         write dashboard q         quit"""


def interactive(brain: Brain, home: str, away: str, st: lv.LiveState, neutral: bool):
    print(INTERACTIVE_HELP)
    pred = brain.live(home, away, st, neutral); show(pred, live=True, top=5)
    while True:
        try:
            cmd = input("live> ").strip().split()
        except EOFError:
            break
        if not cmd:
            continue
        c, *rest = cmd
        try:
            if c == "q":
                break
            if c == "g":
                side = "home" if rest[0].startswith("h") else "away"
                setattr(st, f"{side}_goals", getattr(st, f"{side}_goals") + 1)
                if len(rest) > 1: st.minute = float(rest[1])
            elif c == "r":
                side = "home" if rest[0].startswith("h") else "away"
                setattr(st, f"{side}_reds", getattr(st, f"{side}_reds") + 1)
                if len(rest) > 1: st.minute = float(rest[1])
            elif c == "m": st.minute = float(rest[0])
            elif c == "xg": st.home_xg, st.away_xg = float(rest[0]), float(rest[1])
            elif c == "s": st.home_shots, st.away_shots = int(rest[0]), int(rest[1])
            elif c == "sot": st.home_sot, st.away_sot = int(rest[0]), int(rest[1])
            elif c == "add": st.added_time = float(rest[0])
            elif c == "html":
                path = Path("live_dashboard.html"); path.write_text(report.render(pred, live=True))
                print(f"  wrote {path.resolve()}"); continue
            else:
                print(INTERACTIVE_HELP); continue
        except (IndexError, ValueError):
            print(INTERACTIVE_HELP); continue
        pred = brain.live(home, away, st, neutral); show(pred, live=True, top=5)


def cmd_simulate(brain: Brain, args):
    home, away = brain.resolve(args.home), brain.resolve(args.away)
    r = brain.rates(home, away)
    rng = np.random.default_rng(args.seed)
    tl = lv.simulate_events(r["lam"], r["mu"], rng)
    st = lv.LiveState()
    checkpoints = {15, 30, 45, 60, 75, 85}
    print(f"🎬 Simulated match {home} vs {away} (pre-match xG {r['lam']:.2f}-{r['mu']:.2f})")
    for minute, kind, val in tl:
        st.minute = minute
        if kind == "xg":
            st.home_xg, st.away_xg = val
            if minute in checkpoints:
                checkpoints.discard(minute)
                p = brain.live(home, away, st)
                res = p["result"]
                print(f"  {minute:>2}' {st.home_goals}-{st.away_goals}  win/draw/win {100*res['home']:4.1f}/"
                      f"{100*res['draw']:4.1f}/{100*res['away']:4.1f}  next goal H {100*p['next_goal']['home']:4.1f}% "
                      f"A {100*p['next_goal']['away']:4.1f}%  predicted {p['pick_score'][0]}")
            continue
        if kind == "goal":
            setattr(st, f"{val}_goals", getattr(st, f"{val}_goals") + 1)
            who = home if val == "home" else away
            print(f"⚽ {minute}' GOAL {who}! {st.home_goals}-{st.away_goals}")
        elif kind == "red":
            setattr(st, f"{val}_reds", getattr(st, f"{val}_reds") + 1)
            print(f"🟥 {minute}' Red card {home if val == 'home' else away}")
        p = brain.live(home, away, st)
        res = p["result"]
        print(f"     -> now {100*res['home']:.1f}% / {100*res['draw']:.1f}% / {100*res['away']:.1f}%, "
              f"predicted final {p['pick_score'][0]}")
        if args.delay: time.sleep(args.delay)
    print(f"🏁 Full time {home} {st.home_goals}-{st.away_goals} {away}")


def cmd_status(brain: Brain):
    st = brain.state
    print("🧠 BRAIN STATUS")
    print(f"  hyperparameters: {st.hyper}")
    print(f"  brain version: v{st.brain_version}")
    for scope, title in (("dom", "league games"), ("eur", "European nights")):
        w = st.weights(MODEL_EXPERTS if scope == "dom" else EUROPE_EXPERTS, scope)
        print(f"  trust on {title}: " + ", ".join(f"{EXPERT_NAMES[k]} {100*v:.0f}%" for k, v in w.items()))
    print(f"  draw calibration offset: league {st.rho_offset:+.3f}, Europe {st.rho_offset_eur:+.3f}")
    graded = [p for p in st.predictions if p["graded"] and not p.get("duplicate")]
    pending = [p for p in st.predictions if not p["graded"]]
    print(f"  predictions logged: {len(st.predictions)} (graded {len(graded)}, pending {len(pending)})")
    if graded:
        acc = np.mean([p["correct"] for p in graded]); r_ = np.mean([p["rps"] for p in graded])
        print(f"  live track record: accuracy {100*acc:.1f}%, RPS {r_:.4f}, exact-score hits "
              f"{100*np.mean([p['exact_hit'] for p in graded]):.1f}%")
    bt = st.backtest
    if bt:
        print(f"  last backtest ({', '.join(bt.get('test_seasons', []))}):")
        for k in ("base", "dc", "elo", "gdc", "gelo", "gxg", "blend"):
            if k in bt and bt[k].get("n"):
                m = bt[k]
                print(f"    {LABELS[k]:<28} n={m['n']:<5} accuracy {100*m['accuracy']:.1f}%  RPS {m['rps']:.4f}  "
                      f"logloss {m['logloss']:.4f}")
    for j in st.journal[-5:]:
        print("  · " + j)


def cmd_fixtures(brain: Brain, n: int):
    pending = sorted([p for p in brain.state.predictions if not p["graded"]], key=lambda p: p["date"])[:n]
    if not pending:
        print("No pending predictions. Run `learn` first.")
    for p in pending:
        q = p["p"]
        print(f"  {p['date']} {LEAGUES.get(p['league'], p['league']):<15} {p['home'][:22]:>22} v {p['away'][:22]:<22} "
              f"{100*q['home']:4.1f}/{100*q['draw']:4.1f}/{100*q['away']:4.1f}  xG {p['lam']:.2f}-{p['mu']:.2f}  "
              f"O2.5 {100*p['p_over25']:.0f}%  {p['top_score']}")


def cmd_sync(brain: Brain, args):
    from datetime import date, timedelta
    import pandas as pd
    from . import feeds
    brain.load_data(refresh=True)
    leagues = args.only.split(",")
    yesterday = date.today() - timedelta(days=1)
    total = {"results": 0, "incident_matches_learned": 0, "unknown_teams": set()}
    for lg in leagues:
        last = brain.matches[brain.matches.league == lg].date.max()
        start = pd.Timestamp(args.since).date() if args.since else (last + pd.Timedelta(days=1)).date()
        print(f"🔄 {lg}: fetching results {start} → {yesterday}")
        d = start
        while d <= yesterday:
            end = min(d + timedelta(days=27), yesterday)
            try:
                res = brain.sync_feed(feeds.scoreboard(lg, d, end))
                total["results"] += res["results"]; total["incident_matches_learned"] += res["incident_matches_learned"]
                total["unknown_teams"].update(res["unknown_teams"])
            except Exception as exc:
                print(f"  ! {lg} {d}: {exc}")
            d = end + timedelta(days=1)
    print(f"   stored {total['results']} results, learned incidents from {total['incident_matches_learned']} matches")
    if total["unknown_teams"]:
        print("   ! unmatched team names: " + ", ".join(sorted(total["unknown_teams"])))
    if not args.no_world:
        from . import world
        try:
            world.sync_world(brain)
            world.build_stats(brain)
        except Exception as exc:   # the cups feed being down must not stop the league update
            print(f"  ! world sync failed: {exc}")
    brain.learn(refresh=False)
    cmd_status(brain)


def print_board(b: dict):
    print(f"\n🔴 LIVE NOW ({len(b['live'])})")
    for m in b["live"]:
        r = m["result"]
        print(f"  {m['status']:>8} {m['home'][:22]:>22} {m['score'][0]}-{m['score'][1]} {m['away'][:22]:<22} "
              f"{100*r['home']:4.1f}/{100*r['draw']:4.1f}/{100*r['away']:4.1f}  next goal H {100*m['next_goal']['home']:.0f}% "
              f"A {100*m['next_goal']['away']:.0f}%  predicted final {m['pick_score'][0]}")
    print(f"\n🗓  COMING UP ({len(b['upcoming'])})")
    for m in b["upcoming"]:
        r = m["result"]
        print(f"  {m['kickoff'][:16].replace('T', ' ')} UTC {m['league_name'][:10]:<10} {m['home'][:22]:>22} v {m['away'][:22]:<22} "
              f"{100*r['home']:4.1f}/{100*r['draw']:4.1f}/{100*r['away']:4.1f}  xG {m['xg']['home']:.2f}-{m['xg']['away']:.2f}  "
              f"{m['pick_score'][0]}  O2.5 {100*m['over25']:.0f}%")
    print(f"\n🏁 RECENT RESULTS ({len(b['finished'])})")
    for m in b["finished"][:15]:
        v = ("✓" if m["correct"] else "✗") if "correct" in m else "·"
        print(f"  {v} {m['home'][:22]:>22} {m['score'][0]}-{m['score'][1]} {m['away'][:22]:<22}"
              + (f"  model: {m['pick']} {100*m['pre_result'][m['pick']]:.0f}%, predicted {m['top_score']}" if "pick" in m else ""))
    for p in b["problems"]:
        print("  ! " + p)


LABELS = {"base": "baseline (frequencies)", "dc": "Dixon-Coles (league)", "elo": "Elo (league)",
          "gdc": "Dixon-Coles (global)", "gelo": "Elo (global)", "gxg": "Performance (shots + goals)", "blend_local": "blend: league experts (v1)",
          "blend": "blend: all experts (v2)"}


def print_backtest(r: dict):
    print(f"Walk-forward backtest on {r['test_seasons']} (blend weights cross-fitted, out of sample)")
    for kind, title in (("dom", "DOMESTIC LEAGUES"), ("eur", "EUROPEAN CUPS (UCL / UEL / UECL)"), ("mar", "BOTOLA PRO")):
        d = r.get(kind)
        if not d:
            continue
        print(f"\n {title}")
        for k in ("base", "dc", "elo", "gdc", "gelo", "gxg", "blend_local", "blend"):
            m = d.get(k)
            if m and m.get("n"):
                ex = (f"  exact {100*m['exact_score_hit']:.1f}% (mode {100*m['mode_score_hit']:.1f}%)"
                      if m.get("exact_score_hit") is not None and m.get("mode_score_hit") is not None else "")
                print(f"  {LABELS[k]:<28} n={m['n']:<5} acc {100*m['accuracy']:5.1f}%  RPS {m['rps']:.4f}  "
                      f"logloss {m['logloss']:.4f}{ex}")
        w = d.get("blend_weights")
        if w:
            print("  weights: " + ", ".join(f"{LABELS[k]} {100*v:.0f}%" for k, v in w.items()))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="football-ai", description="Learning football prediction agent (educational).")
    ap.add_argument("--leagues", default=",".join(LEAGUES), help="comma list, e.g. en.1,es.1")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("learn", help="refresh data, grade past predictions, refit, predict upcoming")
    p.add_argument("--no-refresh", action="store_true")
    sub.add_parser("status", help="what the brain knows and how well it has done")
    p = sub.add_parser("fixtures", help="upcoming predictions the brain has logged"); p.add_argument("-n", type=int, default=30)

    for name in ("predict", "live", "simulate", "report"):
        p = sub.add_parser(name)
        p.add_argument("home"); p.add_argument("away")
        p.add_argument("--neutral", action="store_true")
        if name == "predict":
            p.add_argument("--json", action="store_true"); p.add_argument("--html")
        if name in ("live", "report"):
            p.add_argument("--minute", type=float, default=0.0)
            p.add_argument("--score"); p.add_argument("--reds"); p.add_argument("--xg")
            p.add_argument("--shots"); p.add_argument("--sot"); p.add_argument("--added", type=float)
            p.add_argument("-i", "--interactive", action="store_true")
            p.add_argument("--html")
        if name == "report":
            p.add_argument("--live", action="store_true", help="render an in-play dashboard")
        if name == "simulate":
            p.add_argument("--seed", type=int); p.add_argument("--delay", type=float, default=0)

    p = sub.add_parser("backtest"); p.add_argument("--seasons", type=int, default=1)
    p.add_argument("--seed", type=int, metavar="VERSION",
                   help="save this backtest's blend weights as the starting trust for brain VERSION")
    p = sub.add_parser("replay", help="watch the agent learn: relive past weeks as if they were the future")
    p.add_argument("--start", default="2025-08-15"); p.add_argument("--weeks", type=int, default=12)
    p = sub.add_parser("tune"); p.add_argument("--quick", action="store_true")
    p = sub.add_parser("add-result", help="teach a result the open feed doesn't have yet")
    p.add_argument("home"); p.add_argument("away"); p.add_argument("score"); p.add_argument("--date")
    p = sub.add_parser("log-events", help="teach real incident counts from a finished match")
    for k in ("var_overturn", "var_goal_disallowed", "var_penalty_awarded", "var_red_card", "penalty",
              "red_card", "yellow_cards", "corners"):
        p.add_argument(f"--{k.replace('_', '-')}", type=float, dest=k)
    p = sub.add_parser("teams"); p.add_argument("--league")
    BOARD = "en.1,de.1,es.1,it.1,ucl,mar.1,cafcl,cafcc"
    p = sub.add_parser("sync", help="pull recent results from the live feed (top 5 + cups + extra leagues) and learn")
    p.add_argument("--since", help="YYYY-MM-DD (default: day after the last known result)")
    p.add_argument("--only", default="en.1,de.1,es.1,it.1,fr.1", help="top-5 leagues to gap-fill")
    p.add_argument("--no-world", action="store_true", help="skip European cups and the extra leagues")
    p = sub.add_parser("board", help="live + upcoming + results board (terminal + static HTML)")
    p.add_argument("--only", default=BOARD); p.add_argument("--out", default="dashboards/board")
    p.add_argument("--days", type=int, default=7)
    p.add_argument("--refresh", type=int, default=0, help="auto-reload the page every N seconds (0 = off)")
    p.add_argument("--cadence", help="write the seconds until the next rebuild to this file (autopilot)")
    p = sub.add_parser("serve", help="auto-refreshing live board web server that keeps learning")
    p.add_argument("--only", default=BOARD); p.add_argument("--port", type=int, default=8000)
    p.add_argument("--poll", type=int, default=60)
    p = sub.add_parser("table", help="power ratings"); p.add_argument("league", nargs="?", default="en.1")

    args = ap.parse_args(argv)
    brain = Brain(leagues=args.leagues.split(","))

    if args.cmd == "learn":
        res = brain.learn(refresh=not args.no_refresh)
        if res["graded"]:
            hits = sum(p["correct"] for p in res["graded"])
            print(f"   got {hits}/{len(res['graded'])} results right")
        cmd_status(brain)
        return
    if args.cmd == "status":
        return cmd_status(brain)
    if args.cmd == "fixtures":
        return cmd_fixtures(brain, args.n)
    if args.cmd == "log-events":
        counts = {k: v for k, v in vars(args).items()
                  if k in brain.state.events and v is not None}
        brain.log_events(counts)
        print(f"Learned from {counts}. Incident model now has {brain.state.events['penalty']['n']:.0f} matches of evidence.")
        return

    if args.cmd == "sync":
        return cmd_sync(brain, args)
    brain.ready()
    if args.cmd == "board":
        from .serve import snapshot
        path, b = snapshot(brain, args.only.split(","), Path(args.out), days_ahead=args.days, refresh=args.refresh)
        print_board(b)
        print(f"\nBoard: {path.resolve()}")
        if args.cadence:
            from .board import next_delay
            Path(args.cadence).write_text(str(next_delay(b)))
        return
    if args.cmd == "serve":
        from .serve import serve
        return serve(brain, args.only.split(","), args.port, args.poll)
    if args.cmd == "predict":
        pred = brain.predict(args.home, args.away, args.neutral)
        if args.json:
            out = {k: v for k, v in pred.items() if k != "matrix"}
            print(json.dumps(out, indent=1, default=float))
        else:
            show(pred)
        if args.html:
            Path(args.html).write_text(report.render(pred)); print(f"Dashboard: {Path(args.html).resolve()}")
    elif args.cmd in ("live", "report"):
        if args.cmd == "report" and not args.live:
            pred = brain.predict(args.home, args.away, args.neutral)
            path = Path(args.html or "dashboard.html"); path.write_text(report.render(pred))
            print(f"Dashboard: {path.resolve()}"); return
        st = build_state(args)
        if getattr(args, "interactive", False):
            return interactive(brain, args.home, args.away, st, args.neutral)
        pred = brain.live(args.home, args.away, st, args.neutral)
        show(pred, live=True)
        if args.html:
            Path(args.html).write_text(report.render(pred, live=True)); print(f"Dashboard: {Path(args.html).resolve()}")
    elif args.cmd == "simulate":
        cmd_simulate(brain, args)
    elif args.cmd == "replay":
        print(f"⏪ Replaying {args.weeks} weeks from {args.start}: predict blind -> reveal -> grade -> adapt")
        print(f"  {'week of':<11} {'n':>3} {'acc':>6} {'RPS':>7} {'exact':>6}  {'trust DC':>8}  draw-corr")
        tot = []
        def cb(s):
            tot.append(s)
            print(f"  {s['week']:<11} {s['n']:>3} {100*s['accuracy']:5.1f}% {s['rps']:.4f} {100*s['exact_score_hit']:5.1f}%"
                  f"  {100*s['weight_dc']:7.0f}%  {s['rho_offset']:+.3f}")
        brain.replay(args.start, args.weeks, callback=cb)
        if tot:
            n = sum(s["n"] for s in tot)
            acc = sum(s["accuracy"] * s["n"] for s in tot) / n
            r_ = sum(s["rps"] * s["n"] for s in tot) / n
            print(f"  TOTAL {n} matches: accuracy {100*acc:.1f}%, RPS {r_:.4f}")
    elif args.cmd == "backtest":
        r = brain.backtest(seasons=args.seasons)
        brain.state.backtest = r
        if args.seed:
            brain.write_seed(r, args.seed)
            brain.seed_hedge(r["weights"]); brain.seed_hedge(r.get("weights_eur", {}), "eur")
            brain.state.rho_offset_eur = r.get("rho_eur", 0.0)
            print(f"🌱 Hedge seeded from this backtest as brain v{args.seed}")
        brain.state.save(brain.state_path)
        print_backtest(r)
    elif args.cmd == "tune":
        print("🔧 Tuning by walk-forward backtest (this takes a minute)...")
        r = brain.tune(quick=args.quick)
        print(f"✅ New settings: {brain.state.hyper}")
        print(f"   blend RPS {r['blend']['rps']:.4f}, accuracy {100*r['blend']['accuracy']:.1f}% "
              f"(baseline accuracy {100*r['base']['accuracy']:.1f}%)")
    elif args.cmd == "add-result":
        hg, ag = parse_pair(args.score)
        h, a = brain.add_result(args.home, args.away, hg, ag, args.date)
        print(f"Saved {h} {hg}-{ag} {a}. Run `learn --no-refresh` to grade and refit.")
    elif args.cmd == "teams":
        df = brain.matches
        if args.league: df = df[df.league == args.league]
        latest = df[df.season == df.season.max()]
        for t in sorted(set(latest.home) | set(latest.away)):
            print(" ", t)
    elif args.cmd == "table":
        dc, elo = brain.dc[args.league], brain.elo[args.league]
        cur = brain.matches[(brain.matches.league == args.league) &
                            (brain.matches.season == brain.matches.season.max())]
        teams = set(cur.home) | set(cur.away)
        t = dc.table().merge(elo.table(), on="team")
        t = t[t.team.isin(teams)]
        print(f"{'team':<30} {'attack':>7} {'defence':>8} {'elo':>6}")
        for r in t.itertuples():
            print(f"{r.team:<30} {r.attack:7.2f} {r.defence:8.2f} {r.elo:6.0f}")


if __name__ == "__main__":
    main()
