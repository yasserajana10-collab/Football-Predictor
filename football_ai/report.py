"""Self-contained HTML match dashboard (pre-match or live)."""
from __future__ import annotations

import html
import json

SEQ = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
       "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]

CSS = """
.viz-root{color-scheme:light;--surface-0:#f6f6f4;--surface-1:#ffffff;--line:#e4e4e0;--text-primary:#191919;
 --text-secondary:#666666;--home:#257de0;--away:#f47230;--draw:#b9b9b4;--track:#efefef;}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-0:#111111;--surface-1:#191919;--line:#2c2c2c;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --home:#338ced;--away:#e76624;--draw:#5c5c5c;--track:#262626;}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-0:#111111;--surface-1:#191919;--line:#2c2c2c;
 --text-primary:#efefef;--text-secondary:#9c9c9c;--home:#338ced;--away:#e76624;--draw:#5c5c5c;--track:#262626;}
*{box-sizing:border-box}body{margin:0}
.viz-root{font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--surface-0);
 color:var(--text-primary);padding:28px;min-height:100vh}
.wrap{max-width:1180px;margin:0 auto}
.eyebrow{font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--text-secondary)}
header{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:24px;margin:6px 0 26px}
header .team{font-size:30px;font-weight:750;letter-spacing:-.02em;line-height:1.1}
header .team.away{text-align:right}
header .mid{text-align:center}
header .score{font-size:46px;font-weight:800;letter-spacing:-.03em;font-variant-numeric:tabular-nums}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px;vertical-align:middle}
.form span{display:inline-block;width:20px;height:20px;line-height:20px;text-align:center;border-radius:4px;
 font-size:11px;font-weight:700;margin-right:3px;background:var(--track);color:var(--text-secondary)}
.grid{display:grid;grid-template-columns:repeat(12,1fr);gap:16px}
.card{background:var(--surface-1);border:1px solid var(--line);border-radius:14px;padding:18px 20px}
.c4{grid-column:span 4}.c6{grid-column:span 6}.c8{grid-column:span 8}.c12{grid-column:span 12}.c3{grid-column:span 3}
@media (max-width:900px){.c3,.c4,.c6,.c8{grid-column:span 12}header{grid-template-columns:1fr}header .team.away{text-align:left}}
h2{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:var(--text-secondary);margin:0 0 14px;font-weight:650}
.stat{font-size:34px;font-weight:780;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.sub{color:var(--text-secondary);font-size:12px}
.bar3{display:flex;gap:2px;height:14px;margin:10px 0 8px}
.bar3 div{height:100%}.bar3 div:first-child{border-radius:4px 0 0 4px}.bar3 div:last-child{border-radius:0 4px 4px 0}
.legend{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums}
.legend b{font-size:20px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:6px 4px;border-bottom:1px solid var(--line);text-align:left}
th{font-weight:600;color:var(--text-secondary);font-size:12px}
td.n,th.n{text-align:right}
tr:last-child td{border-bottom:0}
.meter{height:6px;border-radius:3px;background:var(--track);overflow:hidden;margin-top:3px}
.meter i{display:block;height:100%;border-radius:3px;background:var(--home)}
.heat{display:grid;gap:2px;font-variant-numeric:tabular-nums}
.heat div{aspect-ratio:1.5;display:flex;align-items:center;justify-content:center;border-radius:4px;font-size:11px}
.heat .ax{background:none;color:var(--text-secondary);font-weight:600}
.tip{position:fixed;pointer-events:none;background:var(--text-primary);color:var(--surface-1);padding:6px 9px;
 border-radius:6px;font-size:12px;opacity:0;transition:opacity .08s;z-index:9}
.note{color:var(--text-secondary);font-size:12px;margin-top:22px;line-height:1.6}
.toggle{float:right;background:var(--surface-1);border:1px solid var(--line);color:var(--text-primary);
 border-radius:8px;padding:5px 10px;cursor:pointer;font:inherit;font-size:12px}
.pill{display:inline-block;padding:2px 8px;border-radius:99px;background:var(--track);font-size:11px;color:var(--text-secondary)}
"""

JS = """
const tip=document.querySelector('.tip');
document.querySelectorAll('[data-tip]').forEach(el=>{
 el.addEventListener('mousemove',e=>{tip.textContent=el.dataset.tip;tip.style.opacity=1;
  tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px';});
 el.addEventListener('mouseleave',()=>tip.style.opacity=0);});
document.querySelector('.toggle').onclick=()=>{const r=document.documentElement;
 const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
 r.dataset.theme=dark?'light':'dark';};
"""


def pct(p: float, d: int = 1) -> str:
    return f"{100 * p:.{d}f}%"


def _rows(items, home=None):
    out = []
    for label, p in items:
        out.append(f"<tr><td>{html.escape(str(label))}<div class='meter'><i style='width:{100 * p:.1f}%'></i></div>"
                   f"</td><td class='n'>{pct(p)}</td><td class='n sub'>{f'{1 / p:.2f}' if p > 0.0005 else '—'}</td></tr>")
    return ("<table><tr><th>Market</th><th class='n'>Prob.</th><th class='n'>Fair odds</th></tr>"
            + "".join(out) + "</table>")


def _heat(m, home, away, n=6):
    vmax = max(m[i][j] for i in range(n) for j in range(n))
    cells = ["<div class='ax'></div>"] + [f"<div class='ax'>{j}</div>" for j in range(n)]
    for i in range(n):
        cells.append(f"<div class='ax'>{i}</div>")
        for j in range(n):
            p = m[i][j]
            k = min(int(p / vmax * (len(SEQ) - 1)), len(SEQ) - 1)
            ink = "#191919" if k < 6 else "#ffffff"
            bg = SEQ[k] if p >= 0.005 else "var(--track)"
            label = f"{100 * p:.0f}" if p >= 0.01 else ""
            cells.append(f"<div style='background:{bg};color:{ink}' "
                         f"data-tip='{html.escape(home)} {i} - {j} {html.escape(away)}: {pct(p, 2)}'>{label}</div>")
    return (f"<div class='heat' style='grid-template-columns:28px repeat({n},1fr)'>{''.join(cells)}</div>"
            f"<div class='sub' style='margin-top:8px'>Rows: {html.escape(home)} goals · Columns: "
            f"{html.escape(away)} goals · cell = % chance</div>")



def form_html(s):
    return "<span class='form'>" + "".join(f"<span>{c}</span>" for c in s) + "</span>" if s else ""


def _season_card(season: dict, home: str, away: str) -> str:
    """Season-so-far comparison of the two teams (how they have really been doing)."""
    e = html.escape
    h, a = season.get("home"), season.get("away")
    if not h or not a:
        return ""
    def f(v, d=2, pct=False):
        if v is None:
            return "—"
        return f"{100 * v:.0f}%" if pct else f"{v:.{d}f}"
    rows = [("League position", f"{h['pos']}", f"{a['pos']}", None),
            ("Points per game", f(h["ppg"]), f(a["ppg"]), (h["ppg"], a["ppg"], 1)),
            ("Last 5: points per game", f(h["ppg_last5"]), f(a["ppg_last5"]), (h["ppg_last5"], a["ppg_last5"], 1)),
            ("At home / away (PPG)", f(h["ppg_home"]), f(a["ppg_away"]), (h["ppg_home"] or 0, a["ppg_away"] or 0, 1)),
            ("Goals scored per game", f(h["gf_pg"]), f(a["gf_pg"]), (h["gf_pg"], a["gf_pg"], 1)),
            ("Goals conceded per game", f(h["ga_pg"]), f(a["ga_pg"]), (h["ga_pg"], a["ga_pg"], -1)),
            ("Chances created (xG/game)", f(h.get("xg_pg")), f(a.get("xg_pg")), (h.get("xg_pg") or 0, a.get("xg_pg") or 0, 1)),
            ("Chances allowed (xGA/game)", f(h.get("xga_pg")), f(a.get("xga_pg")), (h.get("xga_pg") or 0, a.get("xga_pg") or 0, -1)),
            ("Shots on target per game", f(h.get("sot_pg"), 1), f(a.get("sot_pg"), 1), (h.get("sot_pg") or 0, a.get("sot_pg") or 0, 1)),
            ("Clean sheets", f(h["clean_sheets"], pct=True), f(a["clean_sheets"], pct=True), (h["clean_sheets"], a["clean_sheets"], 1)),
            ("Both teams scored", f(h["btts"], pct=True), f(a["btts"], pct=True), None),
            ("Over 2.5 goals", f(h["over25"], pct=True), f(a["over25"], pct=True), None)]
    body = ""
    for label, hv, av, cmp_ in rows:
        hb = ab = ""
        if cmp_ and cmp_[0] != cmp_[1]:
            better_home = (cmp_[0] > cmp_[1]) == (cmp_[2] > 0)
            hb, ab = ("font-weight:700;color:var(--home)", "") if better_home else ("", "font-weight:700;color:var(--away)")
        body += (f"<tr><td style='{hb}'>{hv}</td><td class='sub' style='text-align:center'>{e(label)}</td>"
                 f"<td class='n' style='{ab}'>{av}</td></tr>")
    form = (f"<tr><td>{form_html(h['form'])}</td><td class='sub' style='text-align:center'>Last 5</td>"
            f"<td class='n'>{form_html(a['form'])}</td></tr>")
    return (f"<div class='card c12'><h2>Season so far · {e(home)} vs {e(away)}</h2><table style='width:100%'>"
            f"<tr><th>{e(home)}</th><th></th><th class='n'>{e(away)}</th></tr>{form}{body}</table>"
            "<div class='sub' style='margin-top:6px'>xG is shot-based (shots on target × 0.32). Highlight = the better side on that number.</div></div>")

def render(pred: dict, live: bool = False) -> str:
    home, away = pred["teams"]["home"], pred["teams"]["away"]
    r = pred["result"]
    m = pred["matrix"].tolist() if hasattr(pred["matrix"], "tolist") else pred["matrix"]
    e = esc = html.escape

    if live:
        mid = (f"<div class='eyebrow'>LIVE · {pred['minute']:.0f}'</div><div class='score'>{e(pred['score'])}</div>"
               f"<div class='sub'>remaining xG {pred['remaining_xg']['home']:.2f} – {pred['remaining_xg']['away']:.2f}</div>")
    else:
        xg = pred["expected_goals"]
        mid = (f"<div class='eyebrow'>Expected goals</div><div class='score'>{xg['home']:.2f} – {xg['away']:.2f}</div>"
               f"<div class='sub'>{e(pred['confidence']['label'])} confidence</div>")

    form = pred.get("context", {}).get("form", {})

    bar = (f"<div class='bar3'><div style='flex:{r['home']};background:var(--home)' data-tip='{e(home)} win {pct(r['home'])}'></div>"
           f"<div style='flex:{r['draw']};background:var(--draw)' data-tip='Draw {pct(r['draw'])}'></div>"
           f"<div style='flex:{r['away']};background:var(--away)' data-tip='{e(away)} win {pct(r['away'])}'></div></div>"
           f"<div class='legend'><div><span class='dot' style='background:var(--home)'></span>{e(home)}<br><b>{pct(r['home'])}</b></div>"
           f"<div style='text-align:center'><span class='dot' style='background:var(--draw)'></span>Draw<br><b>{pct(r['draw'])}</b></div>"
           f"<div style='text-align:right'><span class='dot' style='background:var(--away)'></span>{e(away)}<br><b>{pct(r['away'])}</b></div></div>")

    ou = pred["over_under"]
    goals_rows = [(f"Over {k}", v["over"]) for k, v in ou.items()] + [("Both teams score", pred["btts"]["yes"])]
    if live:
        ng = pred["next_goal"]
        flow_rows = [(f"Next goal: {home}", ng["home"]), (f"Next goal: {away}", ng["away"]), ("No more goals", ng["none"]),
                     ("Goal in next 10 min", pred["goal_next_10"]), ("Goal in next 15 min", pred["goal_next_15"])]
        flow_title = "Next goal"
    else:
        fg = pred["first_goal"]
        flow_rows = [(f"First goal: {home}", fg["home"]), (f"First goal: {away}", fg["away"]), ("No goal (0-0)", fg["none"])]
        flow_rows += [(f"HT: {k}", v) for k, v in pred["half_time"].items()]
        flow_title = "First goal & half-time"

    side_rows = [(f"Clean sheet {home}", pred["clean_sheet"]["home"]), (f"Clean sheet {away}", pred["clean_sheet"]["away"]),
                 (f"{home} win to nil", pred["win_to_nil"]["home"]), (f"{away} win to nil", pred["win_to_nil"]["away"]),
                 (f"Double chance 1X", pred["double_chance"]["1X"]), (f"Double chance X2", pred["double_chance"]["X2"])]
    ah_rows = [(f"{home} {k}" + (f"  (push {pct(v['push'])})" if v["push"] > 0.0005 else ""), v["home"])
               for k, v in pred["asian_handicap"].items()]

    inc = pred["incidents"]
    inc_rows = [("Any VAR overturn", inc["var"]["any_overturn"]), ("Goal disallowed by VAR", inc["var"]["goal_disallowed"]),
                ("Penalty awarded via VAR", inc["var"]["penalty_awarded_via_var"]), ("Red card via VAR", inc["var"]["red_card_via_var"]),
                ("Any penalty", inc["penalty"]["any"]), (f"Penalty to {home}", inc["penalty"]["home_awarded"]),
                (f"Penalty to {away}", inc["penalty"]["away_awarded"]), ("Any red card", inc["cards"]["red_any"]),
                ("Yellows over 4.5", inc["cards"]["yellows_over_4.5"]), ("Corners over 9.5", inc["corners"]["over_9.5"])]

    def scorer_table(lst, side):
        rows = "".join(f"<tr><td>{e(p['name'])} <span class='pill'>{e(p['pos'])}</span></td>"
                       f"<td class='n'>{pct(p['anytime'])}</td><td class='n'>{pct(p['first'])}</td><td class='n'>{pct(p['two_plus'])}</td>"
                       f"<td class='n'>{pct(p['yellow']) if 'yellow' in p else '–'}</td></tr>"
                       for p in lst[:6])
        flag = "<div class='sub'>No player data for this team yet: generic position estimates.</div>" \
            if lst and lst[0]["estimated"] else ""
        return (f"<h2><span class='dot' style='background:var(--{side})'></span>{e(home if side == 'home' else away)} scorers</h2>"
                f"<table><tr><th>Player</th><th class='n'>Anytime</th><th class='n'>First</th><th class='n'>2+</th><th class='n'>Yellow</th></tr>{rows}</table>{flag}")

    scores = "".join(f"<tr><td>{e(s)}</td><td class='n'>{pct(p)}</td><td class='n sub'>{f'{1 / p:.1f}' if p > 1e-9 else '–'}</td></tr>"
                     for s, p in pred["exact_scores"][:10])

    extra = ""
    if not live:
        htft = sorted(pred["ht_ft"].items(), key=lambda kv: -kv[1])[:6]
        ctx = pred.get("context", {})
        h2h = "".join(f"<tr><td>{e(x)}</td></tr>" for x in ctx.get("h2h", [])) or "<tr><td class='sub'>No recent meetings in data</td></tr>"
        comp = pred["components"]
        from .brain import EXPERT_NAMES
        model = (" · ".join(f"{EXPERT_NAMES[k]} {l:.2f}–{m:.2f} ({comp['weights'][k]:.0%})"
                            for k, (l, m) in comp["experts"].items()) + f" · rho {comp['rho']:+.3f}")
        elo = ctx.get("elo")
        elo_html = f"<div class='sub'>Elo {elo['home']:.0f} vs {elo['away']:.0f}</div>" if elo else ""
        extra = _season_card(pred.get("season") or {}, home, away) + (f"<div class='card c6'><h2>HT / FT</h2>{_rows([(k, v) for k, v in htft])}</div>"
                 f"<div class='card c6'><h2>Head to head (recent)</h2><table>{h2h}</table>"
                 f"<h2 style='margin-top:18px'>Model</h2><div class='sub'>{e(model)}</div>{elo_html}</div>")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(home)} vs {e(away)} — Match Brain</title><style>{CSS}</style></head>
<body><div class="viz-root"><div class="wrap">
<button class="toggle">Light / dark</button>
<div class="eyebrow">Match Brain · educational football model{' · in-play' if live else ' · pre-match'}</div>
<header><div><div class="team">{e(home)}</div>{form_html(form.get('home', ''))}</div>
<div class="mid">{mid}</div>
<div class="team away"><div>{e(away)}</div>{form_html(form.get('away', ''))}</div></header>
<div class="grid">
<div class="card c8"><h2>Match result</h2>{bar}</div>
<div class="card c4"><h2>Predicted score</h2><div class="stat">{e(pred['pick_score'][0])}</div>
<div class="sub">{pct(pred['pick_score'][1])} chance{
    f" (the single most likely cell is {e(pred['exact_scores'][0][0])} at {pct(pred['exact_scores'][0][1])}, but the favourite should win)"
    if pred['exact_scores'][0][0] != pred['pick_score'][0] else ""}. Even the best exact score is rare: read the whole grid.</div></div>
<div class="card c6"><h2>Exact score grid</h2>{_heat(m, home, away)}</div>
<div class="card c6"><h2>Top exact scores</h2><table><tr><th>Score</th><th class='n'>Prob.</th><th class='n'>Fair odds</th></tr>{scores}</table></div>
<div class="card c4"><h2>Goals</h2>{_rows(goals_rows)}</div>
<div class="card c4"><h2>{flow_title}</h2>{_rows(flow_rows)}</div>
<div class="card c4"><h2>Sides</h2>{_rows(side_rows)}</div>
<div class="card c6">{scorer_table(pred['scorers']['home'], 'home')}</div>
<div class="card c6">{scorer_table(pred['scorers']['away'], 'away')}</div>
<div class="card c6"><h2>VAR, penalties, cards, corners{' — rest of match' if live else ''}</h2>{_rows(inc_rows)}
<div class="sub" style="margin-top:8px">{'Counts from now to full time. ' if live else ''}Expected yellows {inc['cards']['expected_yellows']:.1f} · expected corners {inc['corners']['expected']:.1f}.
Incident rates start from league priors and learn from logged matches.</div></div>
<div class="card c6"><h2>Asian handicap ({e(home)})</h2>{_rows(ah_rows)}</div>
{extra}
</div>
<p class="note">For education. Probabilities come from a statistical model of goals (Dixon-Coles + Elo experts per league and across Europe, plus the betting market, in-play
Markov chain). Football is noisy: a well-calibrated 60% pick still loses 4 times in 10. Fair odds = 1 / probability, no margin.</p>
</div></div><div class="tip"></div><script>{JS}</script></body></html>"""
