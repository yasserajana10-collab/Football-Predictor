"""Season statistics: how every team is doing this season, from results and per-match shot data.

Used by the "Teams" page of the live board and the "Season so far" card on each match page.
"""
from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from .brain import EUROPE, XG_PER_OFF, XG_PER_SOT

E = html.escape
DOMESTIC_NAMES = {"en.1": "Premier League", "es.1": "La Liga", "de.1": "Bundesliga", "it.1": "Serie A",
                  "fr.1": "Ligue 1", "pt.1": "Liga Portugal", "nl.1": "Eredivisie", "be.1": "Belgian Pro League",
                  "sco.1": "Scottish Premiership", "tr.1": "Süper Lig", "mar.1": "Botola Pro"}


def _season_matches(brain, league: str) -> pd.DataFrame:
    df = brain.matches[brain.matches.league == league]
    if df.empty:
        return df
    return df[df.season == df.season.max()]


def _stats_for(brain, league: str, since) -> pd.DataFrame:
    st = brain.stats
    if st is None or st.empty:
        return pd.DataFrame()
    return st[(st.league == league) & (st.date >= since)]


def _power(brain, team: str) -> float | None:
    """Expected goal difference per match against an average team on a neutral pitch."""
    for model in (brain.gxg, brain.gdc):
        if model is not None and model.has(team):
            a, d = model.strength(team)
            return float(math.exp(model.intercept + a) - math.exp(model.intercept - d))
    return None


def team_rows(brain, league: str) -> list[dict]:
    """League table + performance numbers for the current season."""
    df = _season_matches(brain, league)
    if df.empty:
        return []
    stats = _stats_for(brain, league, df.date.min())
    teams = sorted(set(df.home) | set(df.away))
    rows = []
    for t in teams:
        g = df[(df.home == t) | (df.away == t)].sort_values("date")
        home = g.home == t
        gf = np.where(home, g.hg, g.ag).astype(float); ga = np.where(home, g.ag, g.hg).astype(float)
        pts = np.where(gf > ga, 3, np.where(gf == ga, 1, 0))
        n = len(g)
        if n == 0:
            continue
        s = stats[(stats.home == t) | (stats.away == t)] if not stats.empty else stats
        pick = lambda hcol, acol: np.where(sh, s[hcol], s[acol]).astype(float)
        row = {"team": t, "p": n, "w": int((pts == 3).sum()), "d": int((pts == 1).sum()), "l": int((pts == 0).sum()),
               "gf": int(gf.sum()), "ga": int(ga.sum()), "gd": int(gf.sum() - ga.sum()), "pts": int(pts.sum()),
               "ppg": pts.mean(), "form": "".join("W" if p == 3 else "D" if p == 1 else "L" for p in pts[-5:]),
               "ppg_last5": pts[-5:].mean(), "ppg_home": pts[home.to_numpy()].mean() if home.any() else None,
               "ppg_away": pts[~home.to_numpy()].mean() if (~home).any() else None,
               "gf_pg": gf.mean(), "ga_pg": ga.mean(),
               "clean_sheets": float((ga == 0).mean()), "btts": float(((gf > 0) & (ga > 0)).mean()),
               "over25": float((gf + ga > 2.5).mean()), "failed_to_score": float((gf == 0).mean()),
               "power": _power(brain, t)}
        if len(s):
            sh = s.home == t
            sot_f, sot_a = pick("h_sot", "a_sot"), pick("a_sot", "h_sot")
            sh_f, sh_a = pick("h_shots", "a_shots"), pick("a_shots", "h_shots")
            xg_f = XG_PER_SOT * sot_f + XG_PER_OFF * (sh_f - sot_f)
            xg_a = XG_PER_SOT * sot_a + XG_PER_OFF * (sh_a - sot_a)
            g_f = np.where(sh, s.hg, s.ag).astype(float); g_a = np.where(sh, s.ag, s.hg).astype(float)
            poss = pick("h_possession", "a_possession"); cor = pick("h_corners", "a_corners")
            row.update(n_stats=len(s), shots_pg=np.nanmean(sh_f), shots_against_pg=np.nanmean(sh_a),
                       sot_pg=np.nanmean(sot_f), sot_against_pg=np.nanmean(sot_a),
                       xg_pg=np.nanmean(xg_f), xga_pg=np.nanmean(xg_a),
                       conversion=float(g_f.sum() / max(sh_f.sum(), 1)),
                       finishing=float(g_f.sum() - xg_f.sum()), keeping=float(xg_a.sum() - g_a.sum()),
                       possession=float(np.nanmean(poss)) if np.isfinite(poss).any() else None,
                       corners_pg=float(np.nanmean(cor)) if np.isfinite(cor).any() else None)
        rows.append(row)
    pw = [r["power"] for r in rows if r["power"] is not None]
    if pw:   # centre on the league: + = better than this league's average side
        avg = float(np.mean(pw))
        for r in rows:
            if r["power"] is not None:
                r["power_abs"], r["power"] = r["power"], r["power"] - avg
    rows.sort(key=lambda r: (-r["pts"], -r["gd"], -r["gf"], r["team"]))
    for i, r in enumerate(rows, 1):
        r["pos"] = i
    return rows


def team_summary(brain, team: str) -> dict | None:
    lg = brain.league_of(team)
    if lg in EUROPE or lg == "other":
        return None
    for r in team_rows_cached(brain, lg):
        if r["team"] == team:
            return {**r, "league": lg}
    return None


def team_rows_cached(brain, league: str) -> list[dict]:
    cache = brain.__dict__.setdefault("_team_rows", {})
    key = (league, len(brain.matches), len(brain.stats))
    if key not in cache:
        cache[key] = team_rows(brain, league)
    return cache[key]


# ----------------------------------------------------------------------------- HTML
def _f(v, d=1, pct=False, sign=False):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "—"
    if pct:
        return f"{100 * v:.0f}%"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _form(s):
    return "".join(f"<i class='fm {c}' title='{ {'W': 'Win', 'D': 'Draw', 'L': 'Loss'}[c] }'>{c}</i>" for c in s)


def _trend(r):
    d = r["ppg_last5"] - r["ppg"]
    if abs(d) < 0.25:
        return "<span class='sub'>steady</span>"
    return f"<span style='color:var({'--good' if d > 0 else '--live'})'>{'▲ rising' if d > 0 else '▼ dipping'}</span>"


def _luck(r):
    """Goals vs shot quality: positive = scoring/conceding better than chances suggest (often regresses)."""
    if "finishing" not in r:
        return "—"
    net = r["finishing"] + r["keeping"]
    tip = (f"Scored {r['finishing']:+.1f} vs chances created, conceded {-r['keeping']:+.1f} vs chances allowed. "
           "Big positive numbers tend to fade; big negative ones tend to bounce back.")
    col = "var(--good)" if net > 2 else "var(--live)" if net < -2 else "var(--text-secondary)"
    return f"<span data-tip='{E(tip)}' style='color:{col}'>{net:+.1f}</span>"


def league_table_html(brain, league: str) -> str:
    rows = team_rows_cached(brain, league)
    if not rows:
        return "<div class='empty'>No matches this season yet.</div>"
    pw = [r["power"] for r in rows if r["power"] is not None]
    pmax = max(abs(min(pw, default=0)), abs(max(pw, default=1)), 0.1)
    head = ("<tr><th>#</th><th class='l'>Team</th><th>P</th><th>W</th><th>D</th><th>L</th><th>GD</th><th>Pts</th>"
            "<th class='l'>Last 5</th><th>Trend</th><th data-tip='Brain rating: expected goal difference per match vs the league average side'>Power</th>"
            "<th>Goals<br>for/ag</th><th data-tip='Shot-based expected goals per match (created / allowed)'>xG<br>for/ag</th>"
            "<th>Shots on<br>target f/a</th><th data-tip='Goals minus chance quality, both ends. Positive = riding luck or elite finishing'>Luck</th>"
            "<th>Home<br>PPG</th><th>Away<br>PPG</th><th>Clean<br>sheets</th><th>BTTS</th><th>Over<br>2.5</th><th>Poss.</th></tr>")
    body = []
    for r in rows:
        bar = ""
        if r["power"] is not None:
            w = 50 * abs(r["power"]) / pmax
            side = "left:50%" if r["power"] >= 0 else f"left:{50 - w:.1f}%"
            col = "var(--home)" if r["power"] >= 0 else "var(--away)"
            bar = (f"<div class='pw'><i style='{side};width:{w:.1f}%;background:{col}'></i></div>"
                   f"<small>{r['power']:+.2f}</small>")
        body.append(
            f"<tr><td class='sub'>{r['pos']}</td><td class='l'><b>{E(r['team'])}</b></td><td>{r['p']}</td><td>{r['w']}</td>"
            f"<td>{r['d']}</td><td>{r['l']}</td><td>{r['gd']:+d}</td><td><b>{r['pts']}</b></td>"
            f"<td class='l'>{_form(r['form'])}</td><td>{_trend(r)}</td><td class='pwc'>{bar}</td>"
            f"<td>{_f(r['gf_pg'])} / {_f(r['ga_pg'])}</td><td>{_f(r.get('xg_pg'))} / {_f(r.get('xga_pg'))}</td>"
            f"<td>{_f(r.get('sot_pg'))} / {_f(r.get('sot_against_pg'))}</td><td>{_luck(r)}</td>"
            f"<td>{_f(r['ppg_home'], 2)}</td><td>{_f(r['ppg_away'], 2)}</td><td>{_f(r['clean_sheets'], pct=True)}</td>"
            f"<td>{_f(r['btts'], pct=True)}</td><td>{_f(r['over25'], pct=True)}</td>"
            f"<td>{_f(r.get('possession'), 0)}{'%' if r.get('possession') is not None else ''}</td></tr>")
    return f"<div class='tw'><table class='tt'>{head}{''.join(body)}</table></div>"


def insights(brain, league: str) -> list[str]:
    rows = [r for r in team_rows_cached(brain, league) if r["p"] >= 5]
    if not rows:
        return []
    out = []
    hot = max(rows, key=lambda r: r["ppg_last5"] - r["ppg"])
    cold = min(rows, key=lambda r: r["ppg_last5"] - r["ppg"])
    out.append(f"🔥 <b>{E(hot['team'])}</b> are flying: {hot['ppg_last5']:.1f} pts/game over the last 5 vs {hot['ppg']:.1f} all season.")
    out.append(f"🧊 <b>{E(cold['team'])}</b> are struggling: {cold['ppg_last5']:.1f} pts/game over the last 5 vs {cold['ppg']:.1f} all season.")
    lucky = [r for r in rows if "finishing" in r]
    if lucky:
        hi = max(lucky, key=lambda r: r["finishing"] + r["keeping"])
        lo = min(lucky, key=lambda r: r["finishing"] + r["keeping"])
        out.append(f"🍀 <b>{E(hi['team'])}</b> have {hi['finishing'] + hi['keeping']:+.1f} goals more (net) than their chances suggest: "
                   "results may cool off.")
        out.append(f"📈 <b>{E(lo['team'])}</b> have {lo['finishing'] + lo['keeping']:+.1f} goals (net) vs their chances: "
                   "playing better than the table says.")
    best = max((r for r in rows if r["power"] is not None), key=lambda r: r["power"], default=None)
    if best:
        out.append(f"💪 Strongest on the brain's ratings: <b>{E(best['team'])}</b> ({best['power']:+.2f} goals/match better than the league's average side).")
    return out


CSS = """
.tw{overflow-x:auto;background:var(--surface-1);border:1px solid var(--line);border-radius:16px}
.tt{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
.tt th{font-size:11px;font-weight:600;color:var(--text-secondary);text-align:right;padding:10px 10px;border-bottom:1px solid var(--line);
 position:sticky;top:0;background:var(--surface-1);vertical-align:bottom;line-height:1.25}
.tt td{text-align:right;padding:8px 10px;border-bottom:1px solid var(--line)}
.tt .l{text-align:left}.tt tr:hover td{background:var(--surface-2)}
.fm{display:inline-block;width:18px;height:18px;line-height:18px;border-radius:5px;margin-right:2px;font-style:normal;
 font-size:10px;font-weight:700;text-align:center;color:#fff}
.fm.W{background:var(--good)}.fm.D{background:var(--draw)}.fm.L{background:var(--live)}
.pwc{min-width:120px}.pw{position:relative;height:6px;background:var(--track);border-radius:3px;margin-bottom:2px}
.pw i{position:absolute;top:0;height:100%;border-radius:3px}.pwc small{color:var(--text-secondary)}
.ins{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px;margin:0 0 14px}
.ins div{background:var(--surface-1);border:1px solid var(--line);border-radius:12px;padding:10px 14px;font-size:13px}
"""


def render(brain, leagues: list[str], refresh: int = 0) -> str:
    from . import board as bd
    leagues = [lg for lg in leagues if team_rows_cached(brain, lg)]
    chips = "".join(f"<button class='chip' data-lg='{lg}'>{E(DOMESTIC_NAMES.get(lg, lg))}</button>" for lg in leagues)
    sections = "".join(
        f"<section data-league='{lg}'><h2>{E(DOMESTIC_NAMES.get(lg, lg))} · season so far</h2>"
        f"<div class='ins'>{''.join(f'<div>{i}</div>' for i in insights(brain, lg))}</div>"
        f"{league_table_html(brain, lg)}</section>" for lg in leagues)
    js = bd.JS.replace("set(localStorage.getItem(key)||'all');",
                       f"set(localStorage.getItem('mb-team-lg')||'{leagues[0] if leagues else ''}');") \
        .replace("const key='mb-league'", "const key='mb-team-lg'").replace("__REFRESH__", "0")
    return f"""<!DOCTYPE html><html lang="en" data-theme="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Match Brain · Team stats</title>
<style>{bd.CSS}{CSS}</style></head><body><div class="viz-root"><div class="wrap">
<div class="top"><div><div class="brand">Match Brain <span>· team stats</span></div>
<div class="meta">How every team is really doing: results, chances created and allowed, form and luck</div></div>
<div class="nav"><a href="index.html">Live board</a><a class="on" href="teams.html">Team stats</a>{bd.ANALYST_LINK}
<button class="chip" id="theme">Light / dark</button></div></div>
<div class="chips" style="margin-bottom:6px">{chips}</div>
{sections}
<p class="note">xG here is shot-based: each shot on target is worth about {XG_PER_SOT:.2f} goals (fitted on 10,000+ matches).
Power = the brain's rating: expected goal difference per match against the league's average side. Luck = actual goals minus chance
quality at both ends; it tends to even out. Hover the headers for definitions.</p>
</div></div><div class="tip"></div><script>{js}</script></body></html>"""
