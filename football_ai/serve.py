"""Local live-board server: polls the feed, re-learns when results land, serves the dashboards.

  python -m football_ai serve            -> http://localhost:8000
"""
from __future__ import annotations

import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import agent, board as bd
from . import feeds
from . import report
from . import teamstats
from . import world

TEAM_LEAGUES = ["en.1", "es.1", "de.1", "it.1", "fr.1", "pt.1", "nl.1", "be.1", "sco.1", "tr.1", "mar.1"]


class Engine:
    def __init__(self, brain, leagues, poll: int = 60, days_back: int = 2, days_ahead: int = 7):
        self.brain, self.leagues, self.poll = brain, leagues, poll
        self.days_back, self.days_ahead = days_back, days_ahead
        self.lock = threading.Lock()
        self.board = None
        self.matches = []

    def refresh(self):
        matches = feeds.window(self.leagues, self.days_back, self.days_ahead)
        with self.lock:
            before = len(self.brain.state.ingested)
            sync = self.brain.sync_feed([m for m in matches if m.league in feeds.TOP5])
            world.ingest(self.brain, [m for m in matches if m.league not in feeds.TOP5])
            if len(self.brain.state.ingested) > before:
                print(f"🧠 {len(self.brain.state.ingested) - before} new results -> learning cycle")
                self.brain.quiet = True
                self.brain.learn(refresh=False)
            self.matches = matches
            self.board = bd.build(self.brain, matches)
            if sync["unknown_teams"]:
                self.board["problems"].append("unmatched names: " + ", ".join(sync["unknown_teams"]))

    def loop(self):
        while True:
            try:
                self.refresh()
            except Exception:
                traceback.print_exc()
            time.sleep(self.poll)

    def entry(self, mid):
        if not self.board:
            return None
        for k in ("live", "upcoming"):
            for m in self.board[k]:
                if m["id"] == mid:
                    return m
        return None


def make_handler(engine: Engine):
    class H(BaseHTTPRequestHandler):
        def _send(self, body: str, ctype="text/html; charset=utf-8", code=200):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

        def do_GET(self):
            if engine.board is None:
                return self._send("<meta http-equiv='refresh' content='3'>Warming up the brain…")
            if self.path in ("/", "/index.html"):
                with engine.lock:
                    links = {m["id"]: f"/match/{m['id']}" for k in ("live", "upcoming") for m in engine.board[k]}
                    return self._send(bd.render(engine.board, links, refresh=engine.poll).replace("index.html", "/"))
            if self.path in ("/teams", "/teams.html"):
                with engine.lock:
                    return self._send(teamstats.render(engine.brain, TEAM_LEAGUES).replace("index.html", "/"))
            if self.path == "/api/board":
                with engine.lock:
                    return self._send(bd.to_json(engine.board), "application/json")
            if self.path.startswith("/match/"):
                m = engine.entry(self.path.split("/")[-1])
                if not m:
                    return self._send("Match not on the board any more. <a href='/'>Back</a>", code=404)
                page = report.render(m["_pred"], live=m["_live"])
                back = "<a href='/' style='position:fixed;left:16px;bottom:16px;z-index:9;background:#efefef;color:#191919;" \
                       "padding:8px 12px;border-radius:99px;font:13px system-ui;text-decoration:none'>← Live board</a>"
                return self._send(page.replace("</body>", back + agent.agent_html(m) + "</body>"))
            self._send("Not found", code=404)
    return H


def serve(brain, leagues, port: int = 8000, poll: int = 60):
    engine = Engine(brain, leagues, poll=poll)
    print("⏳ First fetch of live data…")
    engine.refresh()
    threading.Thread(target=engine.loop, daemon=True).start()
    print(f"🏟  Live board on http://localhost:{port}  (polling every {poll}s, Ctrl+C to stop)")
    ThreadingHTTPServer(("0.0.0.0", port), make_handler(engine)).serve_forever()


def snapshot(brain, leagues, out_dir: Path, days_back: int = 2, days_ahead: int = 7, refresh: int = 0):
    """Static version: index.html + one page per live/upcoming match."""
    engine = Engine(brain, leagues, days_back=days_back, days_ahead=days_ahead)
    engine.refresh()
    out_dir.mkdir(parents=True, exist_ok=True)
    links = {}
    for k in ("live", "upcoming"):
        for m in engine.board[k]:
            name = f"match-{m['id']}.html"
            links[m["id"]] = name
            try:        # one broken match page must never stop the whole board from deploying
                page = report.render(m["_pred"], live=m["_live"]).replace(
                    "</body>", "<a href='index.html' style='position:fixed;left:16px;bottom:16px;background:#efefef;"
                    "color:#191919;padding:8px 12px;border-radius:99px;font:13px system-ui;text-decoration:none'>← Live board</a>"
                    + agent.agent_html(m) + "</body>")
            except Exception as exc:
                print(f"  ! match page {m['home']} v {m['away']}: {exc}")
                page = f"<!DOCTYPE html><meta charset='utf-8'><p>This match page could not be built right now. <a href='index.html'>Back to the board</a></p>"
            (out_dir / name).write_text(page)
    (out_dir / "index.html").write_text(bd.render(engine.board, links, refresh=refresh))
    (out_dir / "teams.html").write_text(teamstats.render(brain, TEAM_LEAGUES))
    (out_dir / "record.json").write_text(bd.record_json(brain))
    return out_dir / "index.html", engine.board
