"""The match agent answers questions about one game from the live state (driven under node)."""
import json
import re
import shutil
import subprocess

import pytest

from football_ai.agent import AGENT_LOGIC, agent_data
from football_ai.live_js import FEED_JS, LIVE_ENGINE

D = {"id": "1", "src": "ita.1", "home": "AC Milan", "away": "Como 1907", "kickoff": "2026-12-19T17:00:00+00:00",
     "lam": 1.33, "mu": 1.28, "pre": {"home": 0.38, "draw": 0.26, "away": 0.36}, "pick": "home", "score": "1-1",
     "inc": {"red": 0.22, "pen": 0.22, "var": 0.23, "yellows": 4.7, "corners": 9.5}}
S = {"state": "in", "status": "70'", "minute": 70, "hg": 1, "ag": 1, "hr": 0, "ar": 0, "hs": 10, "as": 8,
     "hsot": 3, "asot": 3, "tl": [{"min": "40'", "side": "home", "who": "Christian Pulisic", "goal": True},
                                  {"min": "62'", "side": "away", "who": "Nico Paz", "goal": True}]}


def ask(questions, state=S, data=D):
    js = (LIVE_ENGINE + FEED_JS + AGENT_LOGIC +
          f"\nconst S={json.dumps(state)},D={json.dumps(data)};"
          f"console.log(JSON.stringify({json.dumps(questions)}.map(q=>MBA.answer(q,S,D).text)));")
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    return [re.sub("<[^>]+>", "", a) for a in json.loads(out)]


def pcts(text):
    return [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)%", text)]


node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


@node
def test_agent_understands_the_common_questions():
    win, nxt, comeback, over, btts, exact, window, whatif, como, summary, helpme = ask([
        "who wins?", "who scores next", "can milan come back?", "over 2.5?", "both teams to score?",
        "will it end 2-1?", "goal in the next 10 min?", "what if Como score now?", "will Como score again?",
        "what's happening", "help"])
    assert "Brain's call" in win and abs(sum(pcts(win)[:3]) - 100) < 2
    assert "Next goal" in nxt and len(pcts(nxt)) == 3
    assert "level" in comeback                       # 1-1: no comeback needed
    assert "over 2.5" in over.lower() or "Expected final total" in over
    assert "Both have already scored" in btts
    assert "AC Milan 2–1 Como 1907" in exact and pcts(exact)[0] < 50
    assert "next 10 minutes" in window and 0 < pcts(window)[0] < 60
    assert "If Como 1907 score" in whatif and "1–2" in whatif
    assert "Como 1907 score again" in como
    assert "Pulisic" in summary and "Nico Paz" in summary
    assert "Ask me anything" in helpme


@node
def test_agent_handles_a_trailing_side_and_full_time():
    trail = dict(S, ag=2, tl=[])
    (cb,) = ask(["can milan come back"], trail)
    assert "AC Milan trail by 1" in cb
    done = dict(S, state="post", hg=1, ag=1)
    (ft,) = ask(["who won?"], done)
    assert "It's over" in ft and "nailed the exact score" in ft


def test_agent_data_from_a_board_entry():
    m = {"id": "9", "league": "en.1", "home": "A", "away": "B", "kickoff": "2026-12-20T15:00:00+00:00",
         "pre_score": "2-1", "_live": False,
         "_pred": {"pre_match": {"lam": 1.6, "mu": 0.9}, "result": {"home": 0.5, "draw": 0.3, "away": 0.2},
                   "incidents": {"cards": {"red_any": 0.2}}}}
    d = agent_data(m)
    assert d["src"] == "eng.1" and d["pick"] == "home" and d["inc"]["red"] == 0.2 and "state" not in d
