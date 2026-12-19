"""The browser live engine must match the Python one (same model, two languages)."""
import json
import shutil
import subprocess

import pytest

from football_ai import live as lv
from football_ai import markets as mk
from football_ai.live_js import LIVE_ENGINE

STATES = [
    (1.33, 1.28, dict(minute=66, hg=1, ag=1, hs=8, **{"as": 8}, hsot=3, asot=3, hr=0, ar=0)),
    (2.1, 0.8, dict(minute=20, hg=0, ag=1, hs=None, **{"as": None}, hsot=None, asot=None, hr=0, ar=1)),
    (1.5, 1.1, dict(minute=88, hg=2, ag=2, hs=15, **{"as": 9}, hsot=6, asot=4, hr=1, ar=0)),
    (1.4, 1.2, dict(minute=0, hg=0, ag=0, hs=None, **{"as": None}, hsot=None, asot=None, hr=0, ar=0)),
]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("lam,mu,s", STATES)
def test_js_engine_matches_python(lam, mu, s):
    js = LIVE_ENGINE + f"\nconsole.log(JSON.stringify(MB.run({lam},{mu},{json.dumps(s)})));"
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    st = lv.LiveState(minute=s["minute"], home_goals=s["hg"], away_goals=s["ag"], home_reds=s["hr"], away_reds=s["ar"],
                      home_shots=s["hs"], away_shots=s["as"], home_sot=s["hsot"], away_sot=s["asot"])
    py = lv.run(lam, mu, st)
    for k in ("home", "draw", "away"):
        assert out["result"][k] == pytest.approx(py["result"][k], abs=1e-9)
    assert out["pick"][0] == py["pick_score"][0]
    assert out["next"]["home"] == pytest.approx(py["next_goal"]["home"], abs=1e-9)
    assert out["g10"] == pytest.approx(py["goal_next_10"], abs=1e-9)
    assert out["over"]["2.5"] == pytest.approx(py["over_under"]["2.5"]["over"], abs=1e-9)
