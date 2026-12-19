import json,sys
from pathlib import Path
sys.path.insert(0,'.')
from football_ai.brain import Brain
from football_ai.serve import snapshot
BOARD="en.1,de.1,es.1,it.1,ucl,mar.1"
from football_ai import teamstats
b=Brain(quiet=True); b.ready()
_,bd=snapshot(b,BOARD.split(","),Path(sys.argv[1])/"site",days_ahead=7)
r4=lambda x:round(float(x),4)
def team(t):
    s=teamstats.team_summary(b,t)
    if not s: return None
    keys=["p","w","d","l","pts","ppg","gf","ga","form","ppg_last5","home_ppg","away_ppg","xg_pg","xga_pg","sot_pg","finishing","keeping","power"]
    return {k:(r4(s[k]) if isinstance(s.get(k),float) else s.get(k)) for k in keys if k in s}
out=[]
for kind in ("live","upcoming"):
    for m in bd[kind]:
        p=m["_pred"]; rates=p.get("pre_match") or {"lam":p["expected_goals"]["home"],"mu":p["expected_goals"]["away"]}
        pre=m.get("pre_result") or p["result"]
        out.append({"id":m["id"],"league":m["league_name"],"kickoff":m["kickoff"],"home":m["home"],"away":m["away"],
          "live":kind=="live","lam":r4(rates["lam"]),"mu":r4(rates["mu"]),
          "pre":{k:r4(v) for k,v in pre.items()},
          "score_pick":m.get("pre_score") or p["pick_score"][0],
          "top_scores":[[s,r4(q)] for s,q in (p.get("exact_scores") or [])[:5]] if kind=="upcoming" else None,
          "over25":r4(p["over_under"]["2.5"]["over"]) if "over_under" in p and kind=="upcoming" else None,
          "btts":r4(p["btts"]["yes"]) if kind=="upcoming" else None,
          "bold":p.get("bold"),"confidence":(p.get("confidence") or {}).get("label"),
          "form":(p.get("context") or {}).get("form") or {"home":b.form(m["home"]),"away":b.form(m["away"])},
          "h2h":(p.get("context") or {}).get("h2h"),
          "season":{"home":team(m["home"]),"away":team(m["away"])}})
json.dump({"generated":bd["generated"],"matches":out},open(Path(sys.argv[1])/"analyst"/"matches.json","w"),default=float)
print(len(out),"matches", sum(x["live"] for x in out),"live")
