"""Build the Claude analyst page: python analyst/build.py OUT_DIR -> OUT_DIR/index.html + matches.json.

The page runs on claude.ai (it asks Claude with web search), so it is not part of the GitHub Pages site.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, ".")
from football_ai.live_js import LIVE_ENGINE  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else "dashboards")
(out / "analyst").mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "analyst/export.py", str(out)], check=True)
page = (Path(__file__).parent / "template.html").read_text().replace("/*ENGINE*/", LIVE_ENGINE)
(out / "analyst" / "index.html").write_text(page)
print(f"Analyst page: {out / 'analyst'}")
