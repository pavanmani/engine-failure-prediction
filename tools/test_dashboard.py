"""Headless smoke test of the Streamlit dashboard (no browser needed).

    python tools/test_dashboard.py
"""
import json
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def metrics(at) -> dict:
    return {m.label: m.value for m in at.metric}


def chart_lines(at) -> list:
    """x positions of the vertical lines drawn on the chart (cursor, DQN, baselines)."""
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    return sorted(s["x0"] for s in spec["layout"].get("shapes", []))


at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=180).run()
assert not at.exception, at.exception
print("initial :", metrics(at))

# Opens on the demo engine
assert at.selectbox(key="engine").value == 86, at.selectbox(key="engine").value

# "Jump to decision" starts playing shortly before the agent fires (engine 86, ratio 10: cycle 269)
[b for b in at.button if b.label == "Jump to decision"][0].click().run()
assert not at.exception, at.exception
c = at.slider(key="cycle").value
assert 225 <= c < 269, c
print("jump    : cycle", c)

# At the end of life the chart also shows the threshold and fixed-schedule lines
[b for b in at.button if "Skip" in b.label][0].click().run()
lines = chart_lines(at)
assert len(lines) == 4, lines          # cursor + DQN + threshold + fixed
print("end-of-life lines at cycles:", lines)
[b for b in at.button if b.label == "Reset"][0].click().run()

# No sidebar: every control lives in the main area
assert not at.sidebar.selectbox and not at.sidebar.slider, "controls should not be in the sidebar"

# The help link points to the separate "How to read" page
assert [p.value for p in at.page_link] == ["How to read"], [p.value for p in at.page_link]

# The chart legend must use the explanatory names, in this order
spec = json.loads(at.get("plotly_chart")[0].proto.spec)
names = [trace["name"] for trace in spec["data"]]
assert names == ["Actual RUL", "Actual RUL ahead (hidden from the model)", "Predicted RUL (CNN–LSTM)"], names
print("legend  :", names)

# The status panel and the three outcome cards are on the page
m = metrics(at)
for label in ["Cycle", "Agent decision", "Predicted RUL", "Actual RUL", "Maintained at", "Wasted life", "Cost"]:
    assert label in m, (label, m)
assert sum(1 for x in at.metric if x.label == "Cost") == 3, "expected one outcome card per policy"

at.selectbox(key="engine").set_value(5).run()      # a training engine
assert not at.exception, at.exception
print("engine 5:", metrics(at))

at.selectbox(key="engine").set_value(90).run()     # an unseen engine
assert not at.exception, at.exception
print("engine 90:", metrics(at))

# Press "Skip to end": the status panel must show the maintenance alert or a failure
skip = [b for b in at.button if "Skip" in b.label][0]
skip.click().run()
assert not at.exception, at.exception
alerts = [e.proto.title if hasattr(e.proto, "title") else e.value for e in at.error]
print("after skip -> alerts:", alerts, "| decision:", metrics(at)["Agent decision"])
assert at.error, "expected a 'Maintain now' or 'Engine failed' alert after skipping to the end"

# The help page renders, and the engine choice survives the round trip
at.switch_page("app_pages/how_to_read.py").run()
assert not at.exception, at.exception
assert at.title[0].value == "How to read the dashboard", at.title[0].value
at.switch_page("app_pages/scheduler.py").run()
assert not at.exception, at.exception
assert at.selectbox(key="engine").value == 90, at.selectbox(key="engine").value
print("help page round trip OK")
print("DASHBOARD TEST PASSED")
