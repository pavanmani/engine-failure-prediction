"""Headless smoke test of the Streamlit dashboard (no browser needed).

    python tools/test_dashboard.py
"""
import json
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")          # labels contain "−" and "–"


def metrics(at) -> dict:
    """label -> value; the status panel comes first, so its labels win over the outcome cards."""
    out = {}
    for m in at.metric:
        out.setdefault(m.label, m.value)
    return out


def chart(at) -> dict:
    return json.loads(at.get("echarts_chart")[0].proto.spec)


def marker_cycles(at) -> list:
    """Cycles of the vertical lines on the RUL chart (cursor, DQN, baselines)."""
    pred_series = [s for s in chart(at)["series"] if s["name"].startswith("Predicted RUL")][0]
    return sorted(m["xAxis"] for m in pred_series["markLine"]["data"])


def click(at, label: str):
    [b for b in at.button if b.label == label][0].click().run()
    assert not at.exception, at.exception


at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=180).run()
assert not at.exception, at.exception

# Opens on the demo engine at cycle 1, with no sidebar and a link to the help page
assert at.selectbox(key="engine").value == 94, at.selectbox(key="engine").value
assert at.session_state["pos"] == 1
assert not at.sidebar.selectbox and not at.sidebar.slider, "controls should not be in the sidebar"
assert [p.value for p in at.page_link] == ["How to read"], [p.value for p in at.page_link]
# Reset and Speed are gone; playback has Play, Jump to decision and Show result
assert sorted(b.label for b in at.button) == ["Jump to decision", "Play", "Show result"], [b.label for b in at.button]

# The chart: RUL lines on top, the agent's view strip below
names = [s["name"] for s in chart(at)["series"]]
assert names == ["Actual RUL", "Actual RUL ahead (hidden from the model)",
                 "Predicted RUL (what the agent sees)", "Agent: maintain − continue"], names
print("series  :", names)

# The status panel shows the agent's three inputs, its decision and the hidden truth
m = metrics(at)
for label in ["Predicted RUL", "Trend", "Cycle", "Decision", "Actual RUL"]:
    assert label in m, (label, m)
assert sum(1 for x in at.metric if x.label == "Cost") == 3, "expected one outcome card per policy"
print("initial :", m)

# Jump to decision lands ~15 cycles before the agent maintains (engine 94, ratio 10: cycle 246), paused
click(at, "Jump to decision")
assert at.session_state["pos"] == 246 - 15, at.session_state["pos"]
assert metrics(at)["Decision"] == "Continue"
print("jump    : cycle", at.session_state["pos"])

# Dragging the cycle slider moves the playback position (and back again)
cycle_slider = lambda: [s for s in at.slider if s.label == "Cycle"][0]      # noqa: E731
cycle_slider().set_value(100).run()
assert not at.exception, at.exception
assert at.session_state["pos"] == 100 and cycle_slider().value == 100, at.session_state["pos"]
click(at, "Jump to decision")
assert at.session_state["pos"] == 231, at.session_state["pos"]

# Changing the cost ratio mid-replay keeps the cycle (the agent re-decides instead)
at.segmented_control(key="ratio").set_value(2).run()
assert not at.exception, at.exception
assert at.session_state["pos"] == 231, "cost ratio change should not restart the replay"

# Show result: failure is cheap at ratio 2, so the agent waits longer (cycle 250 instead of 246)
click(at, "Show result")
assert [e.proto.title for e in at.error] == ["Maintain now"], [e.proto.title for e in at.error]
assert 250 in marker_cycles(at), marker_cycles(at)
print("ratio 2 : maintain now, markers at", marker_cycles(at))

# Back to ratio 10: the end view also shows both baselines
at.segmented_control(key="ratio").set_value(10).run()
assert [e.proto.title for e in at.error] == ["Maintain now"], [e.proto.title for e in at.error]
assert marker_cycles(at) == [150, 245, 246, 258], marker_cycles(at)   # fixed, threshold, DQN, cursor
print("ratio 10: maintain now, markers at", marker_cycles(at))

# Stress test: a prediction 10 cycles too optimistic makes the agent miss, and the engine fails
at.slider(key="stress").set_value(10).run()
assert not at.exception, at.exception
assert "Original prediction" in [s["name"] for s in chart(at)["series"]]
assert [e.proto.title for e in at.error] == ["Engine failed"], [e.proto.title for e in at.error]
assert [x.value for x in at.metric if x.label == "Maintained at"][0] == "never"
print("stress +10: engine failed")
at.slider(key="stress").set_value(0).run()

# Other engines load without errors
for unit in (5, 90):
    at.selectbox(key="engine").set_value(unit).run()
    assert not at.exception, at.exception
    assert at.session_state["pos"] == 1, "changing engine should restart the replay"
    print(f"engine {unit}:", metrics(at))

# The help page renders, and the engine choice survives the round trip
at.switch_page("app_pages/how_to_read.py").run()
assert not at.exception, at.exception
assert at.title[0].value == "How to read the dashboard", at.title[0].value
at.switch_page("app_pages/scheduler.py").run()
assert not at.exception, at.exception
assert at.selectbox(key="engine").value == 90, at.selectbox(key="engine").value
print("help page round trip OK")
print("DASHBOARD TEST PASSED")
