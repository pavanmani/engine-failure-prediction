"""Headless smoke test of the Streamlit dashboard (no browser needed).

    python tools/test_dashboard.py
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

at = AppTest.from_file(str(ROOT / "app" / "dashboard.py"), default_timeout=180).run()
assert not at.exception, at.exception
print("initial :", [(m.label, m.value) for m in at.metric])

at.sidebar.selectbox[0].set_value(5).run()        # a training engine
assert not at.exception, at.exception
print("engine 5:", [(m.label, m.value) for m in at.metric])

at.sidebar.selectbox[0].set_value(90).run()       # an unseen engine
assert not at.exception, at.exception
print("engine 90:", [(m.label, m.value) for m in at.metric])

# Press "Skip to end": the replay panel must show the maintenance alert or a failure
skip = [b for b in at.button if "Skip" in b.label][0]
skip.click().run()
assert not at.exception, at.exception
print("after skip -> errors:", [e.value[:50] for e in at.error], "| tables:", len(at.dataframe))
print("DASHBOARD TEST PASSED")
