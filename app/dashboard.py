"""Streamlit demo entry point: replay one engine's life and watch the DQN maintenance agent.

Run:  streamlit run app/dashboard.py

The app has two pages:
  - app_pages/scheduler.py   the demo itself (controls, chart, live status, outcome)
  - app_pages/how_to_read.py a plain-words guide for viewers new to the dataset or RL
The navigation menu is hidden: the scheduler links to the guide with a help icon, and
the guide links back. That keeps the demo page free of any sidebar.

Everything is PRECOMPUTED (predictions.csv, saved DQN models, tuned baseline
parameters), so the demo works offline and cannot break live.
"""
import sys
from pathlib import Path

import streamlit as st

# Make `config` and `src` importable from the pages (they run in this same process).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Engine maintenance scheduler", page_icon=":material/build:", layout="wide")

page = st.navigation(
    [
        st.Page("app_pages/scheduler.py", title="Maintenance scheduler", icon=":material/build:", default=True,
                help="Replay one engine's life: predicted vs actual RUL and when the DQN agent maintains."),
        st.Page("app_pages/how_to_read.py", title="How to read", icon=":material/help:",
                help="Plain-words guide to the terms, chart lines and outcome cards on the scheduler page."),
    ],
    position="hidden",
)
page.run()
