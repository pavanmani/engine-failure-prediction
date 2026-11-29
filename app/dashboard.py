"""Streamlit demo: replay one engine's life and watch the DQN maintenance agent.

Run:  streamlit run app/dashboard.py

Everything is PRECOMPUTED (predictions.csv, saved DQN models, tuned baseline
parameters), so the demo works offline and cannot break live.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from src.rl.env import episode_observations, load_predictions  # noqa: E402

st.set_page_config(page_title="Engine maintenance scheduler", page_icon=":material/build:", layout="wide")


# ---- Cached loaders (computed once, shared across reruns) ------------------
@st.cache_data
def load_episodes():
    return load_predictions()


@st.cache_data
def load_ratio_results(ratio: int) -> dict:
    return json.loads((config.REPORTS_DIR / f"rl_ratio_{ratio}.json").read_text())


@st.cache_resource
def load_dqn(ratio: int):
    from tensorflow import keras
    return keras.models.load_model(config.MODELS_DIR / f"dqn_cr{ratio}_s{config.SEEDS[0]}.keras", compile=False)


@st.cache_data
def engine_view(unit: int, ratio: int) -> dict:
    """Per-cycle observations, DQN decisions and each policy's maintenance cycle."""
    true, pred = load_episodes()[unit]
    # same observations the agent sees in MaintenanceEnv, for every cycle at once
    q = load_dqn(ratio)(episode_observations(pred), training=False).numpy()
    dqn_action = q.argmax(axis=1)
    res = load_ratio_results(ratio)

    def first(mask):
        """1-based first cycle where mask is True; None -> never (engine fails)."""
        return int(np.argmax(mask)) + 1 if mask.any() else None

    cycles = np.arange(1, len(true) + 1)
    return {"true": true, "pred": pred, "q": q, "n": len(true),
            "dqn": first(dqn_action == 1),
            "threshold": first(pred < res["threshold_k"]),
            "fixed": first(cycles >= res["fixed_n"]),
            "k": res["threshold_k"], "fixed_n": res["fixed_n"]}


# ---- Sidebar ---------------------------------------------------------------
available = [r for r in config.COST_RATIOS if (config.REPORTS_DIR / f"rl_ratio_{r}.json").exists()]
with st.sidebar:
    st.header("Controls")
    unit = st.selectbox("Engine", list(range(81, 101)) + list(range(1, 81)),
                        help="Engines 81-100 were never used to train the agent.")
    ratio = st.segmented_control("Cost ratio C_f / C_m", available, default=10 if 10 in available else available[0],
                                 help="How many times costlier a failure is than planned maintenance.")
    speed = st.slider("Playback speed (cycles per second)", 1, 30, 10)
    st.caption(f"C_m = {config.C_M}, C_f = {config.C_M * ratio}")

ratio = ratio or available[0]
view = engine_view(unit, ratio)
n = view["n"]

# ---- Playback state --------------------------------------------------------
if "cycle" not in st.session_state:
    st.session_state.cycle = 1
    st.session_state.playing = False
if st.session_state.get("last_engine") != (unit, ratio):      # new engine -> restart
    st.session_state.cycle, st.session_state.playing = 1, False
    st.session_state.last_engine = (unit, ratio)

st.title("Predictive maintenance scheduler")
st.caption("A CNN-LSTM predicts remaining useful life (RUL); a DQN agent decides when to schedule maintenance.")

b1, b2, b3, _ = st.columns([1, 1, 1, 5])
if b1.button("Pause" if st.session_state.playing else "Play",
             icon=":material/pause:" if st.session_state.playing else ":material/play_arrow:", width="stretch"):
    st.session_state.playing = not st.session_state.playing
    if st.session_state.cycle >= n:
        st.session_state.cycle = 1
if b2.button("Reset", icon=":material/replay:", width="stretch"):
    st.session_state.cycle, st.session_state.playing = 1, False
if b3.button("Skip to end", icon=":material/skip_next:", width="stretch"):
    st.session_state.cycle, st.session_state.playing = n, False


# ---- The replay panel is a fragment: only it reruns every tick -----------------
def replay_panel():
    if st.session_state.playing:
        if st.session_state.cycle < n:
            st.session_state.cycle += 1
        else:
            st.session_state.playing = False
    c = st.slider("Cycle", 1, n, key="cycle")
    t = view["true"]
    cyc = np.arange(1, n + 1)
    cap = np.minimum(t, config.RUL_CAP)

    # Colours are mid-tones so they read on both Streamlit's light and dark themes
    # (pure black disappears on the dark background).
    fig = go.Figure()
    fig.add_scatter(x=cyc, y=cap, mode="lines", name="Actual RUL (capped at 125)",
                    line=dict(color="rgba(150,150,150,0.55)", dash="dot"))
    fig.add_scatter(x=cyc[:c], y=cap[:c], mode="lines", name="Actual RUL", line=dict(color="#f58518", width=2.5))
    fig.add_scatter(x=cyc[:c], y=view["pred"][:c], mode="lines", name="Predicted RUL (CNN-LSTM)",
                    line=dict(color="#1f77b4"))
    if view["dqn"] and c >= view["dqn"]:
        fig.add_vline(x=view["dqn"], line=dict(color="red", width=2), annotation_text="DQN: maintain")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Cycle",
                      yaxis_title="RUL (cycles)", xaxis_range=[1, n], yaxis_range=[0, 140],
                      legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")

    fired = view["dqn"] is not None and c >= view["dqn"]
    if fired:
        st.error(f"Schedule maintenance now (agent fired at cycle {view['dqn']}).",
                 title="Maintenance alert", icon=":material/warning:")
    elif c >= n:
        st.error("Engine failed in service.", title="Failure", icon=":material/error:")
    else:
        st.success(f"Engine healthy. Predicted RUL {view['pred'][c - 1]:.0f} cycles "
                   f"(actual {cap[c - 1]:.0f}).", title="Running", icon=":material/check_circle:")


run_every = 1.0 / speed if st.session_state.playing else None
st.fragment(run_every=run_every)(replay_panel)()

# ---- Summary & comparison ----------------------------------------------------
st.subheader("Outcome for this engine")
rows = []
for name, cyc_m in [("DQN agent", view["dqn"]), (f"Threshold rule (RUL < {view['k']})", view["threshold"]),
                    (f"Fixed schedule (every {view['fixed_n']} cycles)", view["fixed"])]:
    # a policy that never fires, or fires after the last cycle, lets the engine fail
    failed = cyc_m is None or cyc_m > n
    cm = n if failed else cyc_m
    rows.append({"Policy": name, "Cycle maintained": "never (failed)" if failed else str(cm),
                 "Wasted life (cycles)": 0 if failed else n - cm,
                 "Failure avoided": "No" if failed else "Yes",
                 "Cost": config.C_M * ratio if failed else config.C_M})   # C_f if it failed, else C_m
df = pd.DataFrame(rows)

m1, m2, m3 = st.columns(3)
r0 = rows[0]
m1.metric("DQN maintained at cycle", r0["Cycle maintained"], border=True)
m2.metric("Wasted life (cycles)", r0["Wasted life (cycles)"], border=True)
m3.metric("Failure avoided", r0["Failure avoided"], border=True)

st.subheader("Policy comparison on this engine")
st.dataframe(df, hide_index=True, width="stretch", alt="Comparison of DQN, threshold and fixed-schedule policies")
st.caption(f"Engine {unit} lives {n} cycles. Wasted life = cycles of engine life thrown away by maintaining early. "
           "Cost: planned maintenance C_m, or failure C_f.")

with st.expander("What am I looking at?"):
    st.markdown(
        "- **Blue line**: the CNN-LSTM's out-of-fold RUL prediction (the model never trained on this engine).\n"
        "- **Orange line**: the true RUL, capped at 125 as in training.\n"
        "- The **DQN agent** sees only the prediction, its recent slope and the cycle count, "
        "and fires a maintenance alert when waiting looks riskier than the cost of maintaining now.\n"
        "- Raise the cost ratio to see the agent become more cautious (fires earlier)."
    )
