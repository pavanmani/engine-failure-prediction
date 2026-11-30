"""Scheduler page: replay one engine's life and watch the DQN maintenance agent decide.

Layout, top to bottom (everything a viewer needs fits on one screen):
  1. Header with a help link to the "How to read" page.
  2. One control bar: engine, cost ratio, playback buttons and speed.
  3. Chart (with the cycle scrubber under it) beside a live status panel.
  4. Outcome cards comparing the DQN agent with the two baseline policies.
"""
import json

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import config
from src.rl.baselines import EVAL_UNITS, TRAIN_UNITS
from src.rl.env import episode_observations, load_predictions

HELP_PAGE = "app_pages/how_to_read.py"
DEFAULT_ENGINE = 86   # unseen engine with a good story: fails at ratio 2, maintained in time at ratio 10
# Redrawing the chart is the slow part, so playback redraws at a steady rate and
# moves several cycles per redraw to go faster.
TICK_SECONDS = 0.15
SPEEDS = {1: "Slow", 3: "Normal", 6: "Fast"}            # cycles per redraw -> label
LEAD_IN = 40          # "Jump to decision" starts this many cycles before the agent fires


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
    dqn_action = q.argmax(axis=1)        # 0 = continue, 1 = maintain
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


def policy_outcome(maintain_cycle, n: int, ratio: int) -> dict:
    """What one policy achieved on this engine: when it maintained, life wasted, cost.

    A policy that never fires, or fires after the last cycle, lets the engine fail
    and pays C_f; otherwise it pays C_m and throws away the cycles it didn't use.
    """
    failed = maintain_cycle is None or maintain_cycle > n
    return {"failed": failed,
            "cycle": None if failed else maintain_cycle,
            "wasted": 0 if failed else n - maintain_cycle,
            "cost": config.C_M * ratio if failed else config.C_M}


# ---- Playback state and button callbacks -----------------------------------
# Callbacks run *before* the page reruns, so the Play/Pause label is always current.
if "playing" not in st.session_state:
    st.session_state.playing = False
if "cycle" not in st.session_state:
    st.session_state.cycle = 1


def restart() -> None:
    """New engine or cost ratio, or Reset pressed: back to cycle 1, paused."""
    st.session_state.cycle, st.session_state.playing = 1, False


def toggle_play(n: int) -> None:
    st.session_state.playing = not st.session_state.playing
    if st.session_state.cycle >= n:            # Play at the end restarts the replay
        st.session_state.cycle = 1


def skip_to_end(n: int) -> None:
    st.session_state.cycle, st.session_state.playing = n, False


def jump_to_decision(decision_cycle, n: int) -> None:
    """Skip the long flat 'healthy' stretch and play just the part where the agent decides.

    Starts LEAD_IN cycles before the agent fires (or before failure, if it never fires).
    """
    target = decision_cycle if decision_cycle is not None else n
    st.session_state.cycle, st.session_state.playing = max(1, target - LEAD_IN), True


# ---- 1. Header ---------------------------------------------------------------
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("Predictive maintenance scheduler")
    st.page_link(HELP_PAGE, label="How to read", icon=":material/help:")
st.caption("A CNN–LSTM predicts each engine's remaining useful life (RUL) from its sensors; "
           "a DQN agent watches that prediction and decides when to schedule maintenance.")

# ---- 2. Control bar ----------------------------------------------------------
# persist_state="session" keeps the choices when the viewer visits the help page and comes back.
available = [r for r in config.COST_RATIOS if (config.REPORTS_DIR / f"rl_ratio_{r}.json").exists()]
with st.container(border=True, horizontal=True, vertical_alignment="bottom", gap="medium"):
    engines = EVAL_UNITS + TRAIN_UNITS
    unit = st.selectbox(
        "Engine", engines, index=engines.index(DEFAULT_ENGINE), key="engine", persist_state="session", on_change=restart, width=210,
        format_func=lambda u: f"Engine {u} · {'unseen' if u in EVAL_UNITS else 'training'}",
        help=f"Engines {EVAL_UNITS[0]}–{EVAL_UNITS[-1]} were never used to train the agent, "
             "so they show how it behaves on new engines.")
    ratio = st.segmented_control(
        "Cost ratio C_f / C_m", available, default=10 if 10 in available else available[0], required=True,
        key="ratio", persist_state="session", on_change=restart,
        help=f"How many times costlier a failure is than planned maintenance (C_m = {config.C_M}).")

    view = engine_view(unit, ratio)            # cached; needed by the playback buttons
    n = view["n"]

    st.space("stretch")                        # pushes the playback controls to the right
    playing = st.session_state.playing
    st.button("Pause" if playing else "Play", icon=":material/pause:" if playing else ":material/play_arrow:",
              type="primary", on_click=toggle_play, args=(n,))
    st.button("Jump to decision", icon=":material/fast_forward:", on_click=jump_to_decision, args=(view["dqn"], n),
              help=f"Start playing {LEAD_IN} cycles before the agent decides, skipping the long healthy stretch.")
    st.button("Reset", icon=":material/replay:", on_click=restart)
    st.button("Skip to end", icon=":material/skip_next:", on_click=skip_to_end, args=(n,))
    step = st.segmented_control("Speed", list(SPEEDS), format_func=SPEEDS.get, default=3, required=True,
                                key="step", persist_state="session",
                                help="How many cycles the replay moves per step: slow = 1, normal = 3, fast = 6.")


# ---- 3. Chart + live status (a fragment: only this part reruns every tick) -----
def rul_chart(c: int, cap: np.ndarray) -> go.Figure:
    """RUL lines up to the current cycle, the hidden future, and the agent's decision.

    Colours are mid-tones so they read on both Streamlit's light and dark themes.
    Traces are added in the order the legend should list them.
    """
    cyc = np.arange(1, n + 1)
    fig = go.Figure()
    fig.add_scatter(x=cyc[:c], y=cap[:c], mode="lines", name="Actual RUL",
                    line=dict(color="#f58518", width=2.5))
    # the future part starts at the current cycle so the two actual-RUL lines join up
    fig.add_scatter(x=cyc[c - 1:], y=cap[c - 1:], mode="lines", name="Actual RUL ahead (hidden from the model)",
                    line=dict(color="rgba(150,150,150,0.55)", dash="dot"))
    fig.add_scatter(x=cyc[:c], y=view["pred"][:c], mode="lines", name="Predicted RUL (CNN–LSTM)",
                    line=dict(color="#1f77b4", width=2))
    fig.add_vline(x=c, line=dict(color="rgba(150,150,150,0.6)", width=1))          # "now" cursor
    if view["dqn"] and c >= view["dqn"]:
        fig.add_vline(x=view["dqn"], line=dict(color="#e45756", width=2),
                      annotation_text="DQN: maintain", annotation_font_color="#e45756")
    if c >= n:
        # End of life: show where the two baseline rules would have maintained, for comparison.
        # Labels sit at the bottom so they don't collide with the DQN label at the top.
        for cycle_m, label, colour, side in [(view["threshold"], f"Threshold (RUL < {view['k']})", "#54a24b", "left"),
                                             (view["fixed"], f"Fixed ({view['fixed_n']})", "#b279a2", "right")]:
            if cycle_m is not None and cycle_m <= n:
                fig.add_vline(x=cycle_m, line=dict(color=colour, width=1.5, dash="dash"),
                              annotation_text=label, annotation_font_color=colour,
                              annotation_position=f"bottom {side}")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Cycle",
                      yaxis_title=f"RUL (cycles, capped at {config.RUL_CAP})",
                      xaxis_range=[1, n], yaxis_range=[0, 140],
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def status_panel(c: int, cap: np.ndarray) -> None:
    """What is happening at the current cycle, in words and four numbers."""
    fired = view["dqn"] is not None and c >= view["dqn"]
    if fired:
        st.error(f"The agent fired at cycle {view['dqn']}.", title="Maintain now", icon=":material/build:")
    elif c >= n:
        st.error("The agent never maintained, so the engine failed in service.",
                 title="Engine failed", icon=":material/error:")
    else:
        st.success("The agent keeps the engine in service.", title="Running", icon=":material/check_circle:")

    q_continue, q_maintain = view["q"][c - 1]
    with st.container(horizontal=True):
        st.metric("Cycle", f"{c} / {n}")
        st.metric("Agent decision", "Maintain" if fired else "Continue",
                  help=f"The agent maintains once the value of maintaining beats the value of continuing. "
                       f"At this cycle: maintain {q_maintain:.1f} vs continue {q_continue:.1f}.")
    with st.container(horizontal=True):
        st.metric("Predicted RUL", f"{view['pred'][c - 1]:.0f}", help="What the CNN–LSTM sees from the sensors.")
        st.metric("Actual RUL", f"{cap[c - 1]:.0f}",
                  help=f"Hidden from the model and the agent; capped at {config.RUL_CAP} like the training labels.")
    st.caption(f"C_m = {config.C_M} · C_f = {config.C_M * ratio}")


def replay_panel() -> None:
    if st.session_state.playing:
        if st.session_state.cycle < n:
            st.session_state.cycle = min(n, st.session_state.cycle + step)
        else:
            st.session_state.playing = False
    c = st.session_state.cycle
    cap = np.minimum(view["true"], config.RUL_CAP)

    chart_col, status_col = st.columns([3, 1], gap="medium")
    with chart_col.container(border=True):
        st.plotly_chart(rul_chart(c, cap), alt=f"Predicted vs actual RUL for engine {unit} up to cycle {c}")
        st.slider("Cycle", 1, n, key="cycle", persist_state="session", label_visibility="collapsed")
    with status_col.container(border=True, height="stretch"):
        status_panel(c, cap)


run_every = TICK_SECONDS if st.session_state.playing else None
st.fragment(run_every=run_every)(replay_panel)()

# ---- 4. Outcome cards --------------------------------------------------------
st.subheader("Outcome on this engine")
st.caption(f"Engine {unit} runs {n} cycles before it fails. Wasted life = usable cycles thrown away by "
           f"maintaining early. Cost = C_m ({config.C_M}) for planned maintenance, or C_f "
           f"({config.C_M * ratio}) if the engine fails.")

policies = [
    ("DQN agent", "Learned from rewards; sees the predicted RUL, how fast it is falling and the cycle count.",
     view["dqn"]),
    ("Threshold rule", f"Maintain once the predicted RUL drops below {view['k']} (tuned on training engines).",
     view["threshold"]),
    ("Fixed schedule", f"Maintain every {view['fixed_n']} cycles, whatever the sensors say.", view["fixed"]),
]
outcomes = [policy_outcome(cyc_m, n, ratio) for _, _, cyc_m in policies]
best = min((o["cost"], o["wasted"]) for o in outcomes)          # cheapest, then least life wasted

for col, (name, rule, _), out in zip(st.columns(3), policies, outcomes):
    with col.container(border=True, height="stretch"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown(f"**{name}**")
            if (out["cost"], out["wasted"]) == best:
                st.badge("Best here", icon=":material/star:", color="green")
        st.caption(rule)
        with st.container(horizontal=True):
            st.metric("Maintained at", "never" if out["failed"] else f"cycle {out['cycle']}")
            st.metric("Wasted life", f"{out['wasted']} cycles")
            st.metric("Cost", out["cost"])
        if out["failed"]:
            st.badge("Engine failed in service", icon=":material/error:", color="red")
        else:
            st.badge("Failure avoided", icon=":material/check:", color="green")
