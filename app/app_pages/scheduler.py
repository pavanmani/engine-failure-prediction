"""Scheduler page: replay one engine's life and watch the DQN maintenance agent decide.

Layout, top to bottom:
  1. Header with a help link to the "How to read" page.
  2. Scenario bar: engine, cost ratio and the stress test (what the agent is given).
  3. Chart card: RUL lines, the agent's view strip under them, and the playback
     controls (Play, Jump to decision, cycle slider, Show result), beside a status
     panel listing the agent's three inputs, its decision and the hidden truth.
  4. Outcome cards comparing the DQN agent with the two baseline policies.

The agent scores every cycle of the engine in one batch (about 2 ms on CPU), so
changing the cost ratio or the stress test re-decides instantly, even mid-replay.
The chart is an ECharts chart with a fixed key: Streamlit updates it in place
each playback step instead of rebuilding it, which keeps playback smooth.
"""
import json

import numpy as np
import pandas as pd
import streamlit as st

import config
from src.rl.baselines import EVAL_UNITS, TRAIN_UNITS
from src.rl.env import SLOPE_LAG, episode_observations, load_predictions
from src.rl.numpy_policy import load_policy, q_values

HELP_PAGE = "app_pages/how_to_read.py"
# Demo engine: unseen; the agent maintains later at ratio 2 (cycle 250) than at 5/10/20 (cycle 246),
# beats both baselines at ratio 10, and the stress test fails it at just +10 cycles of optimism.
DEFAULT_ENGINE = 94
LEAD_IN = 15          # "Jump to decision" lands this many cycles before the agent maintains
# Playback fast-forwards the long healthy stretch and slows to one cycle per step
# for the last SLOW_ZONE cycles before the decision, so the switch is easy to follow.
TICK_SECONDS = 0.25
FAST_STEP, SLOW_ZONE = 12, 20
STRESS_LIMIT = 30     # stress test range: shift the prediction by up to ±30 cycles

COLOURS = {"actual": "#f58518", "ahead": "rgba(150,150,150,0.7)", "pred": "#1f77b4",
           "pred_original": "rgba(31,119,180,0.35)", "preference": "#9467bd", "dqn": "#e45756",
           "threshold": "#54a24b", "fixed": "#b279a2", "cursor": "rgba(150,150,150,0.8)"}


# ---- Cached loaders (computed once, shared across reruns) ------------------
@st.cache_data
def load_episodes():
    return load_predictions()


@st.cache_data
def load_ratio_results(ratio: int) -> dict:
    return json.loads((config.REPORTS_DIR / f"rl_ratio_{ratio}.json").read_text())


@st.cache_resource
def load_dqn(ratio: int) -> list:
    """The trained DQN for this cost ratio, run with NumPy (see src/rl/numpy_policy.py).

    The dashboard deliberately never imports TensorFlow: its background threads slowed the
    Streamlit server enough to stall playback. NumPy gives the same Q-values.
    """
    return load_policy(ratio)


@st.cache_data
def engine_view(unit: int, ratio: int, stress: int) -> dict:
    """Everything the page shows for one engine, cost ratio and stress setting.

    `stress` shifts the predicted RUL before the agent sees it (+ = the model is
    too optimistic, - = too pessimistic). The agent and the threshold rule both
    act on the shifted prediction; the fixed schedule ignores predictions.
    """
    true, pred_original = load_episodes()[unit]
    pred = pred_original + stress
    obs = episode_observations(pred)              # exactly what MaintenanceEnv gives the agent
    q = q_values(load_dqn(ratio), obs)
    res = load_ratio_results(ratio)

    def first(mask):
        """1-based first cycle where mask is True; None -> never (engine fails)."""
        return int(np.argmax(mask)) + 1 if mask.any() else None

    cycles = np.arange(1, len(true) + 1)
    return {"true": true, "pred": pred, "pred_original": pred_original, "n": len(true),
            "trend": obs[:, 1] * 5,               # back to cycles per cycle (env scales ±5 to ±1)
            "preference": q[:, 1] - q[:, 0],      # value of maintain minus value of continue
            "dqn": first(q[:, 1] > q[:, 0]),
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
# Callbacks run *before* the page reruns, so labels and the slider are always current.
# `pos` is the playback position (current cycle); only this code writes it.
if "playing" not in st.session_state:
    st.session_state.playing = False
if "pos" not in st.session_state:
    st.session_state.pos = 1
if "slider_rev" not in st.session_state:
    st.session_state.slider_rev = 0


def move_to(cycle: int) -> None:
    """Move the playback position from code (anything except a slider drag).

    Bumping slider_rev gives the cycle slider a new key, so it is recreated at the new
    position instead of reporting the cycle it was last dragged to.
    """
    st.session_state.pos = cycle
    st.session_state.slider_rev += 1


def restart() -> None:
    """New engine: back to cycle 1, paused."""
    move_to(1)
    st.session_state.playing = False


def toggle_play(n: int) -> None:
    st.session_state.playing = not st.session_state.playing
    if st.session_state.pos >= n:            # Play at the end restarts the replay
        move_to(1)


def jump_to_decision(decision_cycle, n: int) -> None:
    """Land just before the agent maintains (or before failure, if it never does).

    Paused, so pressing Play then shows the switch from continue to maintain live.
    """
    target = decision_cycle if decision_cycle is not None else n
    move_to(max(1, target - LEAD_IN))
    st.session_state.playing = False


def show_result(n: int) -> None:
    move_to(n)
    st.session_state.playing = False


# ---- 1+2. Top bar: title, then the scenario (what the agent is given), then help --
# One row instead of a header plus a separate bar, so the chart and the playback
# controls fit on a laptop screen without scrolling. The row wraps on narrow screens.
# persist_state="session" keeps the choices when the viewer visits the help page and comes back.
available = [r for r in config.COST_RATIOS if (config.REPORTS_DIR / f"rl_ratio_{r}.json").exists()]
engines = EVAL_UNITS + TRAIN_UNITS
with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
    st.title("Predictive maintenance scheduler", width="content",
             help="A CNN–LSTM predicts each engine's remaining useful life (RUL); a DQN agent watches "
                  "that prediction and decides when to schedule maintenance.")
    st.space("stretch")
    unit = st.selectbox(
        "Engine", engines, index=engines.index(DEFAULT_ENGINE), key="engine", persist_state="session",
        on_change=restart, width=210,
        format_func=lambda u: f"Engine {u} · {'unseen' if u in EVAL_UNITS else 'training'}",
        help=f"Engines {EVAL_UNITS[0]}–{EVAL_UNITS[-1]} were never used to train the agent, "
             "so they show how it behaves on new engines.")
    # Changing the ratio or the stress test does NOT restart the replay: the agent re-decides
    # instantly, so the viewer can watch the decision move while the replay is running.
    ratio = st.segmented_control(
        "Cost ratio C_f / C_m", available, default=10 if 10 in available else available[0], required=True,
        key="ratio", persist_state="session",
        help=f"How many times costlier a failure is than planned maintenance (C_m = {config.C_M}). "
             "Each ratio has its own trained agent.")
    stress = st.slider(
        "Stress test: shift the prediction by", -STRESS_LIMIT, STRESS_LIMIT, 0, step=5, format="%+d cycles",
        key="stress", persist_state="session", width=260,
        help="Pretend the CNN–LSTM is wrong: + makes it too optimistic, − too pessimistic. "
             "The agent only sees the shifted prediction and re-decides instantly.")
    st.page_link(HELP_PAGE, label="How to read", icon=":material/help:")

view = engine_view(unit, ratio, stress)
n = view["n"]


# ---- 3. Chart + status (a fragment: only this part reruns every playback step) --
def chart_data(c: int) -> pd.DataFrame:
    """One row per cycle; values not yet known at cycle c are left empty (gaps in the chart)."""
    cyc = np.arange(1, n + 1)
    cap = np.minimum(view["true"], config.RUL_CAP)
    past, future = cyc <= c, cyc >= c          # both include c, so the two actual-RUL lines join up
    return pd.DataFrame({
        "cycle": cyc,
        "actual": np.where(past, cap, np.nan),
        "ahead": np.where(future, cap, np.nan),
        "pred": np.where(past, view["pred"], np.nan),
        "pred_original": np.where(past, view["pred_original"], np.nan),
        "preference": np.where(past, view["preference"], np.nan),
    })


def vline(x: int, colour: str, label: str = "", dashed: bool = False) -> dict:
    """A vertical marker line (ECharts markLine item) at cycle x."""
    return {"xAxis": x, "lineStyle": {"color": colour, "width": 1.5 if dashed else 2,
                                      "type": "dashed" if dashed else "solid"},
            "label": {"show": bool(label), "formatter": label, "color": colour, "position": "insideEndTop"}}


def chart_spec(c: int) -> dict:
    """ECharts option: RUL lines on top, the agent's view strip below, sharing the cycle axis."""
    markers = [vline(c, COLOURS["cursor"])]                                  # "now" cursor
    if view["dqn"] and c >= view["dqn"]:
        markers.append(vline(view["dqn"], COLOURS["dqn"], "DQN: maintain"))
    if c >= n:   # end of life: where the two baseline rules would have maintained
        for key, label in [("threshold", f"Threshold (RUL < {view['k']})"), ("fixed", f"Fixed ({view['fixed_n']})")]:
            if view[key] is not None and view[key] <= n:
                markers.append(vline(view[key], COLOURS[key], label, dashed=True))

    lim = float(np.ceil(np.abs(view["preference"]).max()))   # symmetric strip axis, fixed per engine
    y_min = min(0, int(np.floor(view["pred"].min() / 20) * 20))

    def line(name, col, colour, **extra):
        return {"type": "line", "name": name, "encode": {"x": "cycle", "y": col}, "showSymbol": False,
                "color": colour, "lineStyle": {"width": 2, "color": colour}, **extra}

    series = [
        line("Actual RUL", "actual", COLOURS["actual"], lineStyle={"width": 2.5, "color": COLOURS["actual"]}),
        line("Actual RUL ahead (hidden from the model)", "ahead", COLOURS["ahead"],
             lineStyle={"width": 1.5, "type": "dotted", "color": COLOURS["ahead"]}),
    ]
    if stress:
        series.append(line("Original prediction", "pred_original", COLOURS["pred_original"],
                           lineStyle={"width": 1.5, "type": "dashed", "color": COLOURS["pred_original"]}))
    series.append(line("Predicted RUL (what the agent sees)", "pred", COLOURS["pred"],
                       markLine={"silent": True, "symbol": "none", "data": markers}))
    series.append(line("Agent: maintain − continue", "preference", COLOURS["preference"],
                       xAxisIndex=1, yAxisIndex=1,
                       markLine={"silent": True, "symbol": "none", "data": [
                           vline(c, COLOURS["cursor"]),
                           {"yAxis": 0, "lineStyle": {"color": COLOURS["dqn"], "type": "dashed"},
                            "label": {"formatter": "maintain above", "position": "insideStartTop",
                                      "color": COLOURS["dqn"]}}]},
                       markArea={"silent": True, "itemStyle": {"color": "rgba(228,87,86,0.08)"},
                                 "data": [[{"yAxis": 0}, {"yAxis": lim}]]}))

    axis_name = {"nameLocation": "middle", "nameGap": 42, "nameTextStyle": {"fontSize": 11}}
    return {
        "animation": False,                     # one step every ~0.1 s: draw it, don't morph to it
        "legend": {"top": 0, "data": [s["name"] for s in series[:-1]]},
        "tooltip": {"trigger": "axis", "valueFormatter": "%.1f"},
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "grid": [{"left": 60, "right": 20, "top": 40, "height": "54%"},
                 {"left": 60, "right": 20, "top": "73%", "height": "17%"}],
        "xAxis": [{"type": "value", "gridIndex": 0, "min": 1, "max": n, "axisLabel": {"show": False}},
                  {"type": "value", "gridIndex": 1, "min": 1, "max": n, "name": "Cycle", **axis_name,
                   "nameGap": 26}],
        "yAxis": [{"type": "value", "gridIndex": 0, "min": y_min, "max": 140,
                   "name": f"RUL (cycles, capped at {config.RUL_CAP})", **axis_name},
                  {"type": "value", "gridIndex": 1, "min": -lim, "max": lim, "splitNumber": 2,
                   "name": "Agent's view", **axis_name}],
        "dataset": {"source": chart_data(c)},
        "series": series,
    }


def cycle_slider(c: int) -> int:
    """Show the playback position on a slider; return the cycle the viewer dragged to (or c).

    The slider only DISPLAYS st.session_state.pos; code never writes the slider's own state (if
    both did, the browser would send the slider's old value back and undo playback steps).
    Its key includes slider_rev, which move_to() changes whenever code moves the position, so
    a fresh slider shows the new cycle. It is only shown while paused.
    """
    return st.slider("Cycle", 1, n, value=c, key=f"cycle_{st.session_state.slider_rev}",
                     label_visibility="collapsed", help="Drag to any cycle.")


def status_panel(c: int) -> None:
    """The agent's three inputs at this cycle, what it decides, and what it cannot see."""
    fired = view["dqn"] is not None and c >= view["dqn"]
    if fired:
        st.error(f"The agent maintained at cycle {view['dqn']}.", title="Maintain now", icon=":material/build:")
    elif c >= n:
        st.error("The agent never maintained, so the engine failed in service.",
                 title="Engine failed", icon=":material/error:")
    else:
        st.success("The agent keeps the engine in service.", title="Running", icon=":material/check_circle:")

    st.caption(":material/visibility: **The agent sees**")
    with st.container(horizontal=True):
        st.metric("Predicted RUL", f"{view['pred'][c - 1]:.0f}",
                  help="The CNN–LSTM's prediction" + (f", shifted {stress:+d} by the stress test." if stress else "."))
        st.metric("Trend", f"{view['trend'][c - 1]:+.1f}",
                  help=f"How much the prediction changed per cycle over the last {SLOPE_LAG} cycles "
                       "(negative = falling). Clipped to ±5.")
        st.metric("Cycle", f"{c}", help=f"How many cycles the engine has run (out of {n} before it fails).")

    st.caption(":material/psychology: **It decides**")
    pref = view["preference"][c - 1]
    st.metric("Decision", "Maintain" if fired else "Continue",
              help="The agent maintains once the value of maintaining beats the value of continuing, "
                   "i.e. when the purple line in the agent's view crosses 0.")
    st.caption(f"maintain − continue = {pref:+.1f} (maintains above 0)")

    st.caption(":material/visibility_off: **Hidden from the agent**")
    st.metric("Actual RUL", f"{min(view['true'][c - 1], config.RUL_CAP):.0f}",
              help=f"The true remaining life, capped at {config.RUL_CAP} like the training labels.")


def replay_panel() -> None:
    """One playback step: advance the position, then redraw the chart card and the status card.

    Runs as a fragment every TICK_SECONDS while playing. It draws its own cards; it does not
    write into containers created outside it (a timed fragment doing that piles up copies).
    """
    if st.session_state.playing:
        c, target = st.session_state.pos, view["dqn"] or n
        if c < n:
            # fast through the healthy stretch, one cycle at a time near the decision
            step = FAST_STEP if c < target - SLOW_ZONE else 1
            move_to(min(n, c + step))
        else:
            # reached the end: stop, and rerun the page so the button says Play and the timer stops
            st.session_state.playing = False
            st.rerun()
    c = st.session_state.pos

    chart_col, status_col = st.columns(COLUMN_RATIO, gap="medium")
    with chart_col.container(border=True, height="stretch"):
        chart_slot = st.container()       # the chart sits above the slider but is drawn after it,
        if st.session_state.playing:      # so a slider drag is shown in this same run
            # While playing, a plain progress bar (no widget state for the browser to rebuild each step).
            st.progress(c / n, text=f"Cycle {c} of {n}")
        else:
            c = st.session_state.pos = cycle_slider(c)    # the dragged-to cycle, or c if not dragged
        with chart_slot:
            st.echarts_chart(chart_spec(c), key="rul_chart", height=460,
                             alt=f"Predicted vs actual RUL and the agent's preference for engine {unit} up to cycle {c}")
    with status_col.container(border=True, height="stretch"):
        status_panel(c)


playing = st.session_state.playing
COLUMN_RATIO = [5, 2]
# The chart and status cards go here, but the fragment that fills them is called at the very END
# of the script. Why: while playing, the fragment's timer fires every TICK_SECONDS; if page code
# still had to run after the fragment, the timer would interrupt that unfinished page run and the
# browser would never get a complete update (playback looked frozen).
replay_slot = st.container()

# The playback BUTTONS are in the main script, under the chart card, not in the fragment:
# clicking them reruns the whole page, which is what starts or stops the fragment's timer
# (run_every). A button inside the fragment only reruns the fragment, and the timer never starts.
buttons_col, _ = st.columns(COLUMN_RATIO, gap="medium")
with buttons_col.container(horizontal=True, vertical_alignment="center"):
    st.button("Pause" if playing else "Play", type="primary", on_click=toggle_play, args=(n,),
              icon=":material/pause:" if playing else ":material/play_arrow:")
    st.button("Jump to decision", icon=":material/fast_forward:", on_click=jump_to_decision,
              args=(view["dqn"], n), help=f"Go to {LEAD_IN} cycles before the agent maintains; then press Play.")
    st.space("stretch")
    st.button("Show result", icon=":material/skip_next:", on_click=show_result, args=(n,))

# ---- 4. Outcome cards --------------------------------------------------------
st.subheader("Outcome on this engine")
st.caption(f"Engine {unit} runs {n} cycles before it fails. Wasted life = usable cycles thrown away by "
           f"maintaining early. Cost = C_m ({config.C_M}) for planned maintenance, or C_f "
           f"({config.C_M * ratio}) if the engine fails."
           + (f" Stress test on: predictions shifted {stress:+d} cycles." if stress else ""))

policies = [
    ("DQN agent", "Learned from rewards; sees the predicted RUL, its trend and the cycle count.", view["dqn"]),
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

# ---- Last: the replay fragment (see the note at replay_slot) -----------------------
with replay_slot:
    st.fragment(run_every=TICK_SECONDS if playing else None)(replay_panel)()
