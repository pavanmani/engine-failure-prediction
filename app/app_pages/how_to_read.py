"""How-to-read page: a plain-words guide for viewers who don't know the dataset or RL terms.

Kept on its own page so the scheduler stays uncluttered during a demo. The numbers
come from config and the scheduler's current cost ratio, so they stay correct if
those change.
"""
import streamlit as st

import config

st.session_state.playing = False               # don't keep replaying while the viewer reads
ratio = st.session_state.get("ratio") or 10    # cost ratio chosen on the scheduler page
c_f = config.C_M * ratio

# The scheduler uses the full screen width; long text reads better in a narrower, centred column.
with st.container(horizontal_alignment="center").container(width=900):
    st.page_link("app_pages/scheduler.py", label="Back to the scheduler", icon=":material/arrow_back:")
    st.title("How to read the dashboard")
    st.caption("The scheduler replays one engine's life cycle by cycle. A model predicts how long the engine "
               "has left, and an agent uses that prediction to decide when to service it.")

    st.subheader("Terms")
    st.markdown(
        "- **Cycle**: one flight of the engine, with one set of sensor readings. "
        "The chart's horizontal axis counts cycles from the engine's first flight.\n"
        "- **RUL (remaining useful life)**: how many more cycles the engine will run before it fails. "
        "It falls by 1 every cycle and reaches 0 at the failure.\n"
        f"- **The cap at {config.RUL_CAP}**: early in life the sensors look the same whether 300 or 150 "
        f"cycles remain, so no model can tell those apart. Any RUL above {config.RUL_CAP} is therefore "
        f"treated as {config.RUL_CAP}, meaning \"healthy\". The model was trained this way, and the "
        f"chart caps the actual RUL the same way: flat at {config.RUL_CAP}, then a straight fall to 0 "
        "once wear begins.\n"
        f"- **Cost ratio C_f / C_m**: planned maintenance costs C_m = {config.C_M}. A failure in service "
        f"costs C_f = ratio × {config.C_M}, which is {c_f} at the current ratio of {ratio}. So ratio {ratio} "
        f"means a failure is {ratio} times as bad as a planned service.\n"
        "- **Unseen engines**: engines 81–100 were never used to train the agent, so they show how it "
        "behaves on engines it has not met before."
    )

    st.subheader("The controls")
    st.markdown(
        "The bar at the top sets the **scenario**, what the agent is given:\n"
        "- **Engine** picks which engine to replay. Changing it restarts the replay at cycle 1.\n"
        "- **Cost ratio** swaps in the agent trained for that ratio. It does *not* restart the replay: the "
        "agent re-decides instantly, so you can change it mid-replay and watch the decision move.\n"
        "- **Stress test** pretends the CNN–LSTM is wrong by shifting its prediction up (too optimistic) or "
        "down (too pessimistic). The agent only sees the shifted prediction, so this shows how it reacts to "
        "its inputs, and how much a biased model would cost.\n\n"
        "The controls under the chart **play** it:\n"
        "- **Play / Pause** runs the replay. It moves quickly through the long healthy stretch and slows to one "
        "cycle per step near the agent's decision.\n"
        "- **Jump to decision** goes to about 15 cycles before the agent maintains. Press Play from there to "
        "watch it switch from *continue* to *maintain*.\n"
        "- While paused, the **slider** lets you drag to any cycle (during playback it becomes a progress bar), and **Show result** jumps to the end of the engine's life."
    )

    st.subheader("The chart")
    st.markdown(
        "- The **solid orange line** is the actual RUL so far.\n"
        "- The **grey dotted line** is the actual RUL still ahead, which nobody could know at that moment.\n"
        "- The **blue line** is the CNN–LSTM's prediction, the only RUL the agent sees. These are "
        "out-of-fold predictions, so the model never trained on this engine. With the stress test on, the "
        "faint dashed blue line is the original prediction and the solid one is the shifted version.\n"
        "- The thin grey vertical line marks the current cycle; the **red line** appears when the agent "
        "decides to maintain.\n"
        "- At the end of the engine's life, **dashed green and purple lines** show where the threshold rule "
        "and the fixed schedule would have maintained, so all three policies can be compared on the chart.\n"
        "- The **agent's view** strip underneath is the agent's reasoning: how much more it values maintaining "
        "than continuing at each cycle. While the purple line is below 0 it continues; the cycle it crosses into "
        "the red zone above 0 is the cycle it maintains."
    )

    st.subheader("The agent and the status panel")
    st.markdown(
        "Every cycle the DQN agent chooses *continue* or *maintain*. Each extra cycle of use earns +1, "
        "maintaining costs C_m and running to failure costs C_f. The agent waits while the prediction is "
        "comfortably high, and maintains once one more cycle of use is no longer worth the risk of failing. "
        "A higher cost ratio usually makes it maintain earlier.\n\n"
        "The status panel beside the chart shows the current state (**Running**, **Maintain now** or "
        "**Engine failed**) and then, for the current cycle:\n"
        "- **The agent sees**: its three inputs, the predicted RUL, the *trend* (how much the prediction "
        "changed per cycle over the last 5 cycles) and the cycle count.\n"
        "- **It decides**: *Continue* or *Maintain*, with the value gap from the agent's view strip.\n"
        "- **Hidden from the agent**: the actual RUL, shown only so you can judge the decision."
    )

    st.subheader("The outcome cards")
    st.markdown(
        "The three cards compare the DQN agent with two simple rules on the same engine:\n"
        "- **Threshold rule**: maintain once the predicted RUL drops below a fixed number.\n"
        "- **Fixed schedule**: maintain after a fixed number of cycles, ignoring the sensors.\n\n"
        "Each card shows when the policy maintained, how much usable life it threw away by maintaining early, "
        f"and its cost (C_m = {config.C_M} if it maintained in time, C_f = {c_f} if the engine failed). "
        "The cheapest policy, with the least wasted life as tie-breaker, is marked **Best here**. "
        "One engine is only an example; the report compares the policies over all test engines."
    )
