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
    "- **Engine** and **Cost ratio** pick what to replay. Changing either restarts the replay at cycle 1.\n"
    "- **Jump to decision** skips the long healthy stretch and plays the last part of the engine's life, "
    "starting 40 cycles before the agent decides. This is the quickest way to see the agent at work.\n"
    "- **Play / Pause**, **Reset** and **Skip to end** control the replay; **Speed** sets how many "
    "cycles it moves per step. The slider under the chart lets you drag to any cycle."
)

st.subheader("The chart")
st.markdown(
    "- The **solid orange line** is the actual RUL so far.\n"
    "- The **grey dotted line** is the actual RUL still ahead, which nobody could know at that moment.\n"
    "- The **blue line** is the CNN–LSTM's prediction. These are out-of-fold predictions, so the model "
    "never trained on this engine. The prediction is most accurate near the end of life, where the "
    "decision is made.\n"
    "- The thin grey vertical line marks the current cycle; the **red line** appears when the agent "
    "decides to maintain.\n"
    "- At the end of the engine's life, **dashed green and purple lines** show where the threshold rule "
    "and the fixed schedule would have maintained, so all three policies can be compared on the chart."
)

st.subheader("The agent and the status panel")
st.markdown(
    "Every cycle the DQN agent chooses *continue* or *maintain*. It sees three things: the predicted RUL, "
    "how fast that prediction fell over the last 5 cycles, and the cycle count. It never sees the actual "
    "RUL. Each extra cycle of use earns +1, maintaining costs C_m and running to failure costs C_f. "
    "The agent waits while the prediction is comfortably high, and maintains once one more cycle of use "
    "is no longer worth the risk of failing. A higher cost ratio makes it maintain earlier.\n\n"
    "The status panel beside the chart shows the current state (**Running**, **Maintain now** or "
    "**Engine failed**), the agent's decision at this cycle, and the predicted next to the actual RUL. "
    "Hover the **?** on *Agent decision* to see the two values the agent compared."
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
