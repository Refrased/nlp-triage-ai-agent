import json
import os
import pandas as pd
import streamlit as st
from agent_core import SupportTriageAgent

st.set_page_config(page_title="NLP Autonomous Triage Agent", layout="wide")
st.title("Autonomous NLP Support & Moderation AI Agent")
st.caption("BTAM531 – Artificial Intelligence | CIA-3 Practical Implementation")

agent = SupportTriageAgent()

presets = {
    "Custom Input": "",
    "Critical Bug (500 Error)": "Production server crashes with 500 error on login and database timeout immediately",
    "Billing Dispute": "I was charged twice for my monthly subscription and need an invoice refund",
    "Feature Request": "Please add dark mode and export reports as pdf on the dashboard",
    "Toxic / Security Threat": "I will hack your server and leak user data you useless idiots",
    "Ambiguous Input (Escalation Test)": "hello help me please",
}

selected = st.selectbox("Load Sample Scenario:", list(presets.keys()))
user_text = st.text_area("Incoming User Message / Ticket:", value=presets[selected], height=100)

if st.button("Run AI Agent", type="primary") and user_text.strip():
    res = agent.run(user_text)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Detected Intent", res.intent)
    col2.metric("Confidence", f"{res.confidence * 100:.1f}%")
    col3.metric("Urgency", res.urgency)
    col4.metric("Status", res.status)

    st.subheader("Agent Reasoning & Execution Trace (Perceive → Decide → Act → Observe)")
    for t in res.traces:
        st.info(f"**[{t.step}]** {t.detail}")

    st.subheader("Extracted Entities & Automated Response")
    c_left, c_right = st.columns(2)
    c_left.json(res.entities if res.entities else {"entities": "None detected"})
    c_right.success(f"**Queue:** {res.assigned_queue}\n\n**Action:** `{res.action_taken}`\n\n**Draft Response:** {res.response_draft}")

st.divider()
st.subheader("Persistent Agent Memory Log (`agent_memory.json`)")
if os.path.exists("agent_memory.json"):
    with open("agent_memory.json", "r", encoding="utf-8") as f:
        records = json.load(f)
    if records:
        df = pd.DataFrame(records)[["ticket_id", "timestamp", "intent", "confidence", "urgency", "assigned_queue", "status"]]
        st.dataframe(df.iloc[::-1], use_container_width=True)