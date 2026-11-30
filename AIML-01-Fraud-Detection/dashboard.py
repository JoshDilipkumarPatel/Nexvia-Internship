"""Analyst dashboard for reviewing Sentinel alerts."""
from __future__ import annotations

import os
import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Sentinel | Analyst desk", page_icon="◈", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: #181818; color: #f6f6f6; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; }
.metric-card { background: #1F1F1F; border: 1px solid #313131; border-radius: 16px; padding: 16px; }
.eyebrow { color: #a7a7a7; font-size: 12px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }
h1, h2, h3 { font-weight: 600 !important; text-wrap: balance; }
p { text-wrap: pretty; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=5)
def fetch_cases() -> list[dict]:
    response = requests.get(f"{API_URL}/v1/cases", timeout=3)
    response.raise_for_status()
    return response.json()


def patch_case(case_id: str, status: str, label: str | None, note: str) -> None:
    response = requests.patch(f"{API_URL}/v1/cases/{case_id}", json={
        "status": status, "feedback_label": label, "analyst_note": note or None,
    }, timeout=3)
    response.raise_for_status()
    fetch_cases.clear()


st.markdown("<p class='eyebrow'>Sentinel operations</p>", unsafe_allow_html=True)
st.title("Review the next risk signal")
st.caption("Score live transactions, inspect linked activity, and feed confirmed outcomes back into the monitoring loop.")

try:
    cases = fetch_cases()
except requests.RequestException:
    st.error("The scoring API is unavailable. Start FastAPI on port 8000, then refresh this page.")
    cases = []

open_cases = [case for case in cases if case["status"] == "open"]
with st.container():
    left, mid, right = st.columns(3)
    left.metric("Open alerts", len(open_cases))
    mid.metric("Review or block queue", len(cases))
    right.metric("Confirmed fraud", sum(case["feedback_label"] == "fraud" for case in cases))

st.divider()
if not cases:
    st.info("No alerts need review. Replay transactions to populate the queue.")
    st.code("python scripts/replay_transactions.py --limit 500", language="bash")
    st.stop()

table = pd.DataFrame(cases)
table["fraud_score"] = table["fraud_score"].map(lambda score: f"{score:.1%}")
st.subheader("Alert queue")
st.dataframe(
    table[["transaction_id", "created_at", "customer_id", "amount", "fraud_score", "decision", "status", "feedback_label"]],
    width="stretch", hide_index=True,
)

choices = {f"{case['transaction_id']}  ·  {case['fraud_score']:.1%}": case for case in cases}
selected_label = st.selectbox("Open an alert", choices, index=0)
selected = choices[selected_label]
st.subheader(f"Case {selected['transaction_id']}")
detail, action = st.columns([3, 2])
with detail:
    st.write(f"**Decision:** {selected['decision'].title()}")
    st.write(f"**Customer:** {selected['customer_id']}  |  **Account:** {selected['account_id']}")
    st.write(f"**Amount:** {selected['amount']:,.2f}")
    st.write("**Why it was surfaced**")
    for reason in selected["reasons"]:
        st.write(f"• {reason}")
with action:
    with st.form("case_action"):
        status = st.selectbox("Case status", ["open", "investigating", "closed"], index=["open", "investigating", "closed"].index(selected["status"]))
        feedback = st.selectbox("Feedback label", ["Unlabelled", "fraud", "legitimate"], index=0)
        note = st.text_area("Analyst note", value=selected.get("analyst_note") or "")
        submitted = st.form_submit_button("Save case decision", type="primary")
    if submitted:
        patch_case(selected["transaction_id"], status, None if feedback == "Unlabelled" else feedback, note)
        st.success("Case decision saved. The label is available for retraining.")
        st.rerun()
