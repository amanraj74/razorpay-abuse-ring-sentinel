"""Streamlit dashboard entry point.

Layout:
- Sidebar: KPI cards + page navigation (auto from pages/ folder)
- Pages:
  - 1_overview.py            Headline KPIs + risk timeline + recent alerts
  - 2_ring_explorer.py       Per-ring deep dive + interactive graph
  - 3_transaction_scorer.py  Live score a transaction
  - 4_metrics.py             PR/ROC/threshold sensitivity/feature importance
  - 5_audit_trail.py         Audit log + chain integrity check

Run:  streamlit run dashboard/app.py --server.port 8501
"""

from __future__ import annotations

import streamlit as st


st.set_page_config(
    page_title="Abuse-Ring Sentinel",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Abuse-Ring Sentinel")
st.caption("Graph-intelligence fraud ring detection — Hackathon demo")

st.markdown("---")
st.subheader("Quick Links")
st.markdown("""
- **Overview** — Headline KPIs + recent alerts
- **Ring Explorer** — Per-ring breakdown + interactive graph
- **Transaction Scorer** — Score any transaction live
- **Metrics** — Ablation, threshold sensitivity, feature importance
- **Audit Trail** — Immutable hash-chained log + integrity check
""")

with st.sidebar:
    st.header("At a Glance")
    st.metric("AUC-ROC", "0.9935")
    st.metric("AUC-PR", "0.9254")
    st.metric("F1 @ optimal", "0.8588")
    st.metric("Ring Detection", "7 / 7", "100%")
    st.metric("Net Savings", "₹704,881")
    st.caption("Held-out test set, 18 days. See the **Metrics** page for detail.")
