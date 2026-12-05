"""Page 1 — Overview. Headline KPIs + risk timeline + recent alerts."""

import json
import sys
from datetime import datetime
from pathlib import Path

# Ensure workspace project root is first in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if "src" in sys.modules and not (
    getattr(sys.modules["src"], "__file__", None) or ""
).startswith(str(PROJECT_ROOT)):
    del sys.modules["src"]

import pandas as pd
import streamlit as st


@st.cache_data
def load_metadata():
    p = PROJECT_ROOT / "data" / "models" / "model_metadata.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


@st.cache_data
def load_test_transactions() -> pd.DataFrame:
    p = PROJECT_ROOT / "data" / "test_set" / "test_transactions.parquet"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


def main() -> None:
    st.title("Overview")
    st.caption("Headline numbers from the held-out 18-day test set")

    meta = load_metadata()
    if meta is None:
        st.error("No model metadata found. Run `python -m scripts.copy_kaggle_artifacts` to import Kaggle outputs.")
        return

    m = meta["metrics"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AUC-ROC", f"{m['auc_roc']:.4f}")
    col2.metric("AUC-PR", f"{m['auc_pr']:.4f}")
    col3.metric("F1 @ optimal", f"{m['f1']:.4f}")
    col4.metric("Precision / Recall", f"{m['precision']:.3f} / {m['recall']:.3f}")

    col5, col6, col7, col8 = st.columns(4)
    col5.metric("Ring Detection", f"{m['ring_detected_count']} / {m['total_planted_rings']}",
               f"{m['ring_detection_rate']:.0%}")
    col6.metric("Net Savings", f"₹{m['net_savings_inr']:,.0f}")
    col7.metric("Bias FPR Gap", f"{m['fpr_gap']:.3f}",
               "PASS" if m['fpr_gap'] < 0.05 else "FAIL")
    col8.metric("Drift Features", f"{m['n_drift_features']}")

    st.markdown("---")
    st.subheader("Per-ring detection")
    test_df = load_test_transactions()
    if test_df.empty:
        st.info("No test transactions loaded.")
        return

    fraud_df = test_df[test_df["is_fraud"]].copy()
    fraud_df["date"] = pd.to_datetime(fraud_df["timestamp"]).dt.date

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("**Fraud volume over time**")
        daily = fraud_df.groupby("date").size().reset_index(name="count")
        st.line_chart(daily.set_index("date"))

    with col_r:
        st.markdown("**Fraud by ring type**")
        type_counts = fraud_df.groupby("ring_type").size().reset_index(name="count")
        st.bar_chart(type_counts.set_index("ring_type"))

    st.markdown("---")
    st.subheader("Top detected rings")
    rings_path = PROJECT_ROOT / "data" / "processed" / "detected_rings.json"
    if rings_path.exists():
        rings = json.loads(rings_path.read_text())
        rings_sorted = sorted(rings, key=lambda r: r.get("risk_score", 0), reverse=True)[:10]
        rows = []
        for r in rings_sorted:
            rows.append({
                "Ring ID": r["ring_id"],
                "Status": r.get("status", "WATCH"),
                "Risk Score": round(r.get("risk_score", 0), 3),
                "Members": len(r.get("member_customer_ids", [])),
                "Device Sharing": round(r.get("device_sharing_ratio", 0), 3),
            })
        st.dataframe(rows, use_container_width=True)


if __name__ == "__main__":
    main()
