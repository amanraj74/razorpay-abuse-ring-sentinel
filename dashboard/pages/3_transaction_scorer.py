"""Page 3 — Live Transaction Scorer. Score any transaction and see explanation."""

import asyncio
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

import streamlit as st
API_URL_DEFAULT = "http://localhost:8000"


def main() -> None:
    st.title("Live Transaction Scorer")
    st.caption("Paste a transaction; get risk score + SHAP explanation + counterfactual")

    api_url = st.text_input("API URL", value=API_URL_DEFAULT)

    with st.form("score_form"):
        col1, col2 = st.columns(2)
        with col1:
            transaction_id = st.text_input("transaction_id", value="TXN-DEMO-001")
            customer_id = st.text_input("customer_id", value="CUST-DEMO-001")
            merchant_id = st.text_input("merchant_id", value="MERCH-001")
            amount = st.number_input("amount (₹)", min_value=1.0, max_value=1_000_000.0, value=4999.0)
        with col2:
            payment_method = st.selectbox("payment_method", ["UPI", "CARD", "NETBANKING", "COD", "WALLET"])
            device_id = st.text_input("device_id", value="DEV-DEMO-001")
            ip_address = st.text_input("ip_address (raw IP)", value="103.45.12.87")
            email_domain = st.text_input("email_domain", value="tempmail.xyz")

        col3, col4 = st.columns(2)
        with col3:
            phone_number = st.text_input("phone_number", value="9876543210")
        with col4:
            billing_pincode = st.text_input("billing_pincode", value="110001")

        submitted = st.form_submit_button("Score transaction")

    if not submitted:
        return

    payload = {
        "transaction_id": transaction_id,
        "customer_id": customer_id,
        "merchant_id": merchant_id,
        "amount": float(amount),
        "timestamp": datetime.utcnow().isoformat(),
        "payment_method": payment_method,
        "status": "SUCCESS",
        "device_id": device_id,
        "ip_address": ip_address,
        "phone_number": phone_number,
        "email_domain": email_domain,
        "billing_pincode": billing_pincode,
    }

    try:
        import httpx
        with st.spinner("Scoring…"):
            resp = httpx.post(f"{api_url.rstrip('/')}/transactions/score", json=payload, timeout=30.0)
        if resp.status_code != 200:
            st.error(f"API error {resp.status_code}: {resp.text}")
            return
        data = resp.json()
    except ImportError:
        st.warning("httpx not installed. Falling back to local ScoringEngine.")
        from src.api.scoring import get_engine
        engine = get_engine()
        scored = engine.score(payload)
        data = {
            "risk_score": scored.risk_score,
            "risk_label": scored.risk_label,
            "decision": scored.decision,
            "confidence": scored.confidence,
            "confidence_mode": scored.confidence_mode,
            "ring_id": scored.ring_id,
            "ring_status": scored.ring_status,
            "contamination_score": scored.contamination_score,
            "top_features": scored.top_features,
            "counterfactual": scored.counterfactual,
            "requires_human_review": scored.requires_human_review,
        }
    except Exception as e:
        st.error(f"Could not reach API: {e}")
        return

    col_res1, col_res2, col_res3, col_res4 = st.columns(4)
    col_res1.metric("Risk score", f"{data['risk_score']:.4f}")
    col_res2.metric("Risk label", data["risk_label"])
    col_res3.metric("Decision", data["decision"])
    col_res4.metric("Confidence", f"{data['confidence']:.4f}")

    if data.get("ring_id"):
        st.info(f"Ring membership: **{data['ring_id']}** (status: {data.get('ring_status', '?')})")

    st.markdown("---")
    st.subheader("Top contributing features")
    if data.get("top_features"):
        rows = [
            {
                "Feature": f["feature"],
                "Value": f["value"],
                "SHAP impact": f["shap_impact"],
                "Direction": f["direction"],
            }
            for f in data["top_features"]
        ]
        st.dataframe(rows, use_container_width=True)

    if data.get("counterfactual"):
        cf = data["counterfactual"]
        st.markdown("---")
        st.subheader("Counterfactual")
        st.info(cf.get("explanation", ""))
        st.caption(cf.get("caveat", ""))


if __name__ == "__main__":
    main()
