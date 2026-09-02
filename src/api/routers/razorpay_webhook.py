"""Razorpay webhook listener — POST /webhooks/razorpay.

Recieves payment.captured (and related) events, verifies HMAC-SHA256
signature on the raw body bytes, maps the payment schema to our
internal transaction format, scores it, and logs to the audit chain.

Defense-only: this endpoint NEVER mutates Razorpay state. It only
scores and reports. The merchant decides what to do with the verdict.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from src.api.scoring import get_engine
from src.api.schemas import TransactionIn, TransactionOut
from src.api.routers.score import get_audit_logger, _explain_feature, AuditLoggerInMemory
from src.config import settings
from src.security.webhook import verify_razorpay_signature


router = APIRouter(prefix="/webhooks", tags=["webhooks"])


_RAZORPAY_TO_INTERNAL = {
    "id": "transaction_id",
    "order_id": "razorpay_order_id",
    "amount": "amount_paise",       # Razorpay stores paise; we divide on read
    "currency": "currency",
    "status": "status",
    "method": "payment_method",
    "vpa": "upi_handle",
    "card.last4": "card_last4_hash",
    "email": "email_hash",
    "contact": "phone_hash",
    "notes.device_id": "device_id",
    "notes.ip": "ip_address",
    "notes.user_agent": "user_agent_hash",
    "fee": "razorpay_fee_paise",
    "tax": "razorpay_tax_paise",
    "error_code": "failure_code",
    "captured_at": "captured_at",
    "international": "is_international",
}


def _map_razorpay_payment(payload: dict) -> TransactionIn:
    """Map Razorpay's payment schema to our internal transaction format."""
    p = payload.get("payload", {}).get("payment", {}).get("entity", payload)
    return TransactionIn(
        transaction_id=p.get("id", "unknown"),
        customer_id=p.get("order_id", p.get("customer_id", "unknown")),
        merchant_id=p.get("merchant_id", "unknown"),
        amount=p.get("amount", 0) / 100,
        timestamp=datetime.utcnow(),
        payment_method=p.get("method", "UPI").upper(),
        status=p.get("status", "SUCCESS").upper(),
        device_id=p.get("notes", {}).get("device_id", "unknown"),
        ip_address=p.get("notes", {}).get("ip", "0.0.0.0"),
        phone_number=p.get("contact", ""),
        email_domain=p.get("email", "gmail.com").split("@")[-1] if p.get("email") else "gmail.com",
        billing_pincode=p.get("notes", {}).get("pincode", "110001"),
    )


@router.post("/razorpay", response_model=TransactionOut)
async def razorpay_webhook(
    request: Request,
    x_razorpay_signature: str = Header(""),
    audit: AuditLoggerInMemory = Depends(get_audit_logger),
) -> TransactionOut:
    """Receive Razorpay payment events, verify signature, score, and log."""
    body = await request.body()

    if not verify_razorpay_signature(body, x_razorpay_signature, settings.rzp_webhook_secret):
        raise HTTPException(status_code=401, detail="Invalid Razorpay webhook signature")

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    event = payload.get("event", "")
    if event not in ("payment.captured", "payment.failed", "refund.created", "payment.authorized"):
        return {
            "transaction_id": "ignored",
            "customer_id": "",
            "risk_score": 0.0,
            "risk_label": "CLEAN",
            "decision": "PASS",
            "confidence": 0.0,
            "confidence_mode": "ML_MODEL",
            "ring_id": None,
            "ring_status": None,
            "contamination_score": 0.0,
            "top_features": [],
            "counterfactual": None,
            "requires_human_review": False,
            "audit_log_id": None,
            "processed_at": datetime.utcnow(),
        }

    txn = _map_razorpay_payment(payload)
    engine = get_engine()
    scored = engine.score(txn.model_dump())

    audit_entry = audit.log(
        event_type=__import__("src.audit.logger", fromlist=["AuditEvent"]).AuditEvent.DECISION_MADE,
        transaction_id=scored.transaction_id,
        ring_id=scored.ring_id,
        decision=scored.decision,
        risk_score=scored.risk_score,
        confidence=scored.confidence,
        confidence_mode="ML_MODEL",
        top_features=scored.top_features,
        requires_human_review=scored.requires_human_review,
        model_version=engine.model_version,
        graph_version=engine.model_version,
    )

    return TransactionOut(
        transaction_id=scored.transaction_id,
        customer_id=scored.customer_id,
        risk_score=scored.risk_score,
        risk_label=scored.risk_label,
        decision=scored.decision,
        confidence=scored.confidence,
        confidence_mode=scored.confidence_mode,
        ring_id=scored.ring_id,
        ring_status=scored.ring_status,
        contamination_score=scored.contamination_score,
        top_features=[],
        counterfactual=None,
        requires_human_review=scored.requires_human_review,
        audit_log_id=audit_entry["log_id"],
        processed_at=datetime.utcnow(),
    )
