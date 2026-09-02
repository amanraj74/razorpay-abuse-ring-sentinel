"""Scoring endpoint — POST /transactions/score.

This is the live scoring endpoint. A merchant (or Razorpay webhook) sends a
transaction; we return risk score, decision, top SHAP features, and a
counterfactual explanation. Every call is logged to the audit chain.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from src.api.scoring import ScoredTransaction, get_engine
from src.api.schemas import (
    FeatureExplanationOut,
    TransactionIn,
    TransactionOut,
    CounterfactualOut,
)
from src.audit.logger import AuditEvent, AuditLogger
from src.config import PROJECT_ROOT


router = APIRouter(prefix="/transactions", tags=["transactions"])


def get_audit_logger() -> AuditLogger:
    """Audit logger backed by a local SQLite database."""
    db_path = PROJECT_ROOT / "abuse_ring_sentinel.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    _ensure_audit_table(conn)
    return AuditLoggerInMemory(conn)


def _ensure_audit_table(conn: sqlite3.Connection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_id TEXT UNIQUE NOT NULL,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            transaction_id TEXT,
            ring_id TEXT,
            decision TEXT,
            risk_score REAL,
            confidence REAL,
            confidence_mode TEXT,
            top_features TEXT,
            triggered_rules TEXT,
            requires_human_review INTEGER DEFAULT 0,
            model_version TEXT,
            graph_version TEXT,
            content_hash TEXT NOT NULL,
            previous_log_hash TEXT NOT NULL
        )
    """)
    conn.commit()


class AuditLoggerInMemory:
    """SQLite-backed adapter matching the AuditLogger interface."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def log(self, event_type, **kwargs) -> dict:
        import hashlib
        import uuid
        from datetime import datetime
        cur = self.conn.cursor()
        cur.execute("SELECT content_hash FROM audit_logs ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        prev_hash = row["content_hash"] if row else "GENESIS"
        log_id = str(uuid.uuid4())
        timestamp = datetime.utcnow().isoformat()

        # Build entry dict with explicit types matching the INSERT columns
        # so the hash matches what gets stored and what comes back.
        entry = {
            "log_id": log_id,
            "timestamp": timestamp,
            "event_type": event_type.value,
            "transaction_id": kwargs.get("transaction_id"),
            "ring_id": kwargs.get("ring_id"),
            "decision": kwargs.get("decision"),
            "risk_score": kwargs.get("risk_score"),
            "confidence": kwargs.get("confidence"),
            "confidence_mode": kwargs.get("confidence_mode"),
            "top_features": json.dumps(kwargs.get("top_features")) if kwargs.get("top_features") else None,
            "triggered_rules": json.dumps(kwargs.get("triggered_rules")) if kwargs.get("triggered_rules") else None,
            "requires_human_review": int(bool(kwargs.get("requires_human_review", False))),
            "model_version": kwargs.get("model_version"),
            "graph_version": kwargs.get("graph_version"),
        }
        # Convert all values to string so None becomes "None" consistently
        # with the read-back path that uses default=str.
        entry_serializable = {k: (str(v) if v is not None else "None") for k, v in entry.items()}
        content = json.dumps(entry_serializable, sort_keys=True)
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        cur.execute("""
            INSERT INTO audit_logs (
                log_id, timestamp, event_type, transaction_id, ring_id,
                decision, risk_score, confidence, confidence_mode,
                top_features, triggered_rules, requires_human_review,
                model_version, graph_version, content_hash, previous_log_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            log_id,
            timestamp,
            entry["event_type"],
            entry["transaction_id"],
            entry["ring_id"],
            entry["decision"],
            entry["risk_score"],
            entry["confidence"],
            entry["confidence_mode"],
            entry["top_features"],
            entry["triggered_rules"],
            entry["requires_human_review"],
            entry["model_version"],
            entry["graph_version"],
            content_hash,
            prev_hash,
        ))
        self.conn.commit()
        return {"log_id": log_id, "content_hash": content_hash}


@router.post("/score", response_model=TransactionOut)
def score_transaction(
    payload: TransactionIn,
    audit: AuditLoggerInMemory = Depends(get_audit_logger),
) -> TransactionOut:
    """Score a single transaction. Returns risk score + decision + explanation."""
    try:
        engine = get_engine()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Model not loaded: {e}")

    try:
        scored: ScoredTransaction = engine.score(payload.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Scoring failed: {e}")

    audit_entry = audit.log(
        event_type=AuditEvent.DECISION_MADE,
        transaction_id=scored.transaction_id,
        ring_id=scored.ring_id,
        decision=scored.decision,
        risk_score=scored.risk_score,
        confidence=scored.confidence,
        confidence_mode=scored.confidence_mode,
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
        top_features=[
            FeatureExplanationOut(
                feature=f["feature"],
                value=f["value"],
                shap_impact=f["shap_impact"],
                direction=f["direction"],
                human_readable=_explain_feature(f["feature"], f["value"], f["shap_impact"]),
            )
            for f in scored.top_features
        ],
        counterfactual=CounterfactualOut(**scored.counterfactual) if scored.counterfactual else None,
        requires_human_review=scored.requires_human_review,
        audit_log_id=audit_entry["log_id"],
        processed_at=scored.transaction_id and __import__("datetime").datetime.utcnow(),
    )


def _explain_feature(feature: str, value: float, impact: float) -> str:
    """Human-readable explanation for a SHAP feature."""
    direction = "raises" if impact > 0 else "lowers"
    templates = {
        "contamination_score": f"Customer is connected to a {'HIGH_RISK' if value > 0.8 else 'SUSPICIOUS' if value > 0.5 else 'WATCH'} fraud ring (contamination: {value:.0%})",
        "device_sharing_count": f"Device shared with {int(value)} other customer account{'s' if int(value) != 1 else ''}",
        "node_pagerank": f"Customer has high graph centrality (PageRank {value:.4f})",
        "ring_risk_score": f"Community risk score is {value:.0%}",
        "ip_subnet_sharing_count": f"IP subnet shared with {int(value)} other customer accounts",
        "is_sub_threshold": "Amount is just below a velocity threshold (₹5,000 or ₹10,000)" if value else "Amount is not sub-threshold",
        "amount_log": f"Amount ₹{__import__('math').exp(value) - 1:.0f}",
        "is_night": "Transaction between 23:00 and 05:59" if value else "Transaction during daytime",
        "tx_velocity_1h": f"{int(value)} transactions in the last hour" if value >= 1 else "No recent transactions",
        "amount_velocity_1h": f"₹{value:.0f} total in last hour" if value > 0 else "No recent amount velocity",
    }
    if feature in templates:
        return templates[feature]
    return f"{feature}: {value:.3f} ({direction} risk)"


@router.post("/score/batch")
def score_batch(payload: dict) -> dict:
    """Score up to 100 transactions at once. Returns list of scored results."""
    if "transactions" not in payload:
        raise HTTPException(status_code=400, detail="Missing 'transactions' field")
    txns = payload["transactions"]
    if not isinstance(txns, list) or len(txns) > 100:
        raise HTTPException(status_code=400, detail="transactions must be a list of <= 100 items")
    engine = get_engine()
    results = []
    for txn in txns:
        try:
            validated = TransactionIn(**txn)
            scored = engine.score(validated.model_dump())
            results.append({
                "transaction_id": scored.transaction_id,
                "risk_score": scored.risk_score,
                "decision": scored.decision,
                "risk_label": scored.risk_label,
                "ring_id": scored.ring_id,
                "requires_human_review": scored.requires_human_review,
            })
        except Exception as e:
            results.append({"error": str(e), "transaction_id": txn.get("transaction_id")})
    return {"results": results, "count": len(results)}
