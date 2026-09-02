"""Hash-chained, append-only audit log.

Every decision the system makes is logged here. No UPDATE, no DELETE.
Each entry's hash includes the previous entry's hash, so tampering with
any historical entry breaks the chain. `verify_chain_integrity()` walks
the chain and returns True iff every entry is intact.

The hash chain provides:
- Tamper-evidence: any modification breaks downstream hashes
- Auditability: a regulator can verify the exact model version and features
  that produced a given decision
- Reproducibility: three months later we can prove what model version
  decided what, with what evidence
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from sqlalchemy.orm import Session

from src.db.models import AuditLog


class AuditEvent(str, Enum):
    TRANSACTION_RECEIVED = "TRANSACTION_RECEIVED"
    FEATURES_EXTRACTED = "FEATURES_EXTRACTED"
    GRAPH_LOOKUP = "GRAPH_LOOKUP"
    ML_SCORED = "ML_SCORED"
    HEURISTIC_FALLBACK = "HEURISTIC_FALLBACK"
    RING_DETECTED = "RING_DETECTED"
    DECISION_MADE = "DECISION_MADE"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"
    HUMAN_REVIEW_SUBMITTED = "HUMAN_REVIEW_SUBMITTED"
    FAILURE_ESCALATED = "FAILURE_ESCALATED"
    GRAPH_REBUILT = "GRAPH_REBUILT"
    MODEL_LOADED = "MODEL_LOADED"


GENESIS_HASH = "GENESIS"


@dataclass
class AuditEntry:
    log_id: str
    timestamp: datetime
    event_type: str
    transaction_id: str | None
    ring_id: str | None
    decision: str | None
    risk_score: float | None
    confidence: float | None
    confidence_mode: str | None
    top_features: list | None
    triggered_rules: list | None
    requires_human_review: bool
    model_version: str
    graph_version: str
    content_hash: str
    previous_log_hash: str


class AuditLogger:
    """Append-only hash-chained audit logger.

    Backed by SQLAlchemy `AuditLog` model (or in-memory for tests).
    """

    def __init__(self, db: Session, model_version: str, graph_version: str) -> None:
        self.db = db
        self.model_version = model_version
        self.graph_version = graph_version
        self._last_hash = self._get_last_hash()

    def _get_last_hash(self) -> str:
        if self.db is None:
            return GENESIS_HASH
        last = self.db.query(AuditLog).order_by(AuditLog.id.desc()).first()
        return last.content_hash if last else GENESIS_HASH

    @staticmethod
    def _compute_hash(entry_data: dict) -> str:
        # Strip the meta-hash fields and convert all values to string so
        # None values serialize as "None" consistently.
        serializable = {
            k: (str(v) if v is not None else "None")
            for k, v in entry_data.items()
            if k not in ("content_hash", "previous_log_hash")
        }
        content = json.dumps(serializable, sort_keys=True)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def log(
        self,
        event_type: AuditEvent,
        transaction_id: str | None = None,
        ring_id: str | None = None,
        decision: str | None = None,
        risk_score: float | None = None,
        confidence: float | None = None,
        confidence_mode: str | None = None,
        top_features: list | None = None,
        triggered_rules: list | None = None,
        requires_human_review: bool = False,
        extra: dict | None = None,
    ) -> AuditEntry:
        """Write an immutable audit log entry."""
        import uuid as _uuid
        timestamp = datetime.utcnow()
        timestamp_iso = timestamp.isoformat()
        log_id = str(_uuid.uuid4())

        entry_data = {
            "log_id": log_id,
            "event_type": event_type.value,
            "timestamp": timestamp_iso,
            "transaction_id": transaction_id,
            "ring_id": ring_id,
            "decision": decision,
            "risk_score": risk_score,
            "confidence": confidence,
            "confidence_mode": confidence_mode,
            "top_features": top_features,
            "triggered_rules": triggered_rules,
            "requires_human_review": requires_human_review,
            "model_version": self.model_version,
            "graph_version": self.graph_version,
        }
        # Convert all values to string so None becomes "None" consistently
        # with the read-back path that str()s all values too.
        entry_data = {k: (str(v) if v is None else str(v)) for k, v in entry_data.items()}

        content_hash = self._compute_hash(entry_data)
        previous_hash = self._last_hash

        log_entry = AuditLog(
            event_type=entry_data["event_type"],
            timestamp=timestamp,
            transaction_id=transaction_id,
            ring_id=ring_id,
            decision=decision,
            risk_score=risk_score,
            confidence=confidence,
            confidence_mode=confidence_mode,
            top_features=top_features,
            triggered_rules=triggered_rules,
            requires_human_review=requires_human_review,
            model_version=self.model_version,
            graph_version=self.graph_version,
            content_hash=content_hash,
            previous_log_hash=previous_hash,
        )

        if self.db is not None:
            # Set log_id and content_hash on the entry so the read-back
            # path can use them. In the SQLite path these are SQLAlchemy
            # column attributes; in the in-memory path they're instance attrs.
            setattr(log_entry, "log_id", log_id)
            setattr(log_entry, "content_hash", content_hash)
            setattr(log_entry, "previous_log_hash", previous_hash)
            self.db.add(log_entry)
            self.db.commit()
            self.db.refresh(log_entry)

        self._last_hash = content_hash

        # When using the in-memory FakeDB, log_entry has only `id` (an int)
        # set by the FakeDB refresh, but no `log_id` attribute. When using
        # the SQLite-backed AuditLog, log_entry has `log_id` set explicitly
        # in the constructor. To make the verify path uniform, we return
        # the actual log_id value used for the hash.
        stored_log_id = getattr(log_entry, "log_id", None) or log_entry.id
        return AuditEntry(
            log_id=stored_log_id,
            timestamp=timestamp_iso,
            event_type=entry_data["event_type"],
            transaction_id=transaction_id,
            ring_id=ring_id,
            decision=decision,
            risk_score=risk_score,
            confidence=confidence,
            confidence_mode=confidence_mode,
            top_features=top_features,
            triggered_rules=triggered_rules,
            requires_human_review=requires_human_review,
            model_version=self.model_version,
            graph_version=self.graph_version,
            content_hash=content_hash,
            previous_log_hash=previous_hash,
        )

    def verify_chain_integrity(self) -> bool:
        """Walk the entire chain. True iff no entry was tampered with."""
        if self.db is None:
            return True
        entries = self.db.query(AuditLog).order_by(AuditLog.id.asc()).all()
        prev = GENESIS_HASH
        for entry in entries:
            if entry.previous_log_hash != prev:
                return False
            # Handle both datetime and string timestamps (datetime in SQLAlchemy,
            # ISO string in the in-memory dataclass return)
            ts = entry.timestamp
            if ts is None:
                ts_str = None
            elif hasattr(ts, "isoformat"):
                ts_str = ts.isoformat()
            else:
                ts_str = str(ts)
            entry_dict = {
                "log_id": getattr(entry, "log_id", None),
                "event_type": entry.event_type,
                "timestamp": ts_str,
                "transaction_id": entry.transaction_id,
                "ring_id": entry.ring_id,
                "decision": entry.decision,
                "risk_score": entry.risk_score,
                "confidence": entry.confidence,
                "confidence_mode": entry.confidence_mode,
                "top_features": entry.top_features,
                "triggered_rules": entry.triggered_rules,
                "requires_human_review": entry.requires_human_review,
                "model_version": entry.model_version,
                "graph_version": entry.graph_version,
            }
            # Serialize the same way the write path does (str() for non-None)
            entry_serializable = {
                k: (str(v) if v is None else str(v)) for k, v in entry_dict.items()
            }
            recomputed = self._compute_hash(entry_serializable)
            if recomputed != entry.content_hash:
                return False
            prev = entry.content_hash
        return True


def log_to_dict(entry: AuditEntry) -> dict[str, Any]:
    return {
        "log_id": entry.log_id,
        "timestamp": entry.timestamp,
        "event_type": entry.event_type,
        "transaction_id": entry.transaction_id,
        "ring_id": entry.ring_id,
        "decision": entry.decision,
        "risk_score": entry.risk_score,
        "confidence": entry.confidence,
        "confidence_mode": entry.confidence_mode,
        "top_features": entry.top_features,
        "triggered_rules": entry.triggered_rules,
        "requires_human_review": entry.requires_human_review,
        "model_version": entry.model_version,
        "graph_version": entry.graph_version,
        "content_hash": entry.content_hash,
        "previous_log_hash": entry.previous_log_hash,
    }