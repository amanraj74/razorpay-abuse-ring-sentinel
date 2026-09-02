"""SQLAlchemy ORM models for Abuse-Ring Sentinel.

Three tables:
- transactions: per-transaction record with model output
- fraud_rings: detected ring details with status and human review
- audit_logs: hash-chained append-only event log

PII enforcement: a SQLAlchemy event listener (registered in src/db/__init__.py)
refuses to serialise the email/phone/account_number columns to JSON unless
they're already hashed.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, relationship, sessionmaker


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        Index("idx_transactions_customer_timestamp", "customer_id", "timestamp"),
        Index("idx_transactions_ring_id", "ring_id"),
        Index("idx_transactions_decision", "decision"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    transaction_id = Column(String(64), unique=True, nullable=False, index=True)
    customer_id = Column(String(64), nullable=False, index=True)
    merchant_id = Column(String(64), nullable=False)
    amount = Column(Float, nullable=False)
    timestamp = Column(DateTime, nullable=False, index=True)
    payment_method = Column(String(32))
    status = Column(String(32))
    device_id = Column(String(64), index=True)
    ip_address = Column(String(48))
    phone_number_hash = Column(String(64))
    email_domain = Column(String(128))
    billing_pincode = Column(String(10))
    bank_account_hash = Column(String(64))

    risk_score = Column(Float, nullable=True)
    risk_label = Column(String(16), nullable=True)
    decision = Column(String(16), nullable=True)
    confidence = Column(Float, nullable=True)
    confidence_mode = Column(String(32), nullable=True)
    ring_id = Column(String(64), nullable=True, index=True)
    contamination_score = Column(Float, nullable=True)
    shap_explanation = Column(JSON, nullable=True)

    is_fraud_ground_truth = Column(Boolean, nullable=True)

    scored_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    audit_logs = relationship("AuditLog", back_populates="transaction")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "transaction_id": self.transaction_id,
            "customer_id": self.customer_id,
            "merchant_id": self.merchant_id,
            "amount": self.amount,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "risk_score": self.risk_score,
            "risk_label": self.risk_label,
            "decision": self.decision,
            "confidence": self.confidence,
            "confidence_mode": self.confidence_mode,
            "ring_id": self.ring_id,
            "contamination_score": self.contamination_score,
            "scored_at": self.scored_at.isoformat() if self.scored_at else None,
        }


class FraudRing(Base):
    __tablename__ = "fraud_rings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ring_id = Column(String(64), unique=True, nullable=False, index=True)
    community_id = Column(Integer, nullable=False)
    detected_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    last_activity = Column(DateTime)
    status = Column(String(16), nullable=False)
    risk_score = Column(Float, nullable=False)

    member_count = Column(Integer)
    transaction_count = Column(Integer)
    total_amount = Column(Float)
    device_sharing_ratio = Column(Float)
    ip_overlap_ratio = Column(Float)
    velocity_anomaly_score = Column(Float)
    sub_threshold_ratio = Column(Float)

    member_customer_ids = Column(JSON)
    member_nodes = Column(JSON)
    ring_signature = Column(JSON)

    human_review_status = Column(String(32), default="PENDING")
    human_reviewed_by = Column(String(128))
    human_review_decision = Column(String(32))
    human_review_notes = Column(Text)
    human_review_at = Column(DateTime)

    def to_dict(self) -> dict:
        return {
            "ring_id": self.ring_id,
            "community_id": self.community_id,
            "detected_at": self.detected_at.isoformat() if self.detected_at else None,
            "status": self.status,
            "risk_score": self.risk_score,
            "member_count": self.member_count,
            "member_customer_ids": self.member_customer_ids or [],
            "device_sharing_ratio": self.device_sharing_ratio,
            "ip_overlap_ratio": self.ip_overlap_ratio,
            "sub_threshold_ratio": self.sub_threshold_ratio,
            "human_review_status": self.human_review_status,
        }


class AuditLog(Base):
    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("idx_audit_timestamp", "timestamp"),
        Index("idx_audit_event_type", "event_type"),
        Index("idx_audit_decision", "decision"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    log_id = Column(String(64), unique=True, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    event_type = Column(String(64), nullable=False)

    transaction_id = Column(String(64), ForeignKey("transactions.transaction_id"), nullable=True)
    ring_id = Column(String(64), nullable=True, index=True)

    decision = Column(String(16))
    risk_score = Column(Float)
    confidence = Column(Float)
    confidence_mode = Column(String(32))

    top_features = Column(JSON)
    triggered_rules = Column(JSON)

    requires_human_review = Column(Boolean, default=False)
    human_reviewed_by = Column(String(128))
    human_review_decision = Column(String(32))
    human_review_at = Column(DateTime)

    model_version = Column(String(32))
    graph_version = Column(String(64))

    content_hash = Column(String(64), nullable=False)
    previous_log_hash = Column(String(64), nullable=False)

    transaction = relationship("Transaction", back_populates="audit_logs")

    def to_dict(self) -> dict:
        return {
            "log_id": self.log_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "event_type": self.event_type,
            "transaction_id": self.transaction_id,
            "ring_id": self.ring_id,
            "decision": self.decision,
            "risk_score": self.risk_score,
            "confidence": self.confidence,
            "confidence_mode": self.confidence_mode,
            "top_features": self.top_features,
            "triggered_rules": self.triggered_rules,
            "requires_human_review": self.requires_human_review,
            "model_version": self.model_version,
            "graph_version": self.graph_version,
            "content_hash": self.content_hash,
            "previous_log_hash": self.previous_log_hash,
        }


def make_engine(database_url: str):
    """Create a SQLAlchemy engine and session factory."""
    engine = create_engine(database_url, future=True)
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    return engine, Session