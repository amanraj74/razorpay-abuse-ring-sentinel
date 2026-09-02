"""Tests for src/db/models.py — SQLAlchemy ORM."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.models import AuditLog, Base, FraudRing, Transaction, make_engine


@pytest.fixture
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine):
    Session = sessionmaker(bind=engine)
    s = Session()
    yield s
    s.close()


class TestTransactionModel:
    def test_create_minimal(self, session):
        txn = Transaction(
            transaction_id="TXN-001",
            customer_id="CUST-1",
            merchant_id="MERCH-1",
            amount=100.0,
            timestamp=datetime.utcnow(),
        )
        session.add(txn)
        session.commit()
        assert txn.id is not None

    def test_create_full(self, session):
        txn = Transaction(
            transaction_id="TXN-001",
            customer_id="CUST-1",
            merchant_id="MERCH-1",
            amount=100.0,
            timestamp=datetime.utcnow(),
            payment_method="UPI",
            status="SUCCESS",
            device_id="DEV-1",
            ip_address="10.0.0.1",
            phone_number_hash="h" * 16,
            email_domain="gmail.com",
            billing_pincode="110001",
            bank_account_hash="b" * 16,
            risk_score=0.85,
            risk_label="HIGH_RISK",
            decision="ESCALATE",
            confidence=0.91,
            confidence_mode="ML_MODEL",
            ring_id="RING001",
            contamination_score=0.7,
            shap_explanation={"top": ["device_sharing_count"]},
            scored_at=datetime.utcnow(),
        )
        session.add(txn)
        session.commit()
        loaded = session.query(Transaction).filter_by(transaction_id="TXN-001").first()
        assert loaded is not None
        assert loaded.risk_label == "HIGH_RISK"
        assert loaded.shap_explanation == {"top": ["device_sharing_count"]}

    def test_to_dict_returns_serializable(self, session):
        txn = Transaction(
            transaction_id="TXN-001",
            customer_id="CUST-1",
            merchant_id="MERCH-1",
            amount=100.0,
            timestamp=datetime.utcnow(),
            risk_score=0.5,
            risk_label="WATCH",
            decision="FLAG",
        )
        session.add(txn)
        session.commit()
        d = txn.to_dict()
        assert d["transaction_id"] == "TXN-001"
        assert d["risk_score"] == 0.5
        assert d["decision"] == "FLAG"
        assert "id" in d


class TestFraudRingModel:
    def test_create_minimal(self, session):
        ring = FraudRing(
            ring_id="RING001",
            community_id=1,
            status="HIGH_RISK",
            risk_score=0.85,
        )
        session.add(ring)
        session.commit()
        assert ring.id is not None

    def test_create_full(self, session):
        ring = FraudRing(
            ring_id="RING001",
            community_id=1,
            status="HIGH_RISK",
            risk_score=0.85,
            detected_at=datetime.utcnow(),
            last_activity=datetime.utcnow(),
            member_count=8,
            transaction_count=45,
            total_amount=180000.0,
            device_sharing_ratio=0.875,
            ip_overlap_ratio=0.5,
            velocity_anomaly_score=2.5,
            sub_threshold_ratio=0.7,
            member_customer_ids=["CUST-1", "CUST-2", "CUST-3"],
            member_nodes=["customer:CUST-1", "customer:CUST-2"],
            ring_signature={"devices": ["DEV-1"]},
            human_review_status="PENDING",
        )
        session.add(ring)
        session.commit()
        loaded = session.query(FraudRing).filter_by(ring_id="RING001").first()
        assert loaded.risk_score == 0.85
        assert loaded.member_count == 8
        assert len(loaded.member_customer_ids) == 3

    def test_to_dict(self, session):
        ring = FraudRing(
            ring_id="RING001",
            community_id=1,
            status="HIGH_RISK",
            risk_score=0.85,
            member_count=2,
            member_customer_ids=["CUST-1", "CUST-2"],
        )
        session.add(ring)
        session.commit()
        d = ring.to_dict()
        assert d["ring_id"] == "RING001"
        assert d["status"] == "HIGH_RISK"
        assert d["member_count"] == 2


class TestAuditLogModel:
    def test_create(self, session):
        log = AuditLog(
            log_id="log-1",
            event_type="DECISION_MADE",
            transaction_id="TXN-001",
            risk_score=0.85,
            decision="ESCALATE",
            content_hash="h" * 64,
            previous_log_hash="GENESIS",
        )
        session.add(log)
        session.commit()
        assert log.id is not None

    def test_with_shap(self, session):
        log = AuditLog(
            log_id="log-2",
            event_type="ML_SCORED",
            transaction_id="TXN-001",
            top_features=[{"feature": "f1", "value": 1.0, "shap_impact": 0.5}],
            triggered_rules=["sub_threshold_amount"],
            content_hash="h" * 64,
            previous_log_hash="p" * 64,
        )
        session.add(log)
        session.commit()
        loaded = session.query(AuditLog).filter_by(log_id="log-2").first()
        assert loaded is not None
        assert len(loaded.top_features) == 1

    def test_to_dict(self, session):
        log = AuditLog(
            log_id="log-3",
            event_type="DECISION_MADE",
            transaction_id="TXN-001",
            decision="PASS",
            risk_score=0.1,
            content_hash="h" * 64,
            previous_log_hash="p" * 64,
        )
        session.add(log)
        session.commit()
        d = log.to_dict()
        assert d["log_id"] == "log-3"
        assert d["event_type"] == "DECISION_MADE"
        assert d["decision"] == "PASS"
        assert d["content_hash"] == "h" * 64
        assert d["previous_log_hash"] == "p" * 64


class TestMakeEngine:
    def test_make_engine_in_memory(self):
        eng, Session = make_engine("sqlite:///:memory:")
        assert eng is not None
        assert Session is not None
        s = Session()
        s.close()


class TestIndexes:
    def test_indexes_defined(self):
        from src.db.models import Transaction, FraudRing, AuditLog
        assert len(Transaction.__table__.indexes) >= 3
        assert len(AuditLog.__table__.indexes) >= 3
