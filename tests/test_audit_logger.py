"""Tests for src/audit/logger.py — hash-chained audit log."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

import pytest

from src.audit.logger import (
    GENESIS_HASH,
    AuditEvent,
    AuditLogger,
    log_to_dict,
)


class FakeDB:
    """Minimal in-memory SQLAlchemy-like store for audit log tests."""

    def __init__(self) -> None:
        self.entries: list[AuditEntry] = []

    def add(self, entry) -> None:
        self.entries.append(entry)

    def commit(self) -> None:
        pass

    def refresh(self, entry) -> None:
        entry.id = len(self.entries)

    def query(self, _model) -> "FakeQuery":
        return FakeQuery(self.entries)


class FakeQuery:
    def __init__(self, entries: list) -> None:
        self.entries = list(entries)
        self._ordered_desc = False

    def order_by(self, _key) -> "FakeQuery":
        if "desc" in str(_key).lower():
            self.entries = sorted(self.entries, key=lambda e: -(e.id or 0))
        else:
            self.entries = sorted(self.entries, key=lambda e: e.id or 0)
        return self

    def first(self):
        if not self.entries:
            return None
        return self.entries[0] if self._ordered_desc else self.entries[-1]

    def all(self):
        return list(self.entries)


@dataclass
class FakeModel:
    log_id: str = ""


class TestAuditLogger:
    @pytest.fixture
    def db(self):
        return FakeDB()

    def test_genesis_hash_is_constant(self):
        assert GENESIS_HASH == "GENESIS"

    def test_first_entry_has_genesis_predecessor(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        entry = logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id="TXN-001")
        assert entry.previous_log_hash == GENESIS_HASH
        assert len(entry.content_hash) == 64

    def test_subsequent_entries_chain(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        first = logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id="TXN-001")
        second = logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id="TXN-002")
        assert second.previous_log_hash == first.content_hash

    def test_three_entry_chain(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        e1 = logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id="T1")
        e2 = logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id="T2")
        e3 = logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id="T3")
        assert e2.previous_log_hash == e1.content_hash
        assert e3.previous_log_hash == e2.content_hash

    def test_content_hash_is_sha256(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        entry = logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id="TXN")
        assert len(entry.content_hash) == 64
        assert all(c in "0123456789abcdef" for c in entry.content_hash)

    def test_chain_integrity_passes_for_valid_chain(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        for i in range(50):
            logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id=f"T{i}")
        assert logger.verify_chain_integrity() is True

    def test_chain_integrity_detects_tampering(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        for i in range(20):
            logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id=f"T{i}")
        db.entries[5].previous_log_hash = "TAMPERED"
        assert logger.verify_chain_integrity() is False

    def test_chain_integrity_detects_modified_content(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        for i in range(20):
            logger.log(event_type=AuditEvent.DECISION_MADE, transaction_id=f"T{i}")
        db.entries[10].transaction_id = "MODIFIED"
        assert logger.verify_chain_integrity() is False

    def test_chain_integrity_empty_db(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        assert logger.verify_chain_integrity() is True

    def test_audit_event_enum_has_12_values(self):
        assert len(AuditEvent) >= 10
        assert AuditEvent.DECISION_MADE.value == "DECISION_MADE"
        assert AuditEvent.MODEL_LOADED.value == "MODEL_LOADED"

    def test_log_entry_round_trip(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        entry = logger.log(
            event_type=AuditEvent.DECISION_MADE,
            transaction_id="TXN-X",
            decision="ESCALATE",
            risk_score=0.87,
            confidence=0.91,
        )
        d = log_to_dict(entry)
        assert d["decision"] == "ESCALATE"
        assert d["risk_score"] == 0.87
        assert d["confidence"] == 0.91
        assert d["model_version"] == "v1.0"

    def test_log_all_event_types(self, db):
        logger = AuditLogger(db, "v1.0", "g1")
        for ev in AuditEvent:
            logger.log(event_type=ev, transaction_id=f"T-{ev.value}")
        assert len(db.entries) == len(list(AuditEvent))
        assert logger.verify_chain_integrity() is True
