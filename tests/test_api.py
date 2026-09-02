"""Tests for src/api/main.py and src/api/routers/."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.scoring import ScoredTransaction


@pytest.fixture
def mock_engine(monkeypatch):
    """Patch the scoring engine so we don't need real model artifacts."""
    engine = MagicMock()

    def score(txn, ring_id_hint=None):
        return ScoredTransaction(
            transaction_id=txn["transaction_id"],
            customer_id=txn["customer_id"],
            risk_score=0.85,
            risk_label="HIGH_RISK",
            decision="ESCALATE",
            confidence=0.91,
            confidence_mode="ML_MODEL",
            ring_id="DETECTED-0688",
            ring_status="HIGH_RISK",
            contamination_score=0.7,
            top_features=[
                {"feature": "device_sharing_count", "value": 5.0,
                 "shap_impact": 0.5, "direction": "increases_risk"},
            ],
            counterfactual=None,
            requires_human_review=True,
        )

    engine.score.side_effect = score
    engine.model_version = "v0.1.0-test"
    monkeypatch.setattr("src.api.routers.score.get_engine", lambda: engine)
    return engine


@pytest.fixture
def client(mock_engine, tmp_path):
    """Wire up a test client with mock artifacts at the right paths."""
    from src.api.routers.score import _ensure_audit_table
    from src.api.routers.audit import get_db_conn as audit_get_db_conn

    models_dir = tmp_path / "data" / "models"
    models_dir.mkdir(parents=True)
    metadata_path = models_dir / "model_metadata.json"
    metadata = {
        "model_version": "v0.1.0-test",
        "metrics": {
            "auc_roc": 0.99, "auc_pr": 0.92, "optimal_threshold": 0.5,
            "precision": 0.84, "recall": 0.88, "f1": 0.86,
            "ring_detection_rate": 1.0, "ring_detected_count": 7,
            "total_planted_rings": 7, "net_savings_inr": 1000.0,
            "fpr_gap": 0.01, "n_drift_features": 0,
            "cv_auc_pr_mean": 0.95, "cv_auc_pr_std": 0.04,
            "cv_auc_mean": 0.95, "cv_auc_std": 0.05,
        },
        "ablation": {
            "A. Rules only": {"precision": 0.1, "recall": 0.1, "f1": 0.1,
                              "auc_pr": 0.05, "fpr": 0.05, "net_savings": -100.0,
                              "threshold": 0.5, "auc_roc": 0.5},
        },
    }
    metadata_path.write_text(json.dumps(metadata))

    proc_dir = tmp_path / "data" / "processed"
    proc_dir.mkdir(parents=True)
    rings_path = proc_dir / "detected_rings.json"
    rings_path.write_text(json.dumps([
        {"ring_id": "RING001", "community_id": 0, "status": "HIGH_RISK",
         "risk_score": 0.95, "member_customer_ids": ["C1", "C2"],
         "device_sharing_ratio": 0.9, "ip_overlap_ratio": 0.5,
         "sub_threshold_ratio": 0.8, "shared_devices": ["D1"],
         "shared_ip_subnets": ["10.1.0.0/24"]},
    ]))

    audit_db_path = tmp_path / "audit.db"
    import sqlite3
    audit_conn = sqlite3.connect(
        str(audit_db_path), detect_types=sqlite3.PARSE_DECLTYPES, check_same_thread=False
    )
    audit_conn.row_factory = sqlite3.Row
    _ensure_audit_table(audit_conn)
    audit_conn.commit()

    def override_get_db_conn():
        return audit_conn

    app = create_app()
    app.dependency_overrides[audit_get_db_conn] = override_get_db_conn

    import src.api.routers.audit as audit_module
    import src.api.routers.metrics as metrics_module
    import src.api.routers.ring as ring_module

    monkey = __import__("_pytest.monkeypatch", fromlist=["MonkeyPatch"]).MonkeyPatch()
    monkey.setattr(audit_module, "PROJECT_ROOT", tmp_path)
    monkey.setattr(metrics_module, "PROJECT_ROOT", tmp_path)
    monkey.setattr(ring_module, "PROJECT_ROOT", tmp_path)

    test_client = TestClient(app)
    yield test_client

    monkey.undo()
    audit_conn.close()


class TestHealth:
    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "model_version" in data
        assert "timestamp" in data


class TestRoot:
    def test_root_lists_endpoints(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "Abuse-Ring Sentinel" in data["service"]
        assert "/transactions/score" in data["endpoints"]
        assert "/rings" in data["endpoints"]
        assert "/metrics/summary" in data["endpoints"]


class TestScoreTransaction:
    def test_score_returns_valid_response(self, client):
        resp = client.post("/transactions/score", json={
            "transaction_id": "TXN-001",
            "customer_id": "CUST-1",
            "merchant_id": "MERCH-1",
            "amount": 4999.0,
            "payment_method": "UPI",
            "device_id": "DEV-1",
            "ip_address": "10.0.0.1",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["risk_score"] == 0.85
        assert data["risk_label"] == "HIGH_RISK"
        assert data["decision"] == "ESCALATE"
        assert data["requires_human_review"] is True
        assert "audit_log_id" in data
        assert "processed_at" in data

    def test_score_rejects_invalid_payment_method(self, client):
        resp = client.post("/transactions/score", json={
            "transaction_id": "TXN-001",
            "customer_id": "CUST-1",
            "merchant_id": "MERCH-1",
            "amount": 100.0,
            "payment_method": "INVALID",
            "device_id": "DEV-1",
            "ip_address": "10.0.0.1",
        })
        assert resp.status_code == 422

    def test_score_rejects_missing_field(self, client):
        resp = client.post("/transactions/score", json={
            "transaction_id": "TXN-001",
            "amount": 100.0,
        })
        assert resp.status_code == 422

    def test_score_batch(self, client):
        resp = client.post("/transactions/score/batch", json={
            "transactions": [
                {"transaction_id": "T1", "customer_id": "C1", "merchant_id": "M1",
                 "amount": 100.0, "payment_method": "UPI", "device_id": "D1", "ip_address": "10.0.0.1"},
                {"transaction_id": "T2", "customer_id": "C2", "merchant_id": "M2",
                 "amount": 200.0, "payment_method": "CARD", "device_id": "D2", "ip_address": "10.0.0.2"},
            ],
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 2
        assert len(data["results"]) == 2

    def test_score_batch_empty_returns_zero_results(self, client):
        resp = client.post("/transactions/score/batch", json={"transactions": []})
        assert resp.status_code == 200
        data = resp.json()
        assert data["count"] == 0
        assert data["results"] == []

    def test_score_batch_rejects_missing_transactions_field(self, client):
        resp = client.post("/transactions/score/batch", json={})
        assert resp.status_code == 400


class TestRings:
    def test_list_rings(self, client):
        resp = client.get("/rings")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["ring_id"] == "RING001"

    def test_list_rings_filter_by_status(self, client):
        resp = client.get("/rings?status=HIGH_RISK")
        assert resp.status_code == 200
        assert len(resp.json()) == 1

    def test_list_rings_filter_by_min_risk(self, client):
        resp = client.get("/rings?min_risk_score=0.5")
        assert resp.status_code == 200
        assert len(resp.json()) == 1

    def test_get_specific_ring(self, client):
        resp = client.get("/rings/RING001")
        assert resp.status_code == 200
        assert resp.json()["ring_id"] == "RING001"

    def test_get_missing_ring_returns_404(self, client):
        resp = client.get("/rings/DOES_NOT_EXIST")
        assert resp.status_code == 404

    def test_review_ring(self, client):
        resp = client.post("/rings/RING001/review", json={
            "reviewer": "analyst_01",
            "decision": "CONFIRMED_FRAUD",
            "notes": "Clear pattern",
        })
        assert resp.status_code == 200
        assert resp.json()["decision"] == "CONFIRMED_FRAUD"


class TestMetrics:
    def test_metrics_summary(self, client):
        resp = client.get("/metrics/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["auc_roc"] == 0.99
        assert data["rings_detected"] == 7

    def test_ablation(self, client):
        resp = client.get("/metrics/ablation")
        assert resp.status_code == 200
        assert "A. Rules only" in resp.json()


class TestAudit:
    def test_audit_log_empty(self, client):
        resp = client.get("/audit/log")
        assert resp.status_code == 200
        assert resp.json()["count"] == 0

    def test_audit_verify_empty_chain(self, client):
        resp = client.get("/audit/verify")
        assert resp.status_code == 200
        assert resp.json()["valid"] is True
        assert resp.json()["n_entries"] == 0

    def test_audit_log_filtered(self, client):
        resp = client.get("/audit/log?event_type=DECISION_MADE")
        assert resp.status_code == 200
