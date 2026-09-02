"""Tests for src/api/schemas.py — Pydantic request/response models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    CounterfactualOut,
    FeatureExplanationOut,
    HealthOut,
    MetricsOut,
    RingOut,
    TransactionIn,
    TransactionOut,
)


class TestTransactionIn:
    def test_minimal_valid(self):
        txn = TransactionIn(
            transaction_id="TXN-001",
            customer_id="CUST-1",
            merchant_id="MERCH-1",
            amount=100.0,
            payment_method="UPI",
            device_id="DEV-1",
            ip_address="10.0.0.1",
        )
        assert txn.amount == 100.0
        assert txn.status == "SUCCESS"
        assert txn.payment_method == "UPI"

    def test_rejects_invalid_payment_method(self):
        with pytest.raises(ValidationError):
            TransactionIn(
                transaction_id="TXN-001",
                customer_id="CUST-1",
                merchant_id="MERCH-1",
                amount=100.0,
                payment_method="BITCOIN",
                device_id="DEV-1",
                ip_address="10.0.0.1",
            )

    def test_rejects_invalid_ip(self):
        with pytest.raises(ValidationError):
            TransactionIn(
                transaction_id="TXN-001",
                customer_id="CUST-1",
                merchant_id="MERCH-1",
                amount=100.0,
                payment_method="UPI",
                device_id="DEV-1",
                ip_address="not-an-ip",
            )

    def test_rejects_zero_amount(self):
        with pytest.raises(ValidationError):
            TransactionIn(
                transaction_id="TXN-001",
                customer_id="CUST-1",
                merchant_id="MERCH-1",
                amount=0.0,
                payment_method="UPI",
                device_id="DEV-1",
                ip_address="10.0.0.1",
            )

    def test_rejects_negative_amount(self):
        with pytest.raises(ValidationError):
            TransactionIn(
                transaction_id="TXN-001",
                customer_id="CUST-1",
                merchant_id="MERCH-1",
                amount=-100.0,
                payment_method="UPI",
                device_id="DEV-1",
                ip_address="10.0.0.1",
            )

    def test_all_payment_methods(self):
        for pm in ["UPI", "CARD", "NETBANKING", "COD", "WALLET"]:
            txn = TransactionIn(
                transaction_id=f"T-{pm}",
                customer_id="CUST1",
                merchant_id="MERCH1",
                amount=100.0,
                payment_method=pm,
                device_id="DEV1",
                ip_address="10.0.0.1",
            )
            assert txn.payment_method == pm


class TestFeatureExplanationOut:
    def test_valid(self):
        f = FeatureExplanationOut(
            feature="device_sharing_count",
            value=5.0,
            shap_impact=0.4,
            direction="increases_risk",
            human_readable="Device shared with 5 other accounts",
        )
        assert f.direction == "increases_risk"

    def test_direction_validation(self):
        # direction is just a str field — pydantic accepts any string
        f = FeatureExplanationOut(
            feature="x",
            value=1.0,
            shap_impact=0.1,
            direction="any_arbitrary_string",
            human_readable="x",
        )
        assert f.direction == "any_arbitrary_string"


class TestCounterfactualOut:
    def test_valid(self):
        cf = CounterfactualOut(
            target_decision="PASS",
            explanation="If amount was ₹500 less, decision would be PASS",
            caveat="Local explanation of the model.",
        )
        assert cf.target_decision == "PASS"


class TestTransactionOut:
    def test_minimal_valid(self):
        out = TransactionOut(
            transaction_id="TXN-001",
            customer_id="CUST-1",
            risk_score=0.85,
            risk_label="HIGH_RISK",
            decision="ESCALATE",
            confidence=0.91,
            confidence_mode="ML_MODEL",
            contamination_score=0.7,
            top_features=[],
            requires_human_review=True,
            audit_log_id=None,
            processed_at="2026-08-25T10:00:00",
        )
        assert out.risk_label == "HIGH_RISK"
        assert out.requires_human_review is True


class TestRingOut:
    def test_valid(self):
        ring = RingOut(
            ring_id="RING001",
            community_id=1,
            status="HIGH_RISK",
            risk_score=0.85,
            member_count=8,
            member_customer_ids=["C1", "C2"],
            device_sharing_ratio=0.875,
            ip_overlap_ratio=0.5,
            sub_threshold_ratio=0.7,
            human_review_status="PENDING",
            detected_at="2026-08-25T10:00:00",
        )
        assert ring.member_count == 8


class TestMetricsOut:
    def test_with_all_fields(self):
        m = MetricsOut(
            auc_roc=0.99, auc_pr=0.92, optimal_threshold=0.5,
            precision=0.84, recall=0.88, f1=0.86,
            ring_detection_rate=1.0, rings_detected=7, rings_total=7,
            net_savings_inr=704881, fp_cost_inr=0, fn_cost_inr=0,
            fraud_prevented_inr=0, bias_fpr_gap=0.013, n_drift_features=1,
            cv_auc_pr_mean=0.95, cv_auc_pr_std=0.04, ablation={},
        )
        assert m.auc_roc == 0.99

    def test_zero_state(self):
        m = MetricsOut(
            auc_roc=0.0, auc_pr=0.0, optimal_threshold=0.5,
            precision=0.0, recall=0.0, f1=0.0,
            ring_detection_rate=0.0, rings_detected=0, rings_total=0,
            net_savings_inr=0.0, fp_cost_inr=0.0, fn_cost_inr=0.0,
            fraud_prevented_inr=0.0, bias_fpr_gap=0.0, n_drift_features=0,
            cv_auc_pr_mean=0.0, cv_auc_pr_std=0.0, ablation={},
        )
        assert m.rings_total == 0


class TestHealthOut:
    def test_valid(self):
        h = HealthOut(
            status="ok",
            model_version="v0.1.0",
            graph_version="v0.1.0",
            timestamp="2026-08-25T10:00:00",
        )
        assert h.status == "ok"
        assert h.model_version == "v0.1.0"
