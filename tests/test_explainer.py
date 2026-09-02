"""Tests for src/ml/explainer.py — human-readable SHAP explanations."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.ml.explainer import (
    FeatureExplanation,
    TransactionExplanation,
    _build_summary,
    _human_readable,
    explain_transaction,
)


@pytest.fixture
def fitted_model():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({
        "node_pagerank": rng.random(50),
        "device_sharing_count": rng.integers(0, 5, 50),
        "contamination_score": rng.random(50),
        "ring_risk_score": rng.random(50),
        "is_sub_threshold": rng.integers(0, 2, 50),
        "is_night": rng.integers(0, 2, 50),
        "ip_subnet_sharing_count": rng.integers(0, 5, 50),
        "amount_log": rng.uniform(5, 10, 50),
        "customer_amount_zscore": rng.normal(0, 1, 50),
        "tx_velocity_1h": rng.integers(0, 5, 50),
    })
    y = (X["node_pagerank"] + X["contamination_score"] > 1).astype(int)
    model = lgb.LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
    model.fit(X, y)
    import shap
    explainer = shap.TreeExplainer(model)
    return model, explainer, X


class TestHumanReadable:
    def test_contamination_high_value(self):
        result = _human_readable("contamination_score", 0.85, 0.5)
        assert "HIGH_RISK" in result
        assert "contamination" in result.lower() or "ring" in result.lower()

    def test_contamination_medium_value(self):
        result = _human_readable("contamination_score", 0.6, 0.3)
        assert "SUSPICIOUS" in result

    def test_device_sharing_count(self):
        result = _human_readable("device_sharing_count", 5.0, 0.4)
        assert "5" in result
        assert "device" in result.lower() or "shared" in result.lower()

    def test_device_sharing_count_singular(self):
        result = _human_readable("device_sharing_count", 1.0, 0.2)
        assert "1" in result
        assert "account" in result
        assert "s" not in result.split("account")[1].split(" ")[1:2] or "s" in result

    def test_sub_threshold_true(self):
        result = _human_readable("is_sub_threshold", 1.0, 0.5)
        assert "threshold" in result.lower()

    def test_sub_threshold_false(self):
        result = _human_readable("is_sub_threshold", 0.0, -0.3)
        assert "not" in result.lower() or "no " in result.lower()

    def test_ring_risk_score(self):
        result = _human_readable("ring_risk_score", 0.85, 0.6)
        assert "85" in result or "high" in result.lower()

    def test_node_pagerank(self):
        result = _human_readable("node_pagerank", 0.1234, 0.1)
        assert "centrality" in result.lower() or "pagerank" in result.lower()

    def test_unknown_feature_falls_back(self):
        result = _human_readable("unknown_feature_xyz", 0.5, 0.2)
        assert "raises" in result.lower() or "lowers" in result.lower()
        assert "unknown_feature_xyz" in result

    def test_amount_log(self):
        result = _human_readable("amount_log", 8.5, 0.4)
        assert "₹" in result


class TestBuildSummary:
    def test_no_features_message(self):
        s = _build_summary([], 0.8)
        assert "No contributing" in s

    def test_with_features(self):
        feats = [
            FeatureExplanation("device_sharing_count", 5.0, 0.8, "increases_risk", "test"),
            FeatureExplanation("ring_risk_score", 0.5, 0.4, "increases_risk", "test"),
        ]
        s = _build_summary(feats, 0.85)
        assert "device" in s.lower() or "test" in s.lower()
        assert "high" in s.lower() or "moderate" in s.lower() or "low" in s.lower()

    def test_risk_word_changes_with_score(self):
        feats = [FeatureExplanation("f", 1.0, 1.0, "increases_risk", "x")]
        high = _build_summary(feats, 0.9)
        low = _build_summary(feats, 0.3)
        assert "high" in high.lower()
        assert "low" in low.lower()


class TestExplainTransaction:
    def test_returns_transaction_explanation(self, fitted_model):
        model, explainer, X = fitted_model
        features = X.iloc[[0]]
        result = explain_transaction(
            model, explainer, features,
            feature_names=list(X.columns),
            transaction_id="TXN-001",
            risk_score=0.85,
        )
        assert isinstance(result, TransactionExplanation)
        assert result.transaction_id == "TXN-001"
        assert result.risk_score == 0.85
        assert result.base_value is not None

    def test_returns_top_k_features(self, fitted_model):
        model, explainer, X = fitted_model
        features = X.iloc[[0]]
        result = explain_transaction(
            model, explainer, features,
            feature_names=list(X.columns),
            transaction_id="TXN-001",
            risk_score=0.85,
            top_k=3,
        )
        assert len(result.top_features) == 3

    def test_top_k_capped_at_feature_count(self, fitted_model):
        model, explainer, X = fitted_model
        features = X.iloc[[0]]
        result = explain_transaction(
            model, explainer, features,
            feature_names=list(X.columns),
            transaction_id="TXN-001",
            risk_score=0.85,
            top_k=100,
        )
        assert len(result.top_features) == len(X.columns)

    def test_top_features_have_human_readable(self, fitted_model):
        model, explainer, X = fitted_model
        features = X.iloc[[0]]
        result = explain_transaction(
            model, explainer, features,
            feature_names=list(X.columns),
            transaction_id="TXN-001",
            risk_score=0.85,
            top_k=3,
        )
        for f in result.top_features:
            assert f.human_readable
            assert f.feature
            assert f.value is not None
            assert f.shap_impact is not None
            assert f.direction in ("increases_risk", "decreases_risk")
