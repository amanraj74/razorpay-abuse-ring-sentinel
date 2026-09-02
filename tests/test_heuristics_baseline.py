"""Tests for src/ml/heuristics_baseline.py — the rules-only ablation baseline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml.heuristics_baseline import (
    evaluate_rules_only,
    score_dataframe_with_rules,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "transaction_id": "T1",
            "amount": 4999.0,
            "timestamp": pd.Timestamp("2024-12-01T03:00:00"),
            "payment_method": "UPI",
            "device_id": "D1",
            "ip_address": "103.45.12.87",
            "email_domain": "gmail.com",
            "is_fraud": 1,
        },
        {
            "transaction_id": "T2",
            "amount": 200.0,
            "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
            "payment_method": "COD",
            "device_id": "D2",
            "ip_address": "10.0.0.5",
            "email_domain": "tempmail.xyz",
            "is_fraud": 1,
        },
        {
            "transaction_id": "T3",
            "amount": 750.0,
            "timestamp": pd.Timestamp("2024-12-01T14:00:00"),
            "payment_method": "UPI",
            "device_id": "D3",
            "ip_address": "192.168.1.1",
            "email_domain": "gmail.com",
            "is_fraud": 0,
        },
        {
            "transaction_id": "T4",
            "amount": 5000.0,
            "timestamp": pd.Timestamp("2024-12-01T10:00:00"),
            "payment_method": "UPI",
            "device_id": "D4",
            "ip_address": "10.0.0.10",
            "email_domain": "outlook.com",
            "is_fraud": 0,
        },
        {
            "transaction_id": "T5",
            "amount": 4500.0,
            "timestamp": pd.Timestamp("2024-12-01T23:30:00"),
            "payment_method": "UPI",
            "device_id": "D5",
            "ip_address": "10.0.0.20",
            "email_domain": "gmail.com",
            "is_fraud": 1,
        },
    ])


class TestRulesOnlyPredict:
    def test_known_bad_ip_subnet(self):
        score, triggered = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 100.0, "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
                "payment_method": "UPI", "device_id": "D",
                "ip_address": "103.45.12.99", "email_domain": "gmail.com",
            }]),
            {"D": 0},
        )
        assert "bad_ip_subnet" in triggered[0]
        assert score[0] >= 0.8

    def test_burner_email(self):
        score, triggered = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 100.0, "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
                "payment_method": "UPI", "device_id": "D",
                "ip_address": "10.0.0.5", "email_domain": "tempmail.xyz",
            }]),
            {"D": 0},
        )
        assert "burner_email_domain" in triggered[0]

    def test_sub_threshold_amount(self):
        score, triggered = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 4999.0, "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
                "payment_method": "UPI", "device_id": "D",
                "ip_address": "10.0.0.5", "email_domain": "gmail.com",
            }]),
            {"D": 0},
        )
        assert "sub_threshold_amount" in triggered[0]

    def test_round_amount(self):
        score, triggered = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 3000.0, "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
                "payment_method": "UPI", "device_id": "D",
                "ip_address": "10.0.0.5", "email_domain": "gmail.com",
            }]),
            {"D": 0},
        )
        assert "round_amount" in triggered[0]

    def test_high_device_velocity(self):
        score, triggered = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 100.0, "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
                "payment_method": "UPI", "device_id": "D",
                "ip_address": "10.0.0.5", "email_domain": "gmail.com",
            }]),
            {"D": 10},
        )
        assert "high_device_velocity_1h" in triggered[0]

    def test_night_cod_high_amount(self):
        score, triggered = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 6000.0, "timestamp": pd.Timestamp("2024-12-01T03:00:00"),
                "payment_method": "COD", "device_id": "D",
                "ip_address": "10.0.0.5", "email_domain": "gmail.com",
            }]),
            {"D": 0},
        )
        assert "night_cod_high_amount" in triggered[0]

    def test_clean_transaction_scores_zero(self):
        score, triggered = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 50.0, "timestamp": pd.Timestamp("2024-12-01T14:00:00"),
                "payment_method": "UPI", "device_id": "D",
                "ip_address": "192.168.1.1", "email_domain": "gmail.com",
            }]),
            {"D": 0},
        )
        assert score[0] == 0.0
        assert triggered[0] == []

    def test_score_capped_at_one(self):
        score, _ = score_dataframe_with_rules(
            pd.DataFrame([{
                "amount": 4999.0, "timestamp": pd.Timestamp("2024-12-01T03:00:00"),
                "payment_method": "COD", "device_id": "D",
                "ip_address": "103.45.12.99", "email_domain": "tempmail.xyz",
            }]),
            {"D": 10},
        )
        assert score[0] <= 1.0


class TestEvaluateRulesOnly:
    def test_returns_all_metrics(self, sample_df):
        y_true = sample_df["is_fraud"].to_numpy()
        result = evaluate_rules_only(sample_df, y_true, device_velocity_lookup={})
        assert "auc_roc" in result
        assert "auc_pr" in result
        assert "precision" in result
        assert "recall" in result
        assert "f1" in result
        assert "fpr" in result

    def test_detects_sub_threshold_fraud(self, sample_df):
        y_true = sample_df["is_fraud"].to_numpy()
        result = evaluate_rules_only(sample_df, y_true, device_velocity_lookup={})
        assert result["precision"] > 0
        assert result["recall"] > 0

    def test_invalid_scores_handled(self):
        df = pd.DataFrame([{
            "amount": 100.0, "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
            "payment_method": "UPI", "device_id": "D",
            "ip_address": "10.0.0.5", "email_domain": "gmail.com",
            "is_fraud": 1,
        }])
        y_true = np.array([1])
        result = evaluate_rules_only(df, y_true, device_velocity_lookup={})
        assert "f1" in result

    def test_returns_float_metrics(self):
        df = pd.DataFrame([{
            "amount": 100.0, "timestamp": pd.Timestamp("2024-12-01T12:00:00"),
            "payment_method": "UPI", "device_id": "D",
            "ip_address": "10.0.0.5", "email_domain": "gmail.com",
            "is_fraud": 1,
        }])
        y_true = np.array([1])
        result = evaluate_rules_only(df, y_true, device_velocity_lookup={})
        for k, v in result.items():
            assert isinstance(v, float)
