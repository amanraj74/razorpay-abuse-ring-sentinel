"""Tests for src/data/loader.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import REQUIRED_COLUMNS, load_transactions, save_parquet


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    p = tmp_path / "test_transactions.csv"
    df = pd.DataFrame({
        "transaction_id": ["TXN-1", "TXN-2"],
        "customer_id": ["CUST-1", "CUST-2"],
        "merchant_id": ["MERCH-1", "MERCH-2"],
        "amount": [100.0, 200.0],
        "timestamp": ["2024-01-01T00:00:00", "2024-01-02T00:00:00"],
        "payment_method": ["UPI", "CARD"],
        "status": ["SUCCESS", "FAILED"],
        "device_id": ["DEV-1", "DEV-2"],
        "ip_address": ["10.0.0.1", "10.0.0.2"],
        "phone_number": ["9876543210", "9876543211"],
        "email_domain": ["gmail.com", "yahoo.com"],
        "billing_pincode": ["110001", "110002"],
        "bank_account_hash": ["abc", "def"],
        "is_fraud": [0, 1],
        "ring_id": [None, "RING001-VELO"],
        "ring_type": [None, "VELOCITY_RING"],
    })
    df.to_csv(p, index=False)
    return p


@pytest.fixture
def sample_parquet(tmp_path: Path) -> Path:
    p = tmp_path / "test_transactions.parquet"
    pd.DataFrame({
        "transaction_id": ["T1"],
        "customer_id": ["C1"],
        "merchant_id": ["M1"],
        "amount": [50.0],
        "timestamp": [pd.Timestamp("2024-01-01")],
        "payment_method": ["UPI"],
        "status": ["SUCCESS"],
        "device_id": ["D1"],
        "ip_address": ["1.1.1.1"],
        "phone_number": ["9876543210"],
        "email_domain": ["gmail.com"],
        "billing_pincode": ["110001"],
        "bank_account_hash": ["h"],
        "is_fraud": [0],
        "ring_id": [None],
        "ring_type": [None],
    }).to_parquet(p)
    return p


class TestLoadTransactions:
    def test_load_csv(self, sample_csv):
        df = load_transactions(sample_csv)
        assert len(df) == 2
        assert "transaction_id" in df.columns
        assert df["amount"].tolist() == [100.0, 200.0]

    def test_load_parquet(self, sample_parquet):
        df = load_transactions(sample_parquet)
        assert len(df) == 1
        assert df.iloc[0]["customer_id"] == "C1"

    def test_timestamp_parsed_as_datetime(self, sample_csv):
        df = load_transactions(sample_csv)
        assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])

    def test_string_columns_preserved(self, sample_csv):
        df = load_transactions(sample_csv)
        for col in ["transaction_id", "customer_id", "phone_number"]:
            assert df[col].dtype == object

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_transactions(tmp_path / "does_not_exist.csv")

    def test_unsupported_format_raises(self, tmp_path):
        p = tmp_path / "weird.txt"
        p.write_text("hello")
        with pytest.raises(ValueError, match="Unsupported"):
            load_transactions(p)

    def test_missing_columns_raises(self, tmp_path):
        bad = tmp_path / "bad.csv"
        pd.DataFrame({"foo": [1], "bar": [2]}).to_csv(bad, index=False)
        with pytest.raises(ValueError, match="Missing required columns"):
            load_transactions(bad)

    def test_required_columns_includes_essentials(self):
        essentials = [
            "transaction_id", "customer_id", "amount", "timestamp",
            "is_fraud", "ring_id",
        ]
        for e in essentials:
            assert e in REQUIRED_COLUMNS


class TestSaveParquet:
    def test_save_and_reload(self, tmp_path):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        path = tmp_path / "out.parquet"
        result = save_parquet(df, path)
        assert result == path
        assert path.exists()
        reloaded = pd.read_parquet(path)
        assert reloaded.equals(df)
