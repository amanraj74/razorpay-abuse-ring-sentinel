"""Shared pytest fixtures."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.data.generator import SEED, generate_transactions, split_train_test


@pytest.fixture(scope="session")
def seed() -> int:
    return SEED


@pytest.fixture
def small_dataset() -> pd.DataFrame:
    return generate_transactions(n_transactions=15000, n_rings=7, seed=SEED)


@pytest.fixture
def train_test_split(small_dataset: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return split_train_test(small_dataset, test_days=18)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


@pytest.fixture
def base_timestamp() -> datetime:
    return datetime(2024, 9, 1, 0, 0, 0)


@pytest.fixture
def sample_transactions(base_timestamp: datetime) -> pd.DataFrame:
    rows = []
    for i in range(50):
        rows.append({
            "transaction_id": f"TXN-{i:04d}",
            "customer_id": f"CUST-{i % 5:03d}",
            "merchant_id": f"MERCH-{i % 10:03d}",
            "amount": float(100 + i * 50),
            "timestamp": base_timestamp + timedelta(hours=i),
            "payment_method": "UPI",
            "status": "SUCCESS",
            "device_id": f"DEV-{i % 3:03d}",
            "ip_address": f"10.0.{i % 4}.{i % 5}",
            "phone_number": f"98765{i:05d}",
            "email_domain": "gmail.com",
            "billing_pincode": "110001",
            "bank_account_hash": f"HASH-{i:04d}",
            "is_fraud": i < 10,
            "ring_id": "RING001" if i < 10 else None,
            "ring_type": "MULE_CHAIN" if i < 10 else None,
        })
    return pd.DataFrame(rows)