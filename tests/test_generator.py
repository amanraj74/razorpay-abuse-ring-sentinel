"""Tests for the synthetic data generator."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generator import (
    RING_CONFIGS,
    generate_transactions,
    split_train_test,
)
from src.data.schema import RingTier, RingType


def test_generate_transactions_returns_dataframe() -> None:
    df = generate_transactions(n_transactions=500, n_rings=7, seed=42)
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_fraud_rate_within_bounds() -> None:
    df = generate_transactions(n_transactions=10000, n_rings=7, seed=42)
    fraud_rate = df["is_fraud"].mean()
    assert 0.015 <= fraud_rate <= 0.06, (
        f"Fraud rate {fraud_rate:.2%} outside [1.5%, 6%] band"
    )


def test_byte_identical_reproducibility() -> None:
    df1 = generate_transactions(n_transactions=2000, n_rings=7, seed=42)
    df2 = generate_transactions(n_transactions=2000, n_rings=7, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_all_seven_ring_types_present() -> None:
    df = generate_transactions(n_transactions=15000, n_rings=7, seed=42)
    present_types = set(df[df["ring_type"].notna()]["ring_type"].unique())
    expected = {rt.value for rt in RingType if rt != RingType.NOISE_FRAUD}
    assert expected.issubset(present_types), (
        f"Missing ring types: {expected - present_types}"
    )


def test_three_adversarial_rings_present() -> None:
    df = generate_transactions(n_transactions=15000, n_rings=7, seed=42)
    adversarial_types = {
        RingType.STEALTH_BURST.value,
        RingType.POLYMORPHIC_RING.value,
        RingType.ACCOUNT_AGE_EVASION.value,
    }
    present = set(df[df["ring_type"].notna()]["ring_type"].unique())
    assert adversarial_types.issubset(present), (
        f"Missing adversarial ring types: {adversarial_types - present}"
    )


def test_ring_configs_have_tier_classification() -> None:
    adversarial_count = sum(
        1 for cfg in RING_CONFIGS.values() if cfg.tier == RingTier.ADVERSARIAL
    )
    obvious_count = sum(
        1 for cfg in RING_CONFIGS.values() if cfg.tier == RingTier.OBVIOUS
    )
    assert adversarial_count == 3
    assert obvious_count == 4


def test_split_is_time_based() -> None:
    df = generate_transactions(n_transactions=15000, n_rings=7, seed=42)
    train, test = split_train_test(df, test_days=18)
    assert train["timestamp"].max() <= test["timestamp"].min()
    delta_days = (test["timestamp"].min() - train["timestamp"].max()).days
    assert delta_days <= 1


def test_split_fraud_rate_within_bounds() -> None:
    df = generate_transactions(n_transactions=15000, n_rings=7, seed=42)
    train, test = split_train_test(df, test_days=18)
    assert 0.015 <= train["is_fraud"].mean() <= 0.06
    assert 0.015 <= test["is_fraud"].mean() <= 0.06


def test_split_no_train_test_overlap() -> None:
    df = generate_transactions(n_transactions=15000, n_rings=7, seed=42)
    train, test = split_train_test(df, test_days=18)
    train_ids = set(train["transaction_id"])
    test_ids = set(test["transaction_id"])
    assert train_ids.isdisjoint(test_ids)


def test_polymorphic_ring_has_no_shared_device() -> None:
    df = generate_transactions(n_transactions=15000, n_rings=7, seed=42)
    poly = df[df["ring_type"] == RingType.POLYMORPHIC_RING.value]
    if poly.empty:
        pytest.skip("Polymorphic ring not present in this seed")

    ring_groups = poly.groupby("ring_id")
    for ring_id, group in ring_groups:
        device_counts = group.groupby("device_id")["customer_id"].nunique()
        max_customers_per_device = device_counts.max()
        assert max_customers_per_device <= 1, (
            f"Polymorphic ring {ring_id} unexpectedly shares a device"
        )


def test_required_columns_present() -> None:
    df = generate_transactions(n_transactions=500, n_rings=7, seed=42)
    required = {
        "transaction_id", "customer_id", "merchant_id", "amount", "timestamp",
        "payment_method", "status", "device_id", "ip_address", "phone_number",
        "email_domain", "billing_pincode", "bank_account_hash",
        "is_fraud", "ring_id", "ring_type",
    }
    assert required.issubset(set(df.columns))


def test_amounts_are_positive() -> None:
    df = generate_transactions(n_transactions=2000, n_rings=7, seed=42)
    assert (df["amount"] > 0).all()


def test_phone_numbers_are_10_digits() -> None:
    df = generate_transactions(n_transactions=2000, n_rings=7, seed=42)
    for phone in df["phone_number"].head(100):
        digits = "".join(c for c in phone if c.isdigit())
        assert len(digits) >= 10