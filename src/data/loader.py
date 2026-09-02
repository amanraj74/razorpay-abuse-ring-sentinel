"""Load and persist transactions between formats (CSV / Parquet)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "transaction_id", "customer_id", "merchant_id", "amount", "timestamp",
    "payment_method", "status", "device_id", "ip_address", "phone_number",
    "email_domain", "billing_pincode", "bank_account_hash",
    "is_fraud", "ring_id", "ring_type",
]


def load_transactions(path: Path) -> pd.DataFrame:
    """Load transactions from CSV or Parquet and validate the schema."""
    if not path.exists():
        raise FileNotFoundError(f"Transactions file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        all_string_cols = ["transaction_id", "customer_id", "merchant_id", "device_id",
                           "phone_number", "email_domain", "billing_pincode",
                           "bank_account_hash", "ring_id", "ring_type",
                           "payment_method", "status", "ip_address"]
        header_df = pd.read_csv(path, nrows=0)
        string_cols = [c for c in all_string_cols if c in header_df.columns]
        df = pd.read_csv(path, dtype={col: str for col in string_cols})
    elif suffix in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def save_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Persist a DataFrame as Parquet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path