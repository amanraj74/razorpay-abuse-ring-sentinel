"""Pydantic data schemas for the synthetic transaction generator."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class RingTier(str, Enum):
    OBVIOUS = "obvious"
    ADVERSARIAL = "adversarial"


class RingType(str, Enum):
    VELOCITY_RING = "VELOCITY_RING"
    MULE_CHAIN = "MULE_CHAIN"
    DISTRIBUTED_PROBE = "DISTRIBUTED_PROBE"
    COD_FRAUD_RING = "COD_FRAUD_RING"
    STEALTH_BURST = "STEALTH_BURST"
    POLYMORPHIC_RING = "POLYMORPHIC_RING"
    ACCOUNT_AGE_EVASION = "ACCOUNT_AGE_EVASION"
    NOISE_FRAUD = "NOISE_FRAUD"


class PaymentMethod(str, Enum):
    UPI = "UPI"
    CARD = "CARD"
    NETBANKING = "NETBANKING"
    COD = "COD"
    WALLET = "WALLET"


class TransactionStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    PENDING = "PENDING"
    REFUNDED = "REFUNDED"


class CustomerProfile(BaseModel):
    """Stable per-customer behavioural fingerprint."""

    model_config = ConfigDict(frozen=False)

    customer_id: str
    devices: list[str] = Field(default_factory=list)
    ip_pool: list[str] = Field(default_factory=list)
    phone: str
    email_domain: str
    preferred_payment: PaymentMethod = PaymentMethod.UPI
    avg_amount: float = 1500.0
    activity_hours: tuple[int, int] = (9, 22)
    pincode: str
    bank_account_hash: str
    created_at: datetime
    is_mule: bool = False
    ring_id: Optional[str] = None
    ring_type: Optional[RingType] = None


class Transaction(BaseModel):
    """A single synthetic payment transaction with full entity metadata."""

    model_config = ConfigDict(frozen=False)

    transaction_id: str
    customer_id: str
    merchant_id: str
    amount: float = Field(gt=0)
    timestamp: datetime
    payment_method: PaymentMethod
    status: TransactionStatus
    device_id: str
    ip_address: str
    phone_number: str
    email_domain: str
    billing_pincode: str
    bank_account_hash: str
    is_fraud: bool = False
    ring_id: Optional[str] = None
    ring_type: Optional[RingType] = None


class RingConfig(BaseModel):
    """Behavioural signature of a single planted fraud ring type."""

    model_config = ConfigDict(frozen=False)

    ring_type: RingType
    tier: RingTier
    accounts_min: int
    accounts_max: int
    shared_devices: int = 0
    shared_ip_subnet: bool = False
    shared_merchant: bool = False
    amount_min: float
    amount_max: float
    txn_per_account_min: int = 0
    txn_per_account_max: int = 0
    payment_method: Optional[PaymentMethod] = None
    burst_window_minutes: int = 0
    burst_fraction: float = 0.0
    legitimate_amount_min: float = 0.0
    legitimate_amount_max: float = 0.0
    warmup_days_min: int = 0
    warmup_txn_count_min: int = 0
    warmup_txn_count_max: int = 0
    fraud_txn_count_min: int = 0
    fraud_txn_count_max: int = 0
    time_window_minutes: int = 0
    unique_merchants_min: int = 0
    unique_merchants_max: int = 0
    post_refund_dispute_within_days: int = 0
    status_pattern: Optional[str] = None
    phone_prefix: Optional[str] = None
    email_domain: Optional[str] = None