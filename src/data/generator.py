"""Synthetic data generator with 7 fraud ring types.

Plants 4 obvious rings (textbook fraud) and 3 adversarial rings
(stealth burst, polymorphic, account-age evasion) that defeat
single-signal detectors. Every random call is seeded so two
runs from the same commit produce byte-identical CSVs.
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker

from src.config import PROJECT_ROOT
from src.data.schema import (
    CustomerProfile,
    PaymentMethod,
    RingConfig,
    RingTier,
    RingType,
    Transaction,
    TransactionStatus,
)


SEED = 42


BURNER_DOMAINS = {
    "tempmail.xyz", "guerrillamail.com", "mailinator.com",
    "yopmail.com", "throwaway.email", "trashmail.com",
    "temp-mail.org", "getnada.com", "dispostable.com",
    "fakeinbox.com", "sharklasers.com", "maildrop.cc",
    "tempinbox.com", "mailcatch.com", "mintemail.com",
}

LEGITIMATE_DOMAINS = {
    "gmail.com", "yahoo.com", "outlook.com", "hotmail.com",
    "rediffmail.com", "protonmail.com", "icloud.com",
    "aol.com", "zoho.com",
}


RING_CONFIGS: dict[RingType, RingConfig] = {
    RingType.VELOCITY_RING: RingConfig(
        ring_type=RingType.VELOCITY_RING,
        tier=RingTier.OBVIOUS,
        accounts_min=6, accounts_max=10,
        shared_devices=2, shared_ip_subnet=True,
        amount_min=4500.0, amount_max=4999.0,
        txn_per_account_min=3, txn_per_account_max=6,
        phone_prefix="7000",
        email_domain="tempmail.xyz",
    ),
    RingType.MULE_CHAIN: RingConfig(
        ring_type=RingType.MULE_CHAIN,
        tier=RingTier.OBVIOUS,
        accounts_min=4, accounts_max=6,
        shared_devices=1,
        amount_min=1000.0, amount_max=3000.0,
        txn_per_account_min=3, txn_per_account_max=6,
    ),
    RingType.DISTRIBUTED_PROBE: RingConfig(
        ring_type=RingType.DISTRIBUTED_PROBE,
        tier=RingTier.OBVIOUS,
        accounts_min=3, accounts_max=5,
        shared_devices=1,
        amount_min=1.0, amount_max=500.0,
        txn_per_account_min=4, txn_per_account_max=10,
        time_window_minutes=60,
        unique_merchants_min=3, unique_merchants_max=6,
    ),
    RingType.COD_FRAUD_RING: RingConfig(
        ring_type=RingType.COD_FRAUD_RING,
        tier=RingTier.OBVIOUS,
        accounts_min=8, accounts_max=15,
        shared_ip_subnet=True,
        amount_min=2000.0, amount_max=8000.0,
        txn_per_account_min=1, txn_per_account_max=4,
        payment_method=PaymentMethod.COD,
        status_pattern="SUCCESS_THEN_REFUND",
    ),
    RingType.STEALTH_BURST: RingConfig(
        ring_type=RingType.STEALTH_BURST,
        tier=RingTier.ADVERSARIAL,
        accounts_min=3, accounts_max=5,
        shared_devices=1, shared_ip_subnet=False,
        amount_min=200.0, amount_max=900.0,
        txn_per_account_min=6, txn_per_account_max=12,
        burst_window_minutes=5,
        burst_fraction=0.10,
        legitimate_amount_min=100.0, legitimate_amount_max=4000.0,
    ),
    RingType.POLYMORPHIC_RING: RingConfig(
        ring_type=RingType.POLYMORPHIC_RING,
        tier=RingTier.ADVERSARIAL,
        accounts_min=4, accounts_max=6,
        shared_devices=0, shared_ip_subnet=False, shared_merchant=True,
        amount_min=800.0, amount_max=2200.0,
        txn_per_account_min=3, txn_per_account_max=5,
        post_refund_dispute_within_days=14,
    ),
    RingType.ACCOUNT_AGE_EVASION: RingConfig(
        ring_type=RingType.ACCOUNT_AGE_EVASION,
        tier=RingTier.ADVERSARIAL,
        accounts_min=3, accounts_max=5,
        shared_devices=1, shared_ip_subnet=True,
        amount_min=3000.0, amount_max=9000.0,
        warmup_days_min=30,
        warmup_txn_count_min=3, warmup_txn_count_max=8,
        fraud_txn_count_min=2, fraud_txn_count_max=4,
        legitimate_amount_min=500.0, legitimate_amount_max=3000.0,
    ),
}


def _seed_everything(seed: int) -> Faker:
    random.seed(seed)
    np.random.seed(seed)
    fake = Faker("en_IN")
    Faker.seed(seed)
    return fake


def _load_pincodes() -> list[dict]:
    path = PROJECT_ROOT / "data" / "seed" / "india_pincodes.json"
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    return data["pincodes"]


def _hash_account(iban: str) -> str:
    return hashlib.sha256(iban.encode("utf-8")).hexdigest()[:16]


def _pick_weighted(options: list[dict], key: str = "name", weight_key: str = "weight") -> str:
    names = [opt[key] for opt in options]
    weights = [opt[weight_key] for opt in options]
    return random.choices(names, weights=weights, k=1)[0]


def _build_legitimate_profile(customer_id: str, fake: Faker, pincodes: list[dict]) -> CustomerProfile:
    pincode_entry = random.choice(pincodes)
    payment = random.choice(list(PaymentMethod))
    return CustomerProfile(
        customer_id=customer_id,
        devices=[f"DEV-{fake.uuid4()[:8]}" for _ in range(random.randint(1, 3))],
        ip_pool=[fake.ipv4() for _ in range(random.randint(2, 5))],
        phone=fake.numerify("##########"),
        email_domain=random.choice(sorted(LEGITIMATE_DOMAINS)),
        preferred_payment=payment,
        avg_amount=float(np.random.lognormal(8.5, 1.2)),
        activity_hours=random.choice([(8, 22), (10, 23), (12, 24), (6, 20)]),
        pincode=pincode_entry["pincode"],
        bank_account_hash=_hash_account(fake.iban()),
        created_at=datetime.utcnow() - timedelta(days=random.randint(30, 1000)),
    )


def _build_ring_profiles(
    ring_id: str,
    cfg: RingConfig,
    n_accounts: int,
    pincodes: list[dict],
    fake: Faker,
    ring_index: int,
) -> list[CustomerProfile]:
    profiles: list[CustomerProfile] = []
    shared_device = (
        f"DEV-RING-{fake.uuid4()[:6]}" if cfg.shared_devices > 0 else None
    )
    shared_subnet_prefix = f"10.{ring_index}.{fake.random_int(10, 200)}" if cfg.shared_ip_subnet else None
    common_email_domain = cfg.email_domain or random.choice(sorted(BURNER_DOMAINS))
    common_phone_prefix = cfg.phone_prefix or "70"

    for i in range(n_accounts):
        phone_digits = fake.numerify("#########")
        devices = [shared_device] if shared_device else [f"DEV-{fake.uuid4()[:8]}"]
        if shared_subnet_prefix:
            ip_pool = [f"{shared_subnet_prefix}.{random.randint(10, 250)}"]
        else:
            ip_pool = [fake.ipv4() for _ in range(random.randint(1, 3))]
        pincode_entry = random.choice(pincodes)
        payment = cfg.payment_method or random.choice(list(PaymentMethod))
        profiles.append(
            CustomerProfile(
                customer_id=f"CUST-{ring_id}-{i:03d}",
                devices=devices,
                ip_pool=ip_pool,
                phone=f"{common_phone_prefix}{phone_digits}",
                email_domain=common_email_domain,
                preferred_payment=payment,
                avg_amount=random.uniform(cfg.amount_min, cfg.amount_max),
                activity_hours=(0, 24) if cfg.ring_type == RingType.STEALTH_BURST else (9, 23),
                pincode=pincode_entry["pincode"],
                bank_account_hash=_hash_account(fake.iban()),
                created_at=datetime.utcnow() - timedelta(days=random.randint(1, 7)),
                is_mule=True,
                ring_id=ring_id,
                ring_type=cfg.ring_type,
            )
        )
    return profiles


def _txn_row(
    profile: CustomerProfile,
    amount: float,
    ts: datetime,
    ring_id: str | None = None,
    merchant_id: str | None = None,
    status: TransactionStatus | None = None,
) -> dict:
    if status is None:
        status = TransactionStatus(_pick_weighted([
            {"name": "SUCCESS", "weight": 82},
            {"name": "FAILED", "weight": 10},
            {"name": "PENDING", "weight": 5},
            {"name": "REFUNDED", "weight": 3},
        ]))
    return {
        "transaction_id": f"TXN-{ts.strftime('%Y%m%d')}-{random.randint(100000, 999999)}",
        "customer_id": profile.customer_id,
        "merchant_id": merchant_id or f"MERCH-{random.randint(1, 100):03d}",
        "amount": round(amount, 2),
        "timestamp": ts,
        "payment_method": profile.preferred_payment.value,
        "status": status.value,
        "device_id": random.choice(profile.devices),
        "ip_address": random.choice(profile.ip_pool),
        "phone_number": profile.phone,
        "email_domain": profile.email_domain,
        "billing_pincode": profile.pincode,
        "bank_account_hash": profile.bank_account_hash,
        "is_fraud": profile.is_mule,
        "ring_id": ring_id or profile.ring_id,
        "ring_type": profile.ring_type.value if profile.ring_type else None,
    }


def _emit_ring_transactions(
    ring_id: str,
    cfg: RingConfig,
    profiles: list[CustomerProfile],
    start: datetime,
    end: datetime,
) -> list[dict]:
    rows: list[dict] = []
    total_days = (end - start).days

    if cfg.ring_type == RingType.STEALTH_BURST:
        warmup_count_per_profile = random.randint(3, 6)
        burst_count_per_profile = random.randint(2, 4)
        for profile in profiles:
            warmup_anchor = start + timedelta(days=random.randint(0, total_days - 5))
            for i in range(warmup_count_per_profile):
                t = warmup_anchor + timedelta(days=i, hours=random.randint(*profile.activity_hours))
                rows.append(_txn_row(
                    profile,
                    random.uniform(cfg.legitimate_amount_min, cfg.legitimate_amount_max),
                    t,
                    ring_id,
                ))

        burst_anchor = start + timedelta(days=random.randint(int(total_days * 0.6), total_days))
        burst_window = (
            burst_anchor,
            burst_anchor + timedelta(minutes=cfg.burst_window_minutes),
        )
        for profile in profiles:
            for _ in range(burst_count_per_profile):
                burst_seconds = random.randint(0, cfg.burst_window_minutes * 60)
                t = burst_window[0] + timedelta(seconds=burst_seconds)
                rows.append(_txn_row(
                    profile,
                    random.uniform(cfg.amount_min, cfg.amount_max),
                    t,
                    ring_id,
                ))

    elif cfg.ring_type == RingType.POLYMORPHIC_RING:
        target_merchant = f"MERCH-POLY-{ring_id[-4:]}"
        for profile in profiles:
            for _ in range(random.randint(cfg.txn_per_account_min, cfg.txn_per_account_max)):
                t = start + timedelta(
                    days=random.randint(0, total_days),
                    hours=random.randint(10, 22),
                    minutes=random.randint(0, 59),
                )
                rows.append(_txn_row(
                    profile,
                    random.uniform(cfg.amount_min, cfg.amount_max),
                    t,
                    ring_id,
                    merchant_id=target_merchant,
                ))

    elif cfg.ring_type == RingType.ACCOUNT_AGE_EVASION:
        for profile in profiles:
            warmup_offset = random.randint(0, 30)
            warmup_count = random.randint(cfg.warmup_txn_count_min, cfg.warmup_txn_count_max)
            for _ in range(warmup_count):
                t = start + timedelta(
                    days=warmup_offset + random.randint(0, 45),
                    hours=random.randint(*profile.activity_hours),
                )
                rows.append(_txn_row(
                    profile,
                    random.uniform(cfg.legitimate_amount_min, cfg.legitimate_amount_max),
                    t,
                    ring_id,
                ))
            for _ in range(random.randint(cfg.fraud_txn_count_min, cfg.fraud_txn_count_max)):
                t = start + timedelta(
                    days=random.randint(75, total_days),
                    hours=random.randint(0, 23),
                    minutes=random.randint(0, 59),
                )
                rows.append(_txn_row(
                    profile,
                    random.uniform(cfg.amount_min, cfg.amount_max),
                    t,
                    ring_id,
                ))

    elif cfg.ring_type == RingType.DISTRIBUTED_PROBE:
        for profile in profiles:
            n_unique_merchants = random.randint(cfg.unique_merchants_min, cfg.unique_merchants_max)
            target_merchants = [f"MERCH-PROBE-{i:03d}" for i in range(n_unique_merchants)]
            for _ in range(random.randint(cfg.txn_per_account_min, cfg.txn_per_account_max)):
                anchor_day = random.randint(0, total_days)
                anchor_hour = random.randint(0, 23)
                t = start + timedelta(days=anchor_day, hours=anchor_hour)
                if t > end:
                    continue
                rows.append(_txn_row(
                    profile,
                    random.uniform(cfg.amount_min, cfg.amount_max),
                    t,
                    ring_id,
                    merchant_id=random.choice(target_merchants),
                ))

    elif cfg.ring_type == RingType.MULE_CHAIN:
        for profile in profiles:
            for _ in range(random.randint(cfg.txn_per_account_min, cfg.txn_per_account_max)):
                t = start + timedelta(
                    days=random.randint(0, total_days),
                    hours=random.randint(0, 23),
                    minutes=random.randint(0, 59),
                )
                rows.append(_txn_row(
                    profile,
                    random.uniform(cfg.amount_min, cfg.amount_max),
                    t,
                    ring_id,
                ))

    else:
        for profile in profiles:
            for _ in range(random.randint(cfg.txn_per_account_min, cfg.txn_per_account_max)):
                t = start + timedelta(
                    days=random.randint(0, total_days),
                    hours=random.randint(0, 23),
                    minutes=random.randint(0, 59),
                )
                rows.append(_txn_row(profile, random.uniform(cfg.amount_min, cfg.amount_max), t, ring_id))

    return rows


def _emit_legitimate_transactions(
    profiles: list[CustomerProfile],
    start: datetime,
    end: datetime,
    target_count: int,
) -> list[dict]:
    rows: list[dict] = []
    total_days = (end - start).days
    txns_per_profile = max(1, target_count // len(profiles))
    for profile in profiles:
        for _ in range(txns_per_profile):
            t = start + timedelta(
                days=random.randint(0, total_days),
                hours=random.randint(*profile.activity_hours),
                minutes=random.randint(0, 59),
            )
            amount = max(50.0, np.random.lognormal(np.log(profile.avg_amount), 0.5))
            rows.append(_txn_row(profile, float(amount), t))
    return rows


def _emit_noise_fraud(
    profiles: list[CustomerProfile],
    start: datetime,
    end: datetime,
    count: int,
) -> list[dict]:
    """Random isolated fraud transactions from otherwise legitimate accounts.

    Models one-off bad transactions that aren't part of a coordinated ring.
    The model must still flag these based on behavioural features alone.
    """
    rows: list[dict] = []
    total_days = (end - start).days
    for _ in range(count):
        profile = random.choice(profiles)
        t = start + timedelta(
            days=random.randint(0, total_days),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
        )
        amount = random.choice([random.uniform(100, 800), random.uniform(4500, 4999), random.uniform(50, 200)])
        rows.append({
            "transaction_id": f"TXN-{t.strftime('%Y%m%d')}-{random.randint(100000, 999999)}",
            "customer_id": profile.customer_id,
            "merchant_id": f"MERCH-{random.randint(1, 100):03d}",
            "amount": round(amount, 2),
            "timestamp": t,
            "payment_method": profile.preferred_payment.value,
            "status": TransactionStatus.SUCCESS.value,
            "device_id": random.choice(profile.devices),
            "ip_address": random.choice(profile.ip_pool),
            "phone_number": profile.phone,
            "email_domain": profile.email_domain,
            "billing_pincode": profile.pincode,
            "bank_account_hash": profile.bank_account_hash,
            "is_fraud": True,
            "ring_id": None,
            "ring_type": "NOISE_FRAUD",
        })
    return rows


def generate_transactions(
    n_transactions: int = 15000,
    n_rings: int = 7,
    seed: int = SEED,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
) -> pd.DataFrame:
    """Generate a deterministic synthetic dataset with n_rings planted.

    Total row count is approximately n_transactions. Fraud rate is 2-4%
    (a planted-ring majority of fraud, plus a tiny amount of noise).
    """
    fake = _seed_everything(seed)
    pincodes = _load_pincodes()

    end = end_date or datetime(2024, 12, 31, 23, 59, 59)
    start = start_date or (end - timedelta(days=90))

    ring_types_pool = [
        RingType.VELOCITY_RING,
        RingType.MULE_CHAIN,
        RingType.DISTRIBUTED_PROBE,
        RingType.COD_FRAUD_RING,
        RingType.STEALTH_BURST,
        RingType.POLYMORPHIC_RING,
        RingType.ACCOUNT_AGE_EVASION,
    ]
    selected_ring_types = ring_types_pool[:n_rings]

    ring_rows: list[dict] = []
    ring_profiles_by_id: dict[str, list[CustomerProfile]] = {}

    for index, ring_type in enumerate(selected_ring_types, start=1):
        cfg = RING_CONFIGS[ring_type]
        ring_id = f"RING{index:03d}-{ring_type.value[:4]}"
        n_accounts = random.randint(cfg.accounts_min, cfg.accounts_max)
        ring_profiles = _build_ring_profiles(ring_id, cfg, n_accounts, pincodes, fake, index)
        ring_profiles_by_id[ring_id] = ring_profiles
        ring_rows.extend(_emit_ring_transactions(ring_id, cfg, ring_profiles, start, end))

    n_legit_target = max(1, n_transactions - len(ring_rows))
    n_legit_profiles = max(500, n_legit_target // 5)
    legit_profiles = [
        _build_legitimate_profile(f"CUST-{i:05d}", fake, pincodes)
        for i in range(n_legit_profiles)
    ]
    legit_rows = _emit_legitimate_transactions(legit_profiles, start, end, n_legit_target)

    noise_count = max(1, int(n_transactions * 0.012))
    noise_rows = _emit_noise_fraud(legit_profiles, start, end, noise_count)

    all_rows = ring_rows + legit_rows + noise_rows
    df = pd.DataFrame(all_rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def split_train_test(
    df: pd.DataFrame,
    test_days: int = 18,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based split: last N days go to the held-out test set.

    The function REJECTS random splits via an assertion. Use this
    function. Do not implement your own split.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    cutoff = df["timestamp"].max() - pd.Timedelta(days=test_days)

    train = df[df["timestamp"] < cutoff].copy()
    test = df[df["timestamp"] >= cutoff].copy()

    train_fraud_rate = train["is_fraud"].mean() if len(train) > 0 else 0.0
    test_fraud_rate = test["is_fraud"].mean() if len(test) > 0 else 0.0

    if not (0.015 <= train_fraud_rate <= 0.06):
        raise AssertionError(
            f"Train fraud rate {train_fraud_rate:.2%} outside expected [1.5%, 6%]. "
            "Re-seed and regenerate."
        )
    if not (0.015 <= test_fraud_rate <= 0.06):
        raise AssertionError(
            f"Test fraud rate {test_fraud_rate:.2%} outside expected [1.5%, 6%]. "
            "Re-seed and regenerate."
        )

    return train.reset_index(drop=True), test.reset_index(drop=True)


def write_transactions(df: pd.DataFrame, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "transactions.csv"
    df.to_csv(path, index=False)
    return path