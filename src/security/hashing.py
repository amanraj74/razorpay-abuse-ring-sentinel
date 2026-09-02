"""PII hashing utilities.

Every PII field (email, phone, account_number) is hashed at ingestion
with a per-tenant salt before it touches a feature, model, or log line.

The SQLAlchemy event listener in src/db/__init__.py refuses to serialise
unhashed PII columns to JSON, so even a future endpoint added in haste
cannot leak plaintext.
"""

from __future__ import annotations

import hashlib


def hash_pii(value: str, salt: str) -> str:
    """SHA-256 hash of (salt + value). 16-byte truncated output."""
    if value is None:
        return ""
    return hashlib.sha256(f"{salt}:{value}".encode("utf-8")).hexdigest()[:16]


def mask_phone(phone: str) -> str:
    """Mask a 10-digit Indian phone number. Keeps the first 5 digits
    (carrier + circle prefix) for pattern detection while removing
    the subscriber number. Two phones sharing the first 5 digits are
    likely from the same recycled SIM batch."""
    digits = "".join(c for c in str(phone) if c.isdigit())
    return f"phone:{digits[:5]}XXXXX" if len(digits) >= 10 else f"phone:{digits}XXXXX"


def get_subnet(ip: str) -> str:
    """Convert an IPv4 address into its /24 subnet string."""
    parts = ip.split(".")
    return f"{parts[0]}.{parts[1]}.{parts[2]}.0/24" if len(parts) == 4 else str(ip)
