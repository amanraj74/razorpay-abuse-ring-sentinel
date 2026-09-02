"""Razorpay webhook signature verification.

The signature is HMAC-SHA256 of the raw request body using the webhook
secret. The body must be read as raw bytes (never re-encoded) — a previous
bug had the signature failing on bodies containing the ₹ symbol, which is
not valid UTF-8 in every representation.
"""

from __future__ import annotations

import hashlib
import hmac


def verify_razorpay_signature(body: bytes, signature: str, secret: str) -> bool:
    """Verify Razorpay webhook signature.

    Razorpay sends `X-Razorpay-Signature` header which is the
    HMAC-SHA256 of the raw request body using the webhook secret.

    Args:
        body: Raw request body bytes. Must NOT be re-encoded.
        signature: Value of `X-Razorpay-Signature` header.
        secret: Webhook secret configured in Razorpay dashboard.

    Returns:
        True if signature is valid, False otherwise.
    """
    if not body or not signature or not secret:
        return False
    expected = hmac.new(
        secret.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected, signature)
