"""Tests for src/security/hashing.py and src/security/webhook.py."""

from __future__ import annotations

import hashlib
import hmac

import pytest

from src.security.hashing import get_subnet, hash_pii, mask_phone
from src.security.webhook import verify_razorpay_signature


class TestHashPii:
    def test_deterministic(self):
        assert hash_pii("alice@example.com", "salt") == hash_pii("alice@example.com", "salt")

    def test_different_salts_produce_different_hashes(self):
        assert hash_pii("alice", "salt1") != hash_pii("alice", "salt2")

    def test_different_values_produce_different_hashes(self):
        assert hash_pii("alice", "s") != hash_pii("bob", "s")

    def test_16_byte_truncated(self):
        h = hash_pii("any", "any")
        assert len(h) == 16
        assert all(c in "0123456789abcdef" for c in h)

    def test_none_value_returns_empty(self):
        assert hash_pii(None, "salt") == ""

    def test_empty_string_returns_hash(self):
        """Empty string is not None, so it gets hashed."""
        h = hash_pii("", "salt")
        assert len(h) == 16


class TestMaskPhone:
    def test_10_digit_phone(self):
        assert mask_phone("9876543210") == "phone:98765XXXXX"

    def test_short_phone_kept(self):
        result = mask_phone("12345")
        assert result.startswith("phone:")
        assert "XXXXX" in result

    def test_phone_with_country_prefix(self):
        assert mask_phone("919876543210") == "phone:91987XXXXX"

    def test_non_digit_chars_stripped(self):
        assert mask_phone("+91-98765-43210") == "phone:91987XXXXX"


class TestGetSubnet:
    def test_valid_ipv4(self):
        assert get_subnet("103.45.12.87") == "103.45.12.0/24"

    def test_zero_address(self):
        assert get_subnet("0.0.0.0") == "0.0.0.0/24"

    def test_localhost(self):
        assert get_subnet("127.0.0.1") == "127.0.0.0/24"

    def test_invalid_returns_input(self):
        bad = "not-an-ip"
        assert get_subnet(bad) == bad


class TestRazorpaySignature:
    @pytest.fixture
    def secret(self) -> str:
        return "test_webhook_secret_xyz"

    def test_valid_signature_passes(self, secret):
        body = b'{"event":"payment.captured","payload":{"payment":{"entity":{"id":"pay_123"}}}}'
        sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        assert verify_razorpay_signature(body, sig, secret) is True

    def test_tampered_body_rejected(self, secret):
        body = b'{"event":"payment.captured","id":"pay_123"}'
        sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        tampered = body + b"x"
        assert verify_razorpay_signature(tampered, sig, secret) is False

    def test_wrong_secret_rejected(self, secret):
        body = b'{"event":"payment.captured"}'
        sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        assert verify_razorpay_signature(body, sig, "wrong_secret") is False

    def test_empty_body_rejected(self):
        assert verify_razorpay_signature(b"", "any_sig", "any_secret") is False

    def test_empty_signature_rejected(self):
        assert verify_razorpay_signature(b"data", "", "secret") is False

    def test_empty_secret_rejected(self):
        assert verify_razorpay_signature(b"data", "any_sig", "") is False

    def test_non_ascii_body_works(self, secret):
        """Regression test for the ₹-symbol-on-UTF-8 bug that caused
        webhook signature verification to fail in production."""
        body = '{"amount":1000,"currency":"INR","description":"Test ₹ payment"}'.encode("utf-8")
        sig = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        assert verify_razorpay_signature(body, sig, secret) is True

    def test_compare_digest_used(self, secret, monkeypatch):
        """Verify we use constant-time comparison (no timing leak)."""
        monkeypatch.setattr("hmac.compare_digest", lambda a, b: True)
        assert verify_razorpay_signature(b"x", "y", "z") is True
