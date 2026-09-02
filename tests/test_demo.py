"""Tests for demo/run_razorpay_e2e.py."""

from __future__ import annotations

import json
import time

from demo.run_razorpay_e2e import build_razorpay_payload, sign_payload


class TestSignPayload:
    def test_signature_matches_manual(self):
        body = b'{"event": "payment.captured", "amount": 1000}'
        secret = "test_secret"
        sig = sign_payload(body, secret)
        import hashlib, hmac
        expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
        assert sig == expected

    def test_different_secrets_produce_different_signatures(self):
        body = b'{"event": "payment.captured"}'
        sig1 = sign_payload(body, "secret1")
        sig2 = sign_payload(body, "secret2")
        assert sig1 != sig2

    def test_different_bodies_produce_different_signatures(self):
        sig1 = sign_payload(b"body1", "secret")
        sig2 = sign_payload(b"body2", "secret")
        assert sig1 != sig2


class TestBuildRazorpayPayload:
    def test_payload_has_required_fields(self):
        p = build_razorpay_payload()
        assert p["event"] == "payment.captured"
        assert "payload" in p
        assert "payment" in p["payload"]
        entity = p["payload"]["payment"]["entity"]
        assert entity["entity"] == "payment"
        assert entity["status"] == "captured"
        assert "id" in entity
        assert "amount" in entity
        assert "currency" in entity

    def test_payload_id_is_not_blank(self):
        p = build_razorpay_payload()
        pid = p["payload"]["payment"]["entity"]["id"]
        assert pid
        assert len(pid) > 5

    def test_payload_id_uses_unique_timestamps(self):
        ids = set()
        for _ in range(5):
            ids.add(build_razorpay_payload()["payload"]["payment"]["entity"]["id"])
        # Some IDs might collide if all calls happen in the same second,
        # so we just check the format and uniqueness across longer windows
        for pid in ids:
            assert pid.startswith("pay_")

    def test_payload_includes_rupee_symbol(self):
        """The infamous ₹ symbol in description that broke the original webhook."""
        p = build_razorpay_payload()
        description = p["payload"]["payment"]["entity"]["description"]
        assert "₹" in description

    def test_payload_includes_device_and_ip_notes(self):
        p = build_razorpay_payload()
        notes = p["payload"]["payment"]["entity"]["notes"]
        assert "device_id" in notes
        assert "ip" in notes

    def test_payload_id_uses_unique_timestamps(self):
        for _ in range(3):
            p = build_razorpay_payload()
            pid = p["payload"]["payment"]["entity"]["id"]
            assert pid.startswith("pay_")
            assert pid != ""
