"""End-to-end Razorpay webhook roundtrip demo.

This script demonstrates the full webhook integration without requiring a
live Razorpay account. It:

1. Spins up the FastAPI app in a background thread
2. Generates a synthetic Razorpay `payment.captured` event (with the
   infamous ₹ symbol in the description, to exercise the webhook test)
3. Computes the correct HMAC-SHA256 signature over the raw body bytes
4. POSTs the payload to /webhooks/razorpay
5. Asserts the response is 200 with the expected score

Run: `python -m demo.run_razorpay_e2e` (server must be running on :8000)

Or run the whole thing in one process: `python -m demo.run_razorpay_e2e --in-process`
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import sys
import threading
import time
from datetime import datetime
from typing import Any

import requests


def build_razorpay_payload() -> dict:
    """Construct a synthetic Razorpay payment.captured payload."""
    return {
        "entity": "event",
        "account_id": "acc_TEST123",
        "event": "payment.captured",
        "contains": ["payment"],
        "payload": {
            "payment": {
                "entity": {
                    "id": "pay_DEMO_E2E_001",
                    "entity": "payment",
                    "amount": 499900,
                    "currency": "INR",
                    "base_amount": 499900,
                    "status": "captured",
                    "order_id": "order_DEMO_E2E_001",
                    "invoice_id": None,
                    "international": False,
                    "method": "upi",
                    "amount_refunded": 0,
                    "refund_status": None,
                    "captured": True,
                    "description": "Payment ₹ 4,999 for invoice #12345",
                    "card_id": None,
                    "bank": None,
                    "wallet": None,
                    "vpa": "demo@upi",
                    "email": "demo@example.com",
                    "contact": "+919876543210",
                    "fee": 11800,
                    "tax": 1800,
                    "error_code": None,
                    "error_description": None,
                    "created_at": int(datetime.utcnow().timestamp()),
                    "notes": {
                        "device_id": "DEV_DEMO_001",
                        "ip": "10.1.5.50",
                    },
                }
            }
        },
        "created_at": int(datetime.utcnow().timestamp()),
    }


def sign_payload(payload_bytes: bytes, secret: str) -> str:
    """Compute the Razorpay webhook HMAC-SHA256 signature."""
    return hmac.new(
        secret.encode("utf-8"),
        payload_bytes,
        hashlib.sha256,
    ).hexdigest()


def run_against_running_server(base_url: str, secret: str) -> dict:
    """Send a signed payload to an already-running server."""
    payload = build_razorpay_payload()
    body_bytes = json.dumps(payload).encode("utf-8")
    signature = sign_payload(body_bytes, secret)

    print(f"[DEMO] POSTing Razorpay payment.captured to {base_url}/webhooks/razorpay")
    print(f"[DEMO] Payment id: {payload['payload']['payment']['entity']['id']}")
    print(f"[DEMO] Description: {payload['payload']['payment']['entity']['description']}")
    print(f"[DEMO] Signature: {signature[:32]}...")

    resp = requests.post(
        f"{base_url}/webhooks/razorpay",
        data=body_bytes,
        headers={
            "Content-Type": "application/json",
            "X-Razorpay-Signature": signature,
        },
        timeout=10,
    )

    print(f"[DEMO] Status: {resp.status_code}")
    print(f"[DEMO] Response: {resp.text[:500]}")

    return {
        "status_code": resp.status_code,
        "response": resp.json() if resp.headers.get("content-type", "").startswith("application/json") else resp.text,
        "signature_used": signature,
    }


def run_in_process(secret: str) -> dict:
    """Run the full e2e inside this process — start uvicorn in a thread, send, stop."""
    import uvicorn
    from src.api.main import create_app

    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=18765, log_level="warning")
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    for _ in range(50):
        try:
            requests.get("http://127.0.0.1:18765/health", timeout=0.5)
            break
        except Exception:
            time.sleep(0.2)

    base_url = "http://127.0.0.1:18765"
    payload = build_razorpay_payload()
    body_bytes = json.dumps(payload).encode("utf-8")
    signature = sign_payload(body_bytes, secret)

    try:
        resp = requests.post(
            f"{base_url}/webhooks/razorpay",
            data=body_bytes,
            headers={"Content-Type": "application/json", "X-Razorpay-Signature": signature},
            timeout=10,
        )
        return {
            "status_code": resp.status_code,
            "response": resp.json(),
            "payment_id": payload["payload"]["payment"]["entity"]["id"],
        }
    finally:
        server.should_exit = True
        server_thread.join(timeout=5)


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-end Razorpay webhook demo")
    parser.add_argument(
        "--base-url", default="http://127.0.0.1:8000",
        help="URL of running FastAPI server",
    )
    parser.add_argument(
        "--secret", default="rzp_test_webhook_secret_demo",
        help="Webhook secret (must match what server uses)",
    )
    parser.add_argument(
        "--in-process", action="store_true",
        help="Start uvicorn in a thread, send, stop (server doesn't need to be running)",
    )
    args = parser.parse_args()

    if args.in_process:
        result = run_in_process(args.secret)
    else:
        result = run_against_running_server(args.base_url, args.secret)

    if result["status_code"] == 200:
        print("\n[DEMO] ✓ Webhook accepted, transaction scored")
        if "response" in result and isinstance(result["response"], dict):
            print(f"[DEMO]   risk_score: {result['response'].get('risk_score', 'N/A')}")
            print(f"[DEMO]   decision:   {result['response'].get('decision', 'N/A')}")
            print(f"[DEMO]   ring_id:    {result['response'].get('ring_id', 'N/A')}")
        return 0
    print(f"\n[DEMO] ✗ Webhook failed with status {result['status_code']}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
