"""End-to-end test: write via production code, verify via audit.py logic."""
import hashlib
import json
import sqlite3
import sys
import threading
import time
import uuid
from pathlib import Path

PROJECT_ROOT = Path("D:/hackathon/Razorpay")
sys.path.insert(0, str(PROJECT_ROOT))

DB_PATH = PROJECT_ROOT / "abuse_ring_sentinel.db"
if DB_PATH.exists():
    DB_PATH.unlink()

# Set environment to allow import
import asyncio


def run_test():
    import httpx
    from src.api.main import create_app
    import uvicorn

    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=18766, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    for _ in range(60):
        try:
            httpx.get("http://127.0.0.1:18766/health", timeout=0.5)
            break
        except Exception:
            time.sleep(0.2)

    # Score a transaction
    txn = {
        "transaction_id": "AUDIT-VERIFY-001", "customer_id": "CUST-RING001-VELO-000",
        "merchant_id": "MERCH-001", "amount": 4999.0, "payment_method": "UPI",
        "device_id": "DEV-001", "ip_address": "10.1.5.50",
        "email_domain": "tempmail.xyz"
    }
    r = httpx.post("http://127.0.0.1:18766/transactions/score", json=txn, timeout=10)
    print(f"Score: {r.status_code} -> {r.json().get('decision', 'N/A')}")

    # Verify the chain
    r = httpx.get("http://127.0.0.1:18766/audit/verify", timeout=10)
    print(f"Verify: {r.json()}")

    server.should_exit = True
    thread.join(timeout=5)


run_test()

if DB_PATH.exists():
    DB_PATH.unlink()
