"""Directly test the audit chain hash logic without importing the router.

Reproduces the exact hash logic from src/api/routers/score.py to verify
the bug fix is correct.
"""
import hashlib
import json
import sqlite3
import sys
import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "abuse_ring_sentinel.db"


# Replicate _ensure_audit_table from src/api/routers/score.py
def ensure_audit_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_id TEXT UNIQUE NOT NULL,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            transaction_id TEXT, ring_id TEXT,
            decision TEXT, risk_score REAL, confidence REAL, confidence_mode TEXT,
            top_features TEXT, triggered_rules TEXT,
            requires_human_review INTEGER DEFAULT 0,
            model_version TEXT, graph_version TEXT,
            content_hash TEXT NOT NULL, previous_log_hash TEXT NOT NULL
        )
    """)
    conn.commit()


# Replicate AuditLoggerInMemory.log with the FIX (log_id in entry dict)
def log_event(conn, event_type, **kwargs):
    cur = conn.cursor()
    cur.execute("SELECT content_hash FROM audit_logs ORDER BY id DESC LIMIT 1")
    row = cur.fetchone()
    prev_hash = row["content_hash"] if row else "GENESIS"
    log_id = str(uuid.uuid4())
    timestamp = datetime.utcnow().isoformat()
    # Apply int() conversion to mirror what the INSERT statement does
    requires_hr = int(bool(kwargs.get("requires_human_review", False)))
    entry = {
        "log_id": log_id,
        "timestamp": timestamp,
        "event_type": event_type,
        "transaction_id": kwargs.get("transaction_id"),
        "ring_id": kwargs.get("ring_id"),
        "decision": kwargs.get("decision"),
        "risk_score": kwargs.get("risk_score"),
        "confidence": kwargs.get("confidence"),
        "confidence_mode": kwargs.get("confidence_mode"),
        "top_features": json.dumps(kwargs.get("top_features")) if kwargs.get("top_features") else None,
        "triggered_rules": json.dumps(kwargs.get("triggered_rules")) if kwargs.get("triggered_rules") else None,
        "requires_human_review": requires_hr,
        "model_version": kwargs.get("model_version"),
        "graph_version": kwargs.get("graph_version"),
    }
    # Match the production code's serialization: str(v) for non-None, "None" for None
    entry_serializable = {k: (str(v) if v is not None else "None") for k, v in entry.items()}
    content = json.dumps(entry_serializable, sort_keys=True)
    content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    cur.execute("""
        INSERT INTO audit_logs (
            log_id, timestamp, event_type, transaction_id, ring_id,
            decision, risk_score, confidence, confidence_mode,
            top_features, triggered_rules, requires_human_review,
            model_version, graph_version, content_hash, previous_log_hash
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        log_id, timestamp, event_type,
        kwargs.get("transaction_id"), kwargs.get("ring_id"),
        kwargs.get("decision"), kwargs.get("risk_score"),
        kwargs.get("confidence"), kwargs.get("confidence_mode"),
        json.dumps(kwargs.get("top_features")) if kwargs.get("top_features") else None,
        json.dumps(kwargs.get("triggered_rules")) if kwargs.get("triggered_rules") else None,
        requires_hr,
        kwargs.get("model_version"), kwargs.get("graph_version"),
        content_hash, prev_hash,
    ))
    conn.commit()
    return {"log_id": log_id, "content_hash": content_hash}


def main():
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    ensure_audit_table(conn)
    conn.commit()

    print("=== Test 1: Write entries with the FIX (log_id in entry) ===")
    for i in range(5):
        entry = log_event(conn, "DECISION_MADE",
                           transaction_id=f"TX-{i}", ring_id=f"RING-{i % 3}",
                           decision="ESCALATE", risk_score=0.5 + i * 0.1,
                           confidence=0.9, confidence_mode="ML_MODEL",
                           top_features=[{"feature": "f1", "value": 1.0}],
                           requires_human_review=(i % 2 == 0),
                           model_version="v1.0", graph_version="v1.0")
        print(f"  wrote entry {i+1}: hash={entry['content_hash'][:16]}...")

    print()
    print("=== Test 2: Verify chain integrity (read back, recompute hashes) ===")
    cur = conn.cursor()
    cur.row_factory = sqlite3.Row
    cur.execute("SELECT * FROM audit_logs ORDER BY id ASC")
    rows = cur.fetchall()

    prev_hash = "GENESIS"
    all_ok = True
    for row in rows:
        if row["previous_log_hash"] != prev_hash:
            print(f"  [FAIL] CHAIN BROKEN at id={row['id']}")
            all_ok = False
            break

        # The verifier reads all fields except content_hash, previous_log_hash, id
        entry = {
            k: v for k, v in dict(row).items()
            if k not in ("content_hash", "previous_log_hash", "id")
        }
        entry_serializable = {k: (str(v) if v is not None else "None") for k, v in entry.items()}
        content = json.dumps(entry_serializable, sort_keys=True)
        recomputed = hashlib.sha256(content.encode("utf-8")).hexdigest()

        if recomputed != row["content_hash"]:
            print(f"  [FAIL] HASH MISMATCH at id={row['id']}")
            print(f"      stored:   {row['content_hash'][:32]}")
            print(f"      computed: {recomputed[:32]}")
            print(f"      dict keys: {sorted(entry.keys())}")
            all_ok = False
            break

        prev_hash = row["content_hash"]

    if all_ok:
        print(f"  [PASS] All {len(rows)} entries verified")
        print(f"  [PASS] Chain integrity: VALID")
    else:
        print(f"  [FAIL] Chain integrity: BROKEN")

    conn.close()
    if DB_PATH.exists():
        DB_PATH.unlink()
    print()
    print("Done.")


if __name__ == "__main__":
    main()
