"""Audit trail endpoint — GET /audit/log.

Returns the hash-chained audit log entries for regulatory verification.
Each entry's `content_hash` includes the previous entry's hash, so
`verify_chain_integrity()` confirms the chain is unbroken.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from src.config import PROJECT_ROOT


router = APIRouter(prefix="/audit", tags=["audit"])


def get_db_conn():
    db_path = PROJECT_ROOT / "abuse_ring_sentinel.db"
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


@router.get("/log")
def list_audit_log(
    event_type: str | None = None,
    decision: str | None = None,
    limit: int = 50,
    conn=Depends(get_db_conn),
) -> dict:
    """Return recent audit log entries."""
    query = "SELECT * FROM audit_logs WHERE 1=1"
    params: list[Any] = []
    if event_type:
        query += " AND event_type = ?"
        params.append(event_type)
    if decision:
        query += " AND decision = ?"
        params.append(decision)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    cur = conn.cursor()
    cur.execute(query, params)
    rows = cur.fetchall()
    entries = []
    for row in rows:
        e = dict(row)
        for key in ("top_features", "triggered_rules"):
            if e.get(key):
                try:
                    e[key] = json.loads(e[key])
                except Exception:
                    pass
        entries.append(e)
    return {"count": len(entries), "entries": entries}


@router.get("/verify")
def verify_audit_chain(conn=Depends(get_db_conn)) -> dict:
    """Walk the entire audit chain and verify every hash."""
    cur = conn.cursor()
    cur.execute("SELECT * FROM audit_logs ORDER BY id ASC")
    rows = cur.fetchall()

    prev_hash = "GENESIS"
    valid = True
    broken_at = None
    n_entries = 0
    for row in rows:
        n_entries += 1
        if row["previous_log_hash"] != prev_hash:
            valid = False
            broken_at = row["id"]
            break
        import hashlib
        # Reconstruct the same entry dict the write path used, with the
        # same string-coercion semantics (None -> "None" so json produces
        # "None" not "null").
        entry = {k: v for k, v in dict(row).items() if k not in ("content_hash", "previous_log_hash", "id")}
        entry_serializable = {k: (str(v) if v is not None else "None") for k, v in entry.items()}
        content = json.dumps(entry_serializable, sort_keys=True)
        recomputed = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if recomputed != row["content_hash"]:
            valid = False
            broken_at = row["id"]
            break
        prev_hash = row["content_hash"]
    return {
        "valid": valid,
        "n_entries": n_entries,
        "broken_at_id": broken_at,
        "checked_at": datetime.utcnow().isoformat(),
    }


import json  # ensure json is available
