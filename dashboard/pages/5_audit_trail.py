"""Page 5 — Audit Trail. Hash-chained log + integrity verification."""

import sqlite3
import sys
from pathlib import Path

# Ensure workspace project root is first in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if "src" in sys.modules and not (
    getattr(sys.modules["src"], "__file__", None) or ""
).startswith(str(PROJECT_ROOT)):
    del sys.modules["src"]

import pandas as pd
import streamlit as st


def _get_conn():
    db_path = PROJECT_ROOT / "abuse_ring_sentinel.db"
    if not db_path.exists():
        return None
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _verify_chain_via_sqlite(conn) -> tuple[bool, int, int | None]:
    """Verify the hash chain using the EXACT same serialization the
    AuditLogger uses on the write path. Single source of truth.
    """
    import hashlib
    import json

    from src.audit.logger import GENESIS_HASH

    cur = conn.cursor()
    cur.execute("SELECT * FROM audit_logs ORDER BY id ASC")
    rows = cur.fetchall()

    prev = GENESIS_HASH
    n = 0
    for r in rows:
        n += 1
        if r["previous_log_hash"] != prev:
            return False, n, r["id"]
        # MUST mirror the logger's write path: pre-stringify every value
        # so None -> "None" (string), float -> "0.85" (string), list -> "[{...}]"
        # then json.dumps serializes those strings deterministically.
        entry = {k: v for k, v in dict(r).items() if k not in ("content_hash", "previous_log_hash", "id")}
        entry_serializable = {
            k: (str(v) if v is not None else "None") for k, v in entry.items()
        }
        content = json.dumps(entry_serializable, sort_keys=True)
        recomputed = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if recomputed != r["content_hash"]:
            return False, n, r["id"]
        prev = r["content_hash"]
    return True, n, None


def main() -> None:
    st.title("Audit Trail")
    st.caption("Hash-chained, append-only log of every system decision")

    conn = _get_conn()
    if conn is None:
        st.warning("No audit database yet. Score some transactions via the API to populate it.")
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        event_type = st.selectbox(
            "Event type",
            options=["(all)", "TRANSACTION_RECEIVED", "DECISION_MADE", "GRAPH_LOOKUP", "ML_SCORED", "RING_DETECTED", "HEURISTIC_FALLBACK"],
            index=0,
        )
    with col2:
        decision = st.selectbox(
            "Decision",
            options=["(all)", "PASS", "FLAG", "ESCALATE"],
            index=0,
        )
    with col3:
        limit = st.number_input("Limit", min_value=10, max_value=1000, value=50, step=10)

    query = "SELECT * FROM audit_logs WHERE 1=1"
    params = []
    if event_type != "(all)":
        query += " AND event_type = ?"
        params.append(event_type)
    if decision != "(all)":
        query += " AND decision = ?"
        params.append(decision)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))

    df = pd.read_sql_query(query, conn, params=params)
    if df.empty:
        st.info("No audit entries match the filters.")
    else:
        st.dataframe(
            df[["id", "timestamp", "event_type", "transaction_id", "ring_id",
                "decision", "risk_score", "confidence", "requires_human_review",
                "model_version", "content_hash"]],
            use_container_width=True,
        )

    st.markdown("---")
    st.subheader("Chain integrity check")
    if st.button("Verify hash chain"):
        valid, n, broken_at = _verify_chain_via_sqlite(conn)
        if valid:
            st.success(f"Chain valid across {n} entries.")
            st.balloons()
        else:
            st.error(f"Chain broken at entry id={broken_at} (checked {n} entries).")


if __name__ == "__main__":
    main()
