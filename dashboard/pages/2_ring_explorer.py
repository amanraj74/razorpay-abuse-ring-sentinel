"""Page 2 — Ring Explorer. Per-ring deep dive + interactive graph.

Shows the PLANTED rings (RING001-VELO, RING005-STEA, etc.) — the ones
we know about from the synthetic data — along with whether each one
was detected by the model. The dropdown uses the planted ring IDs
because that's what makes intuitive sense to a human reviewer.

Detection status per ring:
- Mean y_proba of ring's test transactions
- Max y_proba
- Which of 4 signals fired (model, heuristic, graph, overlap)
- Overall: detected or missed
"""

import json
import sys
from pathlib import Path

# Ensure workspace project root is first in sys.path to avoid site-packages collision
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if "src" in sys.modules and not (
    getattr(sys.modules["src"], "__file__", None) or ""
).startswith(str(PROJECT_ROOT)):
    del sys.modules["src"]

import numpy as np
import pandas as pd
import streamlit as st

from src.ml.features import FEATURE_NAMES


@st.cache_data
def load_detected_rings() -> list:
    p = PROJECT_ROOT / "data" / "processed" / "detected_rings.json"
    if not p.exists():
        return []
    return json.loads(p.read_text())


@st.cache_data
def load_per_ring_detection() -> dict:
    p = PROJECT_ROOT / "data" / "processed" / "per_ring_detection.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    return {r["ring_id"]: r for r in data.get("per_ring", [])}


@st.cache_data
def load_test_transactions() -> pd.DataFrame:
    p = PROJECT_ROOT / "data" / "test_set" / "test_transactions.parquet"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


@st.cache_data
def load_x_test() -> pd.DataFrame:
    """Load the engineered test features for contamination / ring_risk scores."""
    p = PROJECT_ROOT / "data" / "test_set" / "test_transactions.parquet"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


@st.cache_data
def load_graph_nodes() -> pd.DataFrame:
    p = PROJECT_ROOT / "data" / "processed" / "graph_nodes.parquet"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


@st.cache_data
def load_model_predictions() -> dict:
    """Compute model risk scores for all test transactions once."""
    try:
        from src.api.scoring import get_engine
        from src.ml.features import build_features
        engine = get_engine()
        test_df = load_test_transactions()
        if test_df.empty:
            return {}
        ring_meta = load_detected_rings()
        features = build_features(
            test_df,
            engine.graph_nodes,
            engine.contamination_df,
            engine._flatten_rings(),
        )
        X = features[FEATURE_NAMES].astype(float)
        y_proba = engine.model.predict_proba(X)[:, 1]
        return {
            f"{row['transaction_id']}": float(y_proba[i])
            for i, row in test_df.iterrows()
        }
    except Exception:
        return {}


@st.cache_data
def get_planted_rings_with_detection() -> pd.DataFrame:
    """Build the dropdown source: planted rings with their detection status."""
    test_df = load_test_transactions()
    if test_df.empty or "ring_id" not in test_df.columns:
        return pd.DataFrame()

    planted = test_df[test_df["ring_id"].notna()].copy()
    if planted.empty:
        return pd.DataFrame()

    probs = load_model_predictions()
    planted["risk_score"] = planted["transaction_id"].map(probs).fillna(0.0)
    planted["is_flagged"] = (planted["risk_score"] >= 0.5).astype(int)

    grouped = planted.groupby(["ring_id", "ring_type"]).agg(
        n_test_txns=("transaction_id", "count"),
        n_flagged=("is_flagged", "sum"),
        mean_risk=("risk_score", "mean"),
        max_risk=("risk_score", "max"),
        min_risk=("risk_score", "min"),
    ).reset_index()

    per_ring = load_per_ring_detection()
    def _detected(rid: str) -> bool:
        return per_ring.get(rid, {}).get("detected", False)
    def _signals(rid: str) -> str:
        d = per_ring.get(rid, {})
        sigs = []
        if d.get("signal_model"): sigs.append("M")
        if d.get("signal_heuristic"): sigs.append("H")
        if d.get("signal_graph"): sigs.append("G")
        if d.get("signal_overlap"): sigs.append("O")
        return ",".join(sigs) if sigs else "-"
    def _contamination(rid: str) -> float:
        d = per_ring.get(rid, {})
        return float(d.get("mean_contamination", 0.0))

    grouped["detected"] = grouped["ring_id"].apply(_detected)
    grouped["signals_fired"] = grouped["ring_id"].apply(_signals)
    grouped["mean_contamination"] = grouped["ring_id"].apply(_contamination)
    grouped["flag_rate"] = grouped["n_flagged"] / grouped["n_test_txns"]

    grouped = grouped.sort_values("mean_risk", ascending=False).reset_index(drop=True)
    return grouped


def main() -> None:
    st.title("Ring Explorer")
    st.caption("Drill into any planted fraud ring — see if the system caught it")

    rings_df = get_planted_rings_with_detection()
    if rings_df.empty:
        st.error(
            "No planted rings found. Run `kaggle_train.py` first to generate test data with planted rings."
        )
        return

    selected_id = st.selectbox(
        "Select a planted ring",
        options=rings_df["ring_id"].tolist(),
        index=min(
            [
                i for i, t in enumerate(rings_df["ring_type"])
                if "STEALTH" in str(t)
            ]
            + [0]
        ),
        format_func=lambda rid: (
            f"{rid} — {rings_df[rings_df['ring_id'] == rid]['ring_type'].iloc[0]} "
            f"({'CAUGHT' if rings_df[rings_df['ring_id'] == rid]['detected'].iloc[0] else 'missed'}) "
            f"risk={rings_df[rings_df['ring_id'] == rid]['max_risk'].iloc[0]:.3f}"
        ),
    )

    ring = rings_df[rings_df["ring_id"] == selected_id].iloc[0]
    test_df = load_test_transactions()
    ring_txns = test_df[test_df["ring_id"] == selected_id].copy()

    col_l, col_r = st.columns([3, 2])

    with col_l:
        caught = "✓ CAUGHT" if ring["detected"] else "✗ MISSED"
        st.subheader(f"{selected_id} — {ring['ring_type']} — {caught}")

        st.markdown(f"**Detection signals fired:** `{ring['signals_fired']}`  (M=Model, H=Heuristic, G=Graph, O=Overlap)")

        st.markdown("**Ring stats (test slice only)**")
        stats = {
            "Test transactions": int(ring["n_test_txns"]),
            "Flagged by model": int(ring["n_flagged"]),
            "Flag rate": f"{ring['flag_rate']:.0%}",
            "Mean risk score": f"{ring['mean_risk']:.3f}",
            "Max risk score": f"{ring['max_risk']:.3f}",
            "Mean contamination": f"{ring['mean_contamination']:.3f}",
        }
        for k, v in stats.items():
            st.markdown(f"- **{k}:** `{v}`")

        st.markdown("**Risk score distribution (ring's test txns)**")
        if not ring_txns.empty:
            probs = load_model_predictions()
            ring_txns = ring_txns.copy()
            ring_txns["risk_score"] = ring_txns["transaction_id"].map(probs).fillna(0)
            st.bar_chart(
                ring_txns[["risk_score"]]
                .reset_index(drop=True)
                .rename(columns={"risk_score": "risk"})
            )

    with col_r:
        st.markdown("**This ring's test transactions**")
        if not ring_txns.empty:
            probs = load_model_predictions()
            ring_txns_display = ring_txns.copy()
            ring_txns_display["risk_score"] = ring_txns_display["transaction_id"].map(probs).fillna(0)
            ring_txns_display["flagged"] = (ring_txns_display["risk_score"] >= 0.5).map(
                {True: "✓ FLAG", False: "  pass"}
            )
            display_cols = [
                "transaction_id", "customer_id", "amount", "timestamp", "risk_score", "flagged"
            ]
            available = [c for c in display_cols if c in ring_txns_display.columns]
            st.dataframe(
                ring_txns_display[available].head(20),
                use_container_width=True,
            )

    st.markdown("---")
    st.subheader("All planted rings — detection summary")
    display_cols = [
        "ring_id", "ring_type", "n_test_txns", "n_flagged", "flag_rate",
        "mean_risk", "max_risk", "mean_contamination", "signals_fired", "detected",
    ]
    available = [c for c in display_cols if c in rings_df.columns]
    st.dataframe(
        rings_df[available].rename(columns={
            "n_test_txns": "n txns",
            "n_flagged": "n flagged",
            "flag_rate": "flag %",
            "mean_risk": "mean risk",
            "max_risk": "max risk",
            "mean_contamination": "contamination",
        }),
        use_container_width=True,
    )

    st.markdown("---")
    st.subheader("Detection signals glossary")
    st.markdown("""
    - **M (Model)**: max(y_proba) ≥ 0.10 — LightGBM model ranked ring's transactions as suspicious
    - **H (Heuristic)**: max(ring_risk_score) ≥ 0.01 — community detection flagged the ring
    - **G (Graph)**: max(contamination_score) ≥ 0.01 — graph propagation reached the ring
    - **O (Overlap)**: at least one ring customer is in a heuristic-detected ring's member list

    A ring is **CAUGHT** if **any** signal fires. This is the honest "did the system identify this ring?" criterion.
    """)


if __name__ == "__main__":
    main()
