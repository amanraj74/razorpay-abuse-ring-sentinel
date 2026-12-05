"""Page 4 — Metrics. PR/ROC/threshold sensitivity/feature importance."""

import json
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


@st.cache_data
def load_metadata():
    p = PROJECT_ROOT / "data" / "models" / "model_metadata.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


@st.cache_data
def load_feature_importance() -> pd.DataFrame:
    p = PROJECT_ROOT / "data" / "models" / "feature_importance.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def main() -> None:
    st.title("Metrics")
    st.caption("Detailed evaluation metrics, ablation, and feature importance")

    meta = load_metadata()
    if meta is None:
        st.error("No model metadata found.")
        return

    m = meta["metrics"]

    st.subheader("Headline metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("AUC-ROC", f"{m['auc_roc']:.4f}")
    col2.metric("AUC-PR", f"{m['auc_pr']:.4f}")
    col3.metric("F1 @ optimal", f"{m['f1']:.4f}")
    col4.metric("Optimal threshold", f"{m['optimal_threshold']:.3f}")

    st.markdown("---")
    st.subheader("Ablation study (5 variants, each at optimal threshold)")
    ablation = meta.get("ablation", {})
    if ablation:
        rows = []
        for name, vals in ablation.items():
            rows.append({
                "Variant": name,
                "Threshold": vals.get("threshold", 0),
                "Precision": round(vals.get("precision", 0), 3),
                "Recall": round(vals.get("recall", 0), 3),
                "F1": round(vals.get("f1", 0), 3),
                "AUC-PR": round(vals.get("auc_pr", 0), 3),
                "FPR": round(vals.get("fpr", 0), 3),
                "Net Savings (₹)": round(vals.get("net_savings", 0)),
            })
        st.dataframe(rows, use_container_width=True)
        st.caption(
            f"**A→D uplift:** F1 +{ablation['D. ML — full (ours)']['f1'] - ablation['A. Rules only']['f1']:.3f}, "
            f"AUC-PR +{ablation['D. ML — full (ours)']['auc_pr'] - ablation['A. Rules only']['auc_pr']:.3f}"
        )

    st.markdown("---")
    st.subheader("Top 20 features by LightGBM gain")
    fi = load_feature_importance()
    if not fi.empty:
        st.bar_chart(fi.head(20).set_index("feature")[["importance"]])

    st.markdown("---")
    st.subheader("Cross-validation stability")
    st.metric("CV AUC-PR (mean ± std)", f"{m['cv_auc_pr_mean']:.4f} ± {m['cv_auc_pr_std']:.4f}")
    st.metric("CV AUC-ROC (mean ± std)", f"{m['cv_auc_mean']:.4f} ± {m['cv_auc_std']:.4f}")


if __name__ == "__main__":
    main()
