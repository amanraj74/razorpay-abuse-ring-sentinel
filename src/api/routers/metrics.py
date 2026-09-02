"""Metrics endpoint — GET /metrics/summary.

Returns the latest evaluation metrics from the held-out test set.
Used by the dashboard to display headline numbers without
recomputing them.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from src.api.schemas import MetricsOut
from src.config import PROJECT_ROOT


router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/summary", response_model=MetricsOut)
def get_metrics_summary() -> MetricsOut:
    """Return the latest metrics from data/models/model_metadata.json."""
    metadata_path = PROJECT_ROOT / "data" / "models" / "model_metadata.json"
    if not metadata_path.exists():
        return MetricsOut(
            auc_roc=0.0, auc_pr=0.0, optimal_threshold=0.5,
            precision=0.0, recall=0.0, f1=0.0,
            ring_detection_rate=0.0, rings_detected=0, rings_total=0,
            net_savings_inr=0.0, fp_cost_inr=0.0, fn_cost_inr=0.0,
            fraud_prevented_inr=0.0, bias_fpr_gap=0.0, n_drift_features=0,
            cv_auc_pr_mean=0.0, cv_auc_pr_std=0.0, ablation={},
        )

    with open(metadata_path) as f:
        m = json.load(f)
    metrics = m["metrics"]

    return MetricsOut(
        auc_roc=metrics.get("auc_roc", 0.0),
        auc_pr=metrics.get("auc_pr", 0.0),
        optimal_threshold=metrics.get("optimal_threshold", 0.5),
        precision=metrics.get("precision", 0.0),
        recall=metrics.get("recall", 0.0),
        f1=metrics.get("f1", 0.0),
        ring_detection_rate=metrics.get("ring_detection_rate", 0.0),
        rings_detected=metrics.get("ring_detected_count", 0),
        rings_total=metrics.get("total_planted_rings", 0),
        net_savings_inr=metrics.get("net_savings_inr", 0.0),
        fp_cost_inr=0.0,
        fn_cost_inr=0.0,
        fraud_prevented_inr=0.0,
        bias_fpr_gap=metrics.get("fpr_gap", 0.0),
        n_drift_features=metrics.get("n_drift_features", 0),
        cv_auc_pr_mean=metrics.get("cv_auc_pr_mean", 0.0),
        cv_auc_pr_std=metrics.get("cv_auc_pr_std", 0.0),
        ablation=m.get("ablation", {}),
    )


@router.get("/ablation")
def get_ablation() -> dict:
    """Return ablation study results (5 model variants compared)."""
    metadata_path = PROJECT_ROOT / "data" / "models" / "model_metadata.json"
    if not metadata_path.exists():
        return {}
    with open(metadata_path) as f:
        m = json.load(f)
    return m.get("ablation", {})
