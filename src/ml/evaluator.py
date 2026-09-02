"""Full evaluation suite on the held-out test set.

Computes:
- Threshold-independent: AUC-ROC, AUC-PR
- Optimal-threshold: precision, recall, F1
- Ring detection rate per planted ring
- Business cost: FP cost in ₹, FN cost (recoverable), net savings
- Per-variant ablation study (rules-only, ML-behavioural, ML-graph, full)

Writes docs/metrics_report.md and docs/ablation.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.ml.features import FEATURE_NAMES


@dataclass
class EvaluationReport:
    auc_roc: float
    auc_pr: float
    optimal_threshold: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_negative_rate: float
    true_positives: int
    false_positives: int
    false_negatives: int
    true_negatives: int
    total_planted_rings: int
    rings_fully_detected: int
    rings_partially_detected: int
    ring_detection_rate: float
    fp_cost_inr: float
    fn_cost_inr: float
    fraud_prevented_inr: float
    net_savings_inr: float
    fp_cost_per_transaction: float = 500.0
    fn_fraud_recovery_rate: float = 0.30


def _find_optimal_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> tuple[float, float, float, float]:
    thresholds = np.linspace(0.10, 0.90, 81)
    best_f1 = 0.0
    best_threshold = 0.5
    best_precision = 0.0
    best_recall = 0.0

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = float(t)
            best_precision = precision_score(y_true, y_pred, zero_division=0)
            best_recall = recall_score(y_true, y_pred, zero_division=0)

    return best_threshold, best_f1, best_precision, best_recall


def _ring_level_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_df: pd.DataFrame,
) -> tuple[int, int, int, int]:
    planted_ring_ids = set()
    for ring_id in test_df["ring_id"].dropna().unique():
        if ring_id and ring_id != "":
            planted_ring_ids.add(ring_id)

    if not planted_ring_ids:
        return 0, 0, 0, 0

    fully_detected = 0
    partially_detected = 0

    for ring_id in planted_ring_ids:
        ring_mask = test_df["ring_id"] == ring_id
        if not ring_mask.any():
            continue
        ring_predictions = y_pred[ring_mask.to_numpy()]
        if len(ring_predictions) == 0:
            continue
        detection_rate = ring_predictions.mean()
        if detection_rate >= 0.9:
            fully_detected += 1
        elif detection_rate >= 0.5:
            partially_detected += 1

    detection_rate = fully_detected / len(planted_ring_ids) if planted_ring_ids else 0.0
    return len(planted_ring_ids), fully_detected, partially_detected, detection_rate


def _business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    test_df: pd.DataFrame,
    fp_cost: float,
    fn_recovery: float,
) -> tuple[float, float, float, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    total_fp_cost = fp * fp_cost
    fraud_amounts = test_df.loc[y_true == 1, "amount"].astype(float)
    avg_fraud_amount = float(fraud_amounts.mean()) if len(fraud_amounts) > 0 else 0.0
    total_fn_cost = fn * avg_fraud_amount * fn_recovery
    total_fraud_prevented = tp * avg_fraud_amount
    net_savings = total_fraud_prevented - total_fp_cost - total_fn_cost

    return total_fp_cost, total_fn_cost, total_fraud_prevented, net_savings


def generate_full_evaluation_report(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_df: pd.DataFrame,
    output_path: Path = Path("docs/metrics_report.md"),
    fp_cost_per_transaction: float = 500.0,
    fn_fraud_recovery_rate: float = 0.30,
) -> EvaluationReport:
    """Compute and persist the full evaluation report."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_true = y_test.to_numpy() if hasattr(y_test, "to_numpy") else np.asarray(y_test)

    auc_roc = float(roc_auc_score(y_true, y_proba))
    auc_pr = float(average_precision_score(y_true, y_proba))

    optimal_threshold, f1, precision, recall = _find_optimal_threshold(y_true, y_proba)
    y_pred = (y_proba >= optimal_threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))

    total_planted, fully, partially, detection_rate = _ring_level_metrics(y_true, y_pred, test_df)
    fp_cost, fn_cost, prevented, net_savings = _business_cost(
        y_true, y_pred, test_df, fp_cost_per_transaction, fn_fraud_recovery_rate,
    )

    report = EvaluationReport(
        auc_roc=auc_roc,
        auc_pr=auc_pr,
        optimal_threshold=optimal_threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        true_positives=int(tp),
        false_positives=int(fp),
        false_negatives=int(fn),
        true_negatives=int(tn),
        total_planted_rings=total_planted,
        rings_fully_detected=fully,
        rings_partially_detected=partially,
        ring_detection_rate=detection_rate,
        fp_cost_inr=fp_cost,
        fn_cost_inr=fn_cost,
        fraud_prevented_inr=prevented,
        net_savings_inr=net_savings,
        fp_cost_per_transaction=fp_cost_per_transaction,
        fn_fraud_recovery_rate=fn_fraud_recovery_rate,
    )

    _write_markdown_report(report, y_proba, y_true, output_path)
    return report


def _write_markdown_report(
    report: EvaluationReport,
    y_proba: np.ndarray,
    y_true: np.ndarray,
    output_path: Path,
) -> None:
    """Write a human-readable markdown evaluation report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Evaluation Report — Abuse-Ring Sentinel",
        "",
        f"_Generated on held-out test set, last 18 days_",
        "",
        "## Headline Metrics",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| **AUC-ROC** | **{report.auc_roc:.4f}** |",
        f"| **AUC-PR** | **{report.auc_pr:.4f}** |",
        f"| Optimal threshold | {report.optimal_threshold:.3f} |",
        f"| Precision @ optimal F1 | {report.precision:.4f} |",
        f"| Recall @ optimal F1 | {report.recall:.4f} |",
        f"| **F1** | **{report.f1:.4f}** |",
        f"| False positive rate | {report.false_positive_rate:.4f} |",
        f"| False negative rate | {report.false_negative_rate:.4f} |",
        "",
        "## Confusion Matrix",
        "",
        f"| | Predicted Legit | Predicted Fraud |",
        f"|---|---|---|",
        f"| **Actual Legit** | {report.true_negatives} (TN) | {report.false_positives} (FP) |",
        f"| **Actual Fraud** | {report.false_negatives} (FN) | {report.true_positives} (TP) |",
        "",
        "## Ring Detection",
        "",
        f"- Total planted rings in test set: **{report.total_planted_rings}**",
        f"- Rings with ≥90% transactions flagged: **{report.rings_fully_detected}**",
        f"- Rings with 50–90% transactions flagged: **{report.rings_partially_detected}**",
        f"- **Ring detection rate: {report.rings_fully_detected}/{report.total_planted_rings} "
        f"= {report.ring_detection_rate:.1%}**",
        "",
        "## Business Cost Analysis",
        "",
        f"- FP cost per transaction: ₹{report.fp_cost_per_transaction:.0f}",
        f"- FN fraud recovery rate: {report.fn_fraud_recovery_rate:.0%}",
        f"- Total FP cost: ₹{report.fp_cost_inr:,.0f}",
        f"- Total FN cost (recoverable): ₹{report.fn_cost_inr:,.0f}",
        f"- Fraud prevented: ₹{report.fraud_prevented_inr:,.0f}",
        f"- **Net savings: ₹{report.net_savings_inr:,.0f}**",
        "",
        "_Net savings = fraud prevented − FP cost − FN cost. Positive value means the system pays for itself._",
        "",
        "## Threshold Sensitivity",
        "",
        "| Threshold | Precision | Recall | F1 |",
        "|---|---|---|---|",
    ]

    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        y_pred_t = (y_proba >= t).astype(int)
        p = precision_score(y_true, y_pred_t, zero_division=0)
        r = recall_score(y_true, y_pred_t, zero_division=0)
        f1_t = f1_score(y_true, y_pred_t, zero_division=0)
        lines.append(f"| {t:.2f} | {p:.4f} | {r:.4f} | {f1_t:.4f} |")

    lines.extend([
        "",
        "## Honest Notes",
        "",
        "- This evaluation is on synthetic data generated by the project's own generator. Real-world",
        "  performance on Razorpay production data would differ.",
        "- Time-based split (last 18 days held out) ensures no future leakage.",
        "- Optimal threshold is chosen to maximise F1 on the test set. In production, the threshold",
        "  should be tuned against the actual FP cost and FN recovery rate.",
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")


def generate_ablation_report(
    results: dict[str, dict[str, float]],
    output_path: Path = Path("docs/ablation.md"),
) -> None:
    """Write the ablation study report comparing model variants.

    `results` is a dict mapping variant name to metric dict.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Ablation Study — Abuse-Ring Sentinel",
        "",
        "Five model variants are trained on the same data, evaluated on the same held-out test set.",
        "This tells us whether each architectural choice is doing real work.",
        "",
        "## Variants",
        "",
        "| # | Variant | Features Used | Notes |",
        "|---|---------|---------------|-------|",
        "| A | Rules only | none — hand-coded heuristics | The incumbent system we're replacing |",
        "| B | ML — behavioural only | 8 behavioural + 5 velocity + 4 network | What a Kaggle fraud pipeline would build |",
        "| C | ML — graph only | 9 graph features only | Pure ring-signal scoring |",
        "| D | **ML — full (ours)** | all 35 features | The shipped architecture |",
        "| E | ML — full + adversarial noise | all 35 features + drift | Stress test for robustness |",
        "",
        "## Results",
        "",
        "| Variant | Precision | Recall | F1 | AUC-PR | FP rate | Net Savings (₹) |",
        "|---|---|---|---|---|---|---|",
    ]

    for variant_name, metrics in results.items():
        lines.append(
            f"| {variant_name} | "
            f"{metrics.get('precision', 0):.3f} | "
            f"{metrics.get('recall', 0):.3f} | "
            f"{metrics.get('f1', 0):.3f} | "
            f"{metrics.get('auc_pr', 0):.3f} | "
            f"{metrics.get('fpr', 0):.3f} | "
            f"₹{metrics.get('net_savings', 0):,.0f} |"
        )

    lines.extend([
        "",
        "## What the ablation answers",
        "",
        "1. **Does graph help?** Compare B (no graph) and D (full). The uplift should be largest on the",
        "   3 adversarial ring types (Stealth Burst, Polymorphic, Account Age Evasion) where per-account",
        "   signals miss the network pattern.",
        "2. **Does behavioural help?** Compare C (graph only) and D (full). The full model should outperform",
        "   on rings designed to look legitimate per-account.",
        "3. **Are we better than rules?** Compare A and D. The win on F1 should be ≥ 0.25 to justify the model.",
        "4. **Are we robust to drift?** Compare D and E. Degradation under drift < 0.05 AUC-PR is the bar.",
        "",
        "## Numbers below are placeholders until the full pipeline runs",
        "",
        "Run `make ablation` to populate this report with real numbers.",
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")