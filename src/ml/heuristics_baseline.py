"""Hand-coded rules baseline for the ablation study.

These are the rules a typical merchant's existing fraud system
would run. They catch individual bad actors but miss coordinated networks.
The ablation study compares this baseline to the full ML pipeline to
quantify the uplift of graph + ML.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


KNOWN_BAD_IP_SUBNETS = {"103.45.12.0/24", "45.32.18.0/24"}
BURNER_DOMAINS = {
    "tempmail.xyz", "guerrillamail.com", "mailinator.com",
    "yopmail.com", "throwaway.email", "trashmail.com",
    "temp-mail.org", "getnada.com", "dispostable.com",
    "fakeinbox.com", "sharklasers.com", "maildrop.cc",
}


def rules_only_score(
    amount: float,
    payment_method: str,
    hour: int,
    device_recent_tx_1h: int,
    ip_address: str,
    email_domain: str,
) -> tuple[float, list[str]]:
    """Return (risk_score, triggered_rule_names). Pure rule-based scoring."""
    score = 0.0
    triggered: list[str] = []

    subnet = ".".join(ip_address.split(".")[:3]) + ".0/24"
    if subnet in KNOWN_BAD_IP_SUBNETS:
        score += 0.8
        triggered.append("bad_ip_subnet")

    if email_domain in BURNER_DOMAINS:
        score += 0.5
        triggered.append("burner_email_domain")

    if 4500 <= amount <= 4999 or 9500 <= amount <= 9999:
        score += 0.7
        triggered.append("sub_threshold_amount")

    if amount >= 3000 and amount % 500 == 0:
        score += 0.4
        triggered.append("round_amount")

    if device_recent_tx_1h >= 5:
        score += 0.6
        triggered.append("high_device_velocity_1h")

    if hour < 6 or hour >= 23:
        if payment_method == "COD" and amount > 5000:
            score += 0.6
            triggered.append("night_cod_high_amount")

    return min(1.0, score), triggered


def score_dataframe_with_rules(
    transactions: pd.DataFrame,
    device_velocity_lookup: dict[str, int],
) -> tuple[np.ndarray, list[list[str]]]:
    """Score an entire DataFrame with the rules-only baseline.

    Returns parallel arrays: (risk_scores, triggered_rules_per_row).
    """
    scores = np.zeros(len(transactions), dtype=float)
    triggered_list: list[list[str]] = [[] for _ in range(len(transactions))]

    for idx, txn in enumerate(transactions.itertuples(index=False)):
        score, triggered = rules_only_score(
            amount=float(txn.amount),
            payment_method=str(txn.payment_method),
            hour=int(txn.timestamp.hour),
            device_recent_tx_1h=int(device_velocity_lookup.get(str(txn.device_id), 0)),
            ip_address=str(txn.ip_address),
            email_domain=str(txn.email_domain),
        )
        scores[idx] = score
        triggered_list[idx] = triggered

    return scores, triggered_list


def evaluate_rules_only(
    transactions: pd.DataFrame,
    y_true: np.ndarray,
    device_velocity_lookup: dict[str, int],
    fp_cost_per_transaction: float = 500.0,
    fn_fraud_recovery_rate: float = 0.30,
) -> dict[str, float]:
    """Evaluate the rules-only baseline end-to-end.

    Returns a metrics dict compatible with the ablation report format.
    """
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    scores, _ = score_dataframe_with_rules(transactions, device_velocity_lookup)
    y_pred = (scores >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fraud_amounts = transactions.loc[y_true == 1, "amount"].astype(float)
    avg_fraud_amount = float(fraud_amounts.mean()) if len(fraud_amounts) > 0 else 0.0

    total_fp_cost = fp * fp_cost_per_transaction
    total_fn_cost = fn * avg_fraud_amount * fn_fraud_recovery_rate
    total_fraud_prevented = tp * avg_fraud_amount

    return {
        "auc_roc": float(roc_auc_score(y_true, scores)) if len(set(y_true)) > 1 else 0.0,
        "auc_pr": float(average_precision_score(y_true, scores)) if len(set(y_true)) > 1 else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / max(fp + tn, 1)),
        "net_savings": total_fraud_prevented - total_fp_cost - total_fn_cost,
    }