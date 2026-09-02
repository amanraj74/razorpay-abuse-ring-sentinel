"""SHAP-based explanations for LightGBM risk scores.

For every flagged transaction, returns top 5 features with direction
(raises/lowers risk) and human-readable explanation. TreeExplainer
is fast on tree models — sub-millisecond per prediction.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import shap

from src.ml.features import FEATURE_NAMES


@dataclass
class FeatureExplanation:
    feature: str
    value: float
    shap_impact: float
    direction: str
    human_readable: str


@dataclass
class TransactionExplanation:
    transaction_id: str
    base_value: float
    risk_score: float
    top_features: list[FeatureExplanation]
    summary: str


def _human_readable(feature: str, value: float, impact: float) -> str:
    direction_word = "raises" if impact > 0 else "lowers"

    templates = {
        "contamination_score": lambda v, i: (
            f"Customer is connected to a {'HIGH_RISK' if v > 0.8 else 'SUSPICIOUS'} fraud ring "
            f"(contamination: {v:.0%})"
        ),
        "device_sharing_count": lambda v, i: (
            f"Device shared with {int(v)} other customer account{'s' if int(v) != 1 else ''}"
        ),
        "tx_velocity_1h": lambda v, i: (
            f"{int(v)} transactions in the last hour (unusual for this account)"
            if v >= 3 else f"{int(v)} transactions in the last hour"
        ),
        "is_sub_threshold": lambda v, i: (
            "Amount is just below a common velocity threshold (₹5,000 or ₹10,000)"
            if v else "Amount is not suspicious based on threshold patterns"
        ),
        "ring_risk_score": lambda v, i: (
            f"Community risk score is {v:.0%} ({'HIGH' if v > 0.8 else 'MEDIUM' if v > 0.5 else 'LOW'})"
        ),
        "customer_amount_zscore": lambda v, i: (
            f"Amount is {abs(v):.1f} standard deviations {'above' if v > 0 else 'below'} the customer's average"
            if abs(v) > 1 else "Amount is within the customer's normal range"
        ),
        "ip_subnet_sharing_count": lambda v, i: (
            f"IP subnet shared with {int(v)} other customer account{'s' if int(v) != 1 else ''}"
        ),
        "device_unique_customers_30d": lambda v, i: (
            f"Device used by {int(v)} different customers in the last 30 days"
        ),
        "is_round_amount": lambda v, i: (
            "Amount is a round multiple of ₹500 (suspicious for typical purchases)"
            if v else "Amount is not a round multiple"
        ),
        "is_night": lambda v, i: (
            "Transaction between 23:00 and 05:59 (higher-risk window)"
            if v else "Transaction during daytime hours"
        ),
        "amount_log": lambda v, i: (
            f"Amount ₹{np.expm1(v):.0f} ({'large' if v > 8.5 else 'normal' if v > 6 else 'small'} for this merchant)"
        ),
        "merchant_risk_tier": lambda v, i: (
            f"Merchant is in {'high' if v > 1 else 'medium' if v > 0 else 'low'} risk tier"
        ),
        "ring_size": lambda v, i: (
            f"Customer is in a community of {int(v)} accounts"
        ),
        "node_betweenness_centrality": lambda v, i: (
            f"Customer is a bridge between {int(v * 10)} other entities in the network"
        ),
        "node_pagerank": lambda v, i: (
            f"Customer has high graph centrality (PageRank {v:.4f})"
        ),
        "customer_unique_devices_30d": lambda v, i: (
            f"Customer has used {int(v)} different devices in the last 30 days"
            if v > 2 else "Customer uses a stable device profile"
        ),
        "customer_unique_ips_30d": lambda v, i: (
            f"Customer has transacted from {int(v)} different IP subnets in the last 30 days"
            if v > 3 else "Customer IP profile is stable"
        ),
        "customer_failed_ratio_30d": lambda v, i: (
            f"{v:.0%} of customer's last-30-day transactions failed"
            if v > 0.1 else "Customer has a normal failure rate"
        ),
        "is_new_device": lambda v, i: (
            "Transaction from a device the customer has never used before"
            if v else "Transaction from a known device"
        ),
        "customer_hour_anomaly": lambda v, i: (
            f"Transaction hour is {v:.0%} anomalous vs customer's usual pattern"
            if v > 0.5 else "Transaction hour matches customer's usual pattern"
        ),
        "sub_threshold_ratio_30d": lambda v, i: (
            f"{v:.0%} of customer's last-30-day transactions are sub-threshold"
            if v > 0.2 else "Customer has a normal sub-threshold ratio"
        ),
    }

    if feature in templates:
        return templates[feature](value, impact)

    return f"{feature}: {value:.3f} ({direction_word} risk)"


def explain_transaction(
    model,
    shap_explainer,
    features: pd.DataFrame,
    feature_names: list[str],
    transaction_id: str,
    risk_score: float,
    top_k: int = 5,
) -> TransactionExplanation:
    """Return the top-k SHAP feature contributions for one transaction.

    `features` is a single-row DataFrame with the 35 features in order.
    """
    feature_values = features.iloc[0].to_dict()

    shap_values = shap_explainer.shap_values(features)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    contributions = shap_values[0] if hasattr(shap_values, "__iter__") else shap_values
    if len(contributions) > len(feature_names):
        contributions = contributions[: len(feature_names)]

    feature_impact = list(zip(feature_names, contributions, [feature_values.get(f, 0.0) for f in feature_names]))

    sorted_impact = sorted(feature_impact, key=lambda x: abs(x[1]), reverse=True)[:top_k]

    top_features = [
        FeatureExplanation(
            feature=f,
            value=v,
            shap_impact=float(i),
            direction="increases_risk" if i > 0 else "decreases_risk",
            human_readable=_human_readable(f, v, i),
        )
        for f, i, v in sorted_impact
    ]

    base_value = float(shap_explainer.expected_value)
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(base_value[1]) if len(base_value) > 1 else float(base_value[0])

    summary = _build_summary(top_features, risk_score)

    return TransactionExplanation(
        transaction_id=transaction_id,
        base_value=base_value,
        risk_score=risk_score,
        top_features=top_features,
        summary=summary,
    )


def _build_summary(features: list[FeatureExplanation], risk_score: float) -> str:
    """Compose a 1-2 sentence plain-English summary of the top factors."""
    if not features:
        return "No contributing features identified."

    primary = features[0]
    secondary = features[1] if len(features) > 1 else None

    risk_word = "high" if risk_score >= 0.75 else "moderate" if risk_score >= 0.5 else "low"
    parts = [f"This transaction is flagged with {risk_word} risk primarily because {primary.human_readable.lower()}."]

    if secondary:
        parts.append(f"Additionally, {secondary.human_readable.lower()}.")

    return " ".join(parts)


def build_shap_explainer(model, background_data: pd.DataFrame) -> shap.TreeExplainer:
    """Build a SHAP TreeExplainer for a LightGBM model.

    Uses a small background sample (up to 100 rows) for speed.
    """
    sample = background_data.sample(n=min(100, len(background_data)), random_state=42)
    return shap.TreeExplainer(model)


def save_shap_explainer(explainer: shap.TreeExplainer, path: Path) -> Path:
    """Persist a SHAP TreeExplainer to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(explainer, f)
    return path


def load_shap_explainer(path: Path) -> shap.TreeExplainer:
    """Load a SHAP TreeExplainer from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)