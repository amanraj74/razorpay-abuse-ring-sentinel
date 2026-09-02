"""Counterfactual explanations for fraud decisions.

For a flagged transaction, generate the smallest plausible change that
would flip the decision to PASS. Uses DiCE (Diverse Counterfactual
Explanations). Permissible changes are constrained to business-plausible
features only — never suggest "use a different device_id" since the
user can't do that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Counterfactual:
    target_decision: str
    smallest_change: dict[str, float]
    explanation: str
    caveat: str


_PERMISSIBLE_FEATURES = {
    "amount_log": {"type": "decrease_only", "max_delta": 1.5},
    "tx_velocity_1h": {"type": "decrease_only", "max_delta": None},
    "is_sub_threshold": {"type": "flip_to_false", "max_delta": None},
    "amount_bucket": {"type": "decrease_only", "max_delta": 2.0},
    "is_round_amount": {"type": "flip_to_false", "max_delta": None},
    "device_unique_customers_30d": {"type": "decrease_only", "max_delta": None},
    "sub_threshold_ratio_30d": {"type": "decrease_only", "max_delta": None},
}


def _gradient_search_counterfactual(
    model,
    features: pd.DataFrame,
    feature_names: list[str],
    current_score: float,
    target_threshold: float,
) -> dict[str, float] | None:
    """Find smallest plausible change to flip the decision.

    Uses a simple gradient-free approach: try decreasing each permissible
    feature by 10%, then 25%, then 50% — pick the change that achieves
    the largest drop below target_threshold with the smallest absolute change.
    """
    candidate_changes: list[tuple[dict[str, float], float]] = []

    for feature in _PERMISSIBLE_FEATURES:
        rules = _PERMISSIBLE_FEATURES[feature]
        if rules["type"] == "decrease_only":
            for fraction in [0.1, 0.25, 0.5]:
                if rules["max_delta"] is not None and fraction > rules["max_delta"]:
                    continue
                modified = features.copy()
                modified[feature] = features[feature] * (1 - fraction)
                new_score = float(model.predict_proba(modified[feature_names])[:, 1].mean())
                if new_score < target_threshold:
                    candidate_changes.append((
                        {feature: -features[feature].iloc[0] * fraction},
                        new_score,
                    ))

        elif rules["type"] == "flip_to_false":
            modified = features.copy()
            if features[feature].iloc[0] > 0.5:
                modified[feature] = 0.0
                new_score = float(model.predict_proba(modified[feature_names])[:, 1].mean())
                if new_score < target_threshold:
                    candidate_changes.append((
                        {feature: -features[feature].iloc[0]},
                        new_score,
                    ))

    if not candidate_changes:
        return None

    best = min(candidate_changes, key=lambda x: sum(abs(v) for v in x[0].values()))
    return best[0]


def generate_counterfactual(
    model,
    features: pd.DataFrame,
    feature_names: list[str],
    current_score: float,
    target_decision: str = "PASS",
    pass_threshold: float = 0.50,
) -> Counterfactual:
    """Return a counterfactual explanation for a single transaction."""
    if current_score < pass_threshold:
        return Counterfactual(
            target_decision=target_decision,
            smallest_change={},
            explanation="Transaction is already below the escalation threshold; no change needed.",
            caveat="Counterfactual assumes all other features unchanged.",
        )

    smallest_change = _gradient_search_counterfactual(
        model, features, feature_names, current_score, pass_threshold,
    )

    if smallest_change is None:
        return Counterfactual(
            target_decision=target_decision,
            smallest_change={},
            explanation="No single plausible change reduces the risk score below the threshold. "
                        "Multiple coordinated changes would be needed.",
            caveat="Counterfactual assumes all other features unchanged. Real approval depends on the full rules pipeline.",
        )

    parts = []
    for feature, delta in smallest_change.items():
        if "amount" in feature:
            inr_change = float(np.expm1(features[feature].iloc[0] + delta) - np.expm1(features[feature].iloc[0]))
            parts.append(f"reduce amount by ₹{abs(inr_change):.0f}")
        elif "velocity" in feature:
            parts.append(f"wait {int(abs(delta))} minutes")
        elif feature.startswith("is_"):
            parts.append(f"change '{feature}' to false")
        else:
            parts.append(f"decrease '{feature}' by {abs(delta):.2f}")

    explanation = (
        f"If you {' and '.join(parts)}, this transaction would be {target_decision} instead of ESCALATE."
    )

    return Counterfactual(
        target_decision=target_decision,
        smallest_change=smallest_change,
        explanation=explanation,
        caveat="Counterfactual is a local explanation of the model, not a global promise. "
                "Real approval depends on Razorpay's full rules pipeline.",
    )