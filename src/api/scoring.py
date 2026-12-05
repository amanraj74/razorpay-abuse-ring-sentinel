"""Scoring engine — loads the trained model and scores transactions.

This module is the runtime side of the project. It loads the LightGBM
model + the LightGBM-native SHAP explainer, builds the same 35 features
as the Kaggle training pipeline, and returns risk score + decision +
SHAP explanation + counterfactual for any incoming transaction.

The SHAP explainer is reconstructed from the model at load time (using
LightGBM's built-in pred_contrib=True) so the pickle contains only the
model — no class references to break across environments.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.config import PROJECT_ROOT, settings
from src.ml.counterfactual import Counterfactual, generate_counterfactual
from src.ml.features import FEATURE_NAMES, build_features
from src.security.hashing import get_subnet, hash_pii, mask_phone


@dataclass
class ScoredTransaction:
    transaction_id: str
    customer_id: str
    risk_score: float
    risk_label: str
    decision: str
    confidence: float
    confidence_mode: str
    ring_id: str | None
    ring_status: str | None
    contamination_score: float
    top_features: list[dict] = field(default_factory=list)
    counterfactual: dict | None = None
    requires_human_review: bool = False


class LGBMShapExplainer:
    """LightGBM-native SHAP explainer.

    Drop-in replacement for shap.TreeExplainer. Uses LightGBM's built-in
    pred_contrib=True (same algorithm SHAP wraps internally) but doesn't
    depend on the SHAP library, which breaks on NumPy 2.0.
    """

    def __init__(self, model: lgb.LGBMClassifier, expected_value: float) -> None:
        self.model = model
        self.expected_value = float(expected_value)

    def shap_values(self, X):
        result = self.model.predict(X, pred_contrib=True)
        if result.ndim == 3:
            result = result[:, :, 1]
        return result[:, :-1]


class ScoringEngine:
    """Wraps the trained model + graph artifacts + SHAP explainer."""

    def __init__(self, model_dir: Path | None = None) -> None:
        model_dir = model_dir or (PROJECT_ROOT / "data" / "models")
        with open(model_dir / "lgbm_risk_scorer.pkl", "rb") as f:
            self.model = pickle.load(f)
        with open(model_dir / "model_metadata.json") as f:
            self.metadata = json.load(f)

        self.expected_value = self.metadata["shap_explainer"]["expected_value"]
        self.model_version = self.metadata["model_version"]
        self.threshold = self.metadata["metrics"]["optimal_threshold"]

        self.explainer = LGBMShapExplainer(self.model, self.expected_value)

        self._load_graph_artifacts(model_dir.parent / "processed")

    def _load_graph_artifacts(self, proc_dir: Path) -> None:
        self.contamination_df = pd.read_parquet(proc_dir / "contamination.parquet")
        self.contamination = dict(zip(
            self.contamination_df["node_id"].astype(str),
            self.contamination_df["contamination_score"].astype(float),
        ))
        self.graph_nodes = pd.read_parquet(proc_dir / "graph_nodes.parquet")
        self.node_info = {str(r["node_id"]): r.to_dict() for _, r in self.graph_nodes.iterrows()}

        rings_path = proc_dir / "detected_rings.json"
        rings_raw = json.loads(rings_path.read_text()) if rings_path.exists() else []
        self.cust_ring: dict[str, dict[str, float]] = {}
        for r in rings_raw:
            for cid in r.get("member_customer_ids", []):
                self.cust_ring[cid] = {
                    "risk_score": float(r.get("risk_score", 0.0)),
                    "size": float(len(r.get("member_customer_ids", []))),
                    "status": r.get("status", "WATCH"),
                    "ring_id": r.get("ring_id", ""),
                }

    def score(
        self,
        transaction: dict,
        ring_id_hint: str | None = None,
    ) -> ScoredTransaction:
        """Score a single transaction. Returns risk score, decision, and explanation."""
        cust_ring_lookup = self.cust_ring

        raw_ts = transaction.get("timestamp")
        if raw_ts is None or pd.isna(raw_ts) or raw_ts == "":
            ts = pd.Timestamp(datetime.utcnow().isoformat())
        else:
            ts = pd.Timestamp(raw_ts)
            if pd.isna(ts):
                ts = pd.Timestamp(datetime.utcnow().isoformat())

        txn_df = pd.DataFrame([{
            "transaction_id": transaction["transaction_id"],
            "customer_id": transaction["customer_id"],
            "merchant_id": transaction["merchant_id"],
            "amount": float(transaction["amount"]),
            "timestamp": ts,
            "payment_method": transaction["payment_method"],
            "status": transaction.get("status", "SUCCESS"),
            "device_id": transaction["device_id"],
            "ip_address": transaction["ip_address"],
            "phone_number": transaction.get("phone_number", ""),
            "email_domain": transaction.get("email_domain", "gmail.com"),
            "billing_pincode": transaction.get("billing_pincode", "110001"),
            "bank_account_hash": transaction.get("bank_account_hash", "x" * 16),
            "is_fraud": transaction.get("is_fraud", 0),
            "ring_id": ring_id_hint or transaction.get("ring_id"),
            "ring_type": transaction.get("ring_type"),
        }])

        features = build_features(
            txn_df,
            self.graph_nodes,
            self.contamination_df,
            self._flatten_rings(),
        )
        X = features[FEATURE_NAMES].astype(float).to_numpy()
        proba = float(self.model.predict_proba(X)[0, 1])

        risk_label = (
            "HIGH_RISK" if proba >= 0.75
            else "SUSPICIOUS" if proba >= 0.5
            else "WATCH" if proba >= 0.2
            else "CLEAN"
        )
        decision = (
            "ESCALATE" if proba >= self.threshold
            else "FLAG" if proba >= 0.5
            else "PASS"
        )
        requires_review = decision == "ESCALATE" or risk_label in ("HIGH_RISK", "SUSPICIOUS")

        confidence = min(1.0, abs(proba - 0.5) * 2)

        shap_vals = self.explainer.shap_values(X)[0]
        contribs = sorted(
            zip(FEATURE_NAMES, shap_vals, X[0].tolist()),
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:5]
        top_features = [
            {
                "feature": f,
                "value": float(v),
                "shap_impact": float(s),
                "direction": "increases_risk" if s > 0 else "decreases_risk",
            }
            for f, s, v in contribs
        ]

        ring_info = cust_ring_lookup.get(transaction["customer_id"], {})
        ring_id_out = ring_info.get("ring_id") or ring_id_hint
        ring_status_out = ring_info.get("status")
        contamination_score = float(self.contamination.get(f"customer:{transaction['customer_id']}", 0.0))

        counterfactual = None
        if decision in ("FLAG", "ESCALATE"):
            try:
                cf = generate_counterfactual(
                    model=self.model,
                    features=pd.DataFrame(X, columns=FEATURE_NAMES),
                    feature_names=FEATURE_NAMES,
                    current_score=proba,
                    target_decision="PASS",
                    pass_threshold=0.5,
                )
                counterfactual = {
                    "target_decision": cf.target_decision,
                    "explanation": cf.explanation,
                    "caveat": cf.caveat,
                }
            except Exception:
                pass

        return ScoredTransaction(
            transaction_id=transaction["transaction_id"],
            customer_id=transaction["customer_id"],
            risk_score=round(proba, 4),
            risk_label=risk_label,
            decision=decision,
            confidence=round(confidence, 4),
            confidence_mode="ML_MODEL",
            ring_id=ring_id_out,
            ring_status=ring_status_out,
            contamination_score=contamination_score,
            top_features=top_features,
            counterfactual=counterfactual,
            requires_human_review=requires_review,
        )

    def _flatten_rings(self) -> list[dict]:
        out = []
        for cid, info in self.cust_ring.items():
            out.append({
                "member_customer_ids": [cid],
                "risk_score": info["risk_score"],
                "status": info.get("status", "WATCH"),
                "ring_id": info.get("ring_id", ""),
            })
        return out


_singleton: ScoringEngine | None = None


def get_engine() -> ScoringEngine:
    """Lazy singleton — load model once at first call."""
    global _singleton
    if _singleton is None:
        _singleton = ScoringEngine()
    return _singleton

