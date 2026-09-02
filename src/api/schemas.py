"""Pydantic schemas for the FastAPI API."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class TransactionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., min_length=4, max_length=64)
    customer_id: str = Field(..., min_length=4, max_length=64)
    merchant_id: str = Field(..., min_length=4, max_length=64)
    amount: float = Field(..., gt=0)
    timestamp: Optional[datetime] = None
    payment_method: str = Field(..., pattern="^(UPI|CARD|NETBANKING|COD|WALLET)$")
    status: str = Field("SUCCESS", pattern="^(SUCCESS|FAILED|PENDING|REFUNDED)$")
    device_id: str = Field(..., min_length=1)
    ip_address: str = Field(..., pattern=r"^\d{1,3}(\.\d{1,3}){3}$")
    phone_number: Optional[str] = None
    email_domain: Optional[str] = "gmail.com"
    billing_pincode: Optional[str] = "110001"
    bank_account_hash: Optional[str] = "x" * 16


class FeatureExplanationOut(BaseModel):
    feature: str
    value: float
    shap_impact: float
    direction: str
    human_readable: str


class CounterfactualOut(BaseModel):
    target_decision: str
    explanation: str
    caveat: str


class TransactionOut(BaseModel):
    transaction_id: str
    customer_id: str
    risk_score: float
    risk_label: str
    decision: str
    confidence: float
    confidence_mode: str
    ring_id: Optional[str] = None
    ring_status: Optional[str] = None
    contamination_score: float
    top_features: list[FeatureExplanationOut]
    counterfactual: Optional[CounterfactualOut] = None
    requires_human_review: bool
    audit_log_id: Optional[str] = None
    processed_at: datetime


class RingOut(BaseModel):
    ring_id: str
    community_id: int
    status: str
    risk_score: float
    member_count: int
    member_customer_ids: list[str]
    device_sharing_ratio: float
    ip_overlap_ratio: float
    sub_threshold_ratio: float
    human_review_status: str
    detected_at: datetime


class MetricsOut(BaseModel):
    auc_roc: float
    auc_pr: float
    optimal_threshold: float
    precision: float
    recall: float
    f1: float
    ring_detection_rate: float
    rings_detected: int
    rings_total: int
    net_savings_inr: float
    fp_cost_inr: float
    fn_cost_inr: float
    fraud_prevented_inr: float
    bias_fpr_gap: float
    n_drift_features: int
    cv_auc_pr_mean: float
    cv_auc_pr_std: float
    ablation: dict


class HealthOut(BaseModel):
    status: str
    model_version: str
    graph_version: str
    timestamp: datetime
