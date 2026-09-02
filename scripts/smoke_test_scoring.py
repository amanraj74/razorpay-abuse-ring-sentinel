"""Quick smoke test: load model, score full test set, show aggregate stats."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.api.scoring import get_engine
from src.ml.features import FEATURE_NAMES, build_features


engine = get_engine()
print("Model:", engine.model_version, "| Threshold:", engine.threshold)
print()

test_df = pd.read_parquet(Path(__file__).resolve().parents[1] / "data" / "test_set" / "test_transactions.parquet")
print(f"Test: {len(test_df)} rows, {int(test_df['is_fraud'].sum())} fraud")

features_df = build_features(
    test_df,
    engine.graph_nodes,
    engine.contamination_df,
    engine._flatten_rings(),
)
X = features_df[FEATURE_NAMES].astype(float).to_numpy()
y_proba = engine.model.predict_proba(X)[:, 1]
y_true = features_df["is_fraud"].to_numpy()

fraud_mask = y_true == 1
legit_mask = y_true == 0

print()
print(f"Fraud transactions:")
print(f"  mean risk:   {y_proba[fraud_mask].mean():.4f}")
print(f"  median risk: {np.median(y_proba[fraud_mask]):.4f}")
print(f"  max risk:    {y_proba[fraud_mask].max():.4f}")
print(f"  >= 0.5 (FLAG):  {int((y_proba[fraud_mask] >= 0.5).sum())}/{fraud_mask.sum()}")
print(f"  >= 0.9 (ESC):   {int((y_proba[fraud_mask] >= 0.9).sum())}/{fraud_mask.sum()}")

print()
print(f"Legit transactions:")
print(f"  mean risk:   {y_proba[legit_mask].mean():.4f}")
print(f"  median risk: {np.median(y_proba[legit_mask]):.4f}")
print(f"  max risk:    {y_proba[legit_mask].max():.4f}")
print(f"  >= 0.5 (FLAG):  {int((y_proba[legit_mask] >= 0.5).sum())}/{legit_mask.sum()}")
print(f"  >= 0.9 (ESC):   {int((y_proba[legit_mask] >= 0.9).sum())}/{legit_mask.sum()}")

from sklearn.metrics import roc_auc_score, average_precision_score
auc = roc_auc_score(y_true, y_proba)
ap = average_precision_score(y_true, y_proba)
print()
print(f"AUC-ROC: {auc:.4f}")
print(f"AUC-PR:  {ap:.4f}")
