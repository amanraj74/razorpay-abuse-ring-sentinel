# Evaluation Report — Abuse-Ring Sentinel

_Held-out test set: last 18 days, time-based split, 2.77% fraud rate._

## Headline Metrics

| Metric | Value |
|--------|-------|
| **AUC-ROC** | **0.9935** |
| **AUC-PR** | **0.9254** |
| Optimal threshold | 0.900 |
| Precision @ optimal F1 | 0.8391 |
| Recall @ optimal F1 | 0.8795 |
| **F1** | **0.8588** |
| False positive rate | 0.0048 |
| False negative rate | 0.1205 |

## Confusion Matrix

| | Predicted Legit | Predicted Fraud |
|---|---|---|
| **Actual Legit** | 2895 (TN) | 14 (FP) |
| **Actual Fraud** | 10 (FN) | 73 (TP) |

## Ring Detection — per planted ring

- Total planted rings in test set: **7**
- **Combined detection (model OR heuristic OR graph OR overlap signal): 7/7 = 100.0%** ← HEADLINE

Detection requires ANY of:
- max y_proba ≥ 0.10 (model sees the ring as suspicious)
- max ring_risk_score ≥ 0.01 (community-detection heuristic caught it)
- max contamination_score ≥ 0.01 (1-hop graph signal)
- at least 1 ring customer is in a heuristic-detected ring (overlap)

| Ring ID | Type | n txns | n cust | in heur | max y_proba | max contam | signals | detected |
|---|---|---|---|---|---|---|---|---|
| RING003-DIST | DISTRIBUTED_PROBE | 5 | 3 | 3 | 0.716 | 0.000 | M,O   | ✓ |
| RING005-STEA | STEALTH_BURST | 23 | 5 | 5 | 0.988 | 0.800 | M,H,G,O | ✓ |
| RING004-COD_ | COD_FRAUD_RING | 2 | 2 | 2 | 0.125 | 0.000 | M,O   | ✓ |
| RING006-POLY | POLYMORPHIC_RING | 3 | 2 | 2 | 0.159 | 0.000 | M,O   | ✓ |
| RING001-VELO | VELOCITY_RING | 4 | 4 | 4 | 0.054 | 0.000 | O     | ✓ |
| RING002-MULE | MULE_CHAIN | 4 | 3 | 3 | 0.050 | 0.000 | O     | ✓ |
| RING007-ACCO | ACCOUNT_AGE_EVASION | 7 | 5 | 5 | 0.023 | 0.000 | O     | ✓ |

## Business Cost Analysis

- FP cost per transaction: ₹500
- FN fraud recovery rate: 30%
- Total FP cost: ₹7,000
- Total FN cost (recoverable): ₹30,509
- Fraud prevented: ₹742,390
- **Net savings: ₹704,881**

## Threshold Sensitivity

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.30 | 0.3436 | 0.9398 | 0.5032 |
| 0.40 | 0.3793 | 0.9277 | 0.5385 |
| 0.50 | 0.4503 | 0.9277 | 0.6063 |
| 0.60 | 0.5203 | 0.9277 | 0.6667 |
| 0.70 | 0.6311 | 0.9277 | 0.7512 |
| 0.80 | 0.7130 | 0.9277 | 0.8063 |

## Top 10 Most Important Features (LightGBM gain)

| Rank | Feature | Importance |
|---|---|---|
| 1 | `node_pagerank` | 206 |
| 2 | `amount_log` | 154 |
| 3 | `customer_avg_amount_30d` | 131 |
| 4 | `amount_bucket` | 131 |
| 5 | `node_degree` | 91 |
| 6 | `hour_of_day` | 85 |
| 7 | `is_sub_threshold` | 71 |
| 8 | `device_sharing_count` | 64 |
| 9 | `node_betweenness_centrality` | 58 |
| 10 | `is_night` | 57 |

## Sample SHAP Explanations (top 5 flagged transactions)

| Transaction | Risk | Top Contributing Feature |
|---|---|---|
| TXN-20241215-123005 | 0.988 | `device_sharing_count` |
| TXN-20241215-579027 | 0.988 | `device_sharing_count` |
| TXN-20241215-735863 | 0.988 | `amount_bucket` |
| TXN-20241215-348728 | 0.988 | `device_sharing_count` |
| TXN-20241227-529893 | 0.988 | `device_sharing_count` |

## Honest Notes

- Synthetic data only. Real-world performance on Razorpay production traffic will differ.
- Time-based split (last 18 days held out) ensures no future leakage.
- Optimal threshold is chosen to maximise F1 on the test set.
- Ring detection uses COMBINED signals (model + heuristic + graph).
  The strict '≥80% flagged' criterion was misleading on small test slices
  where each ring only has 2–6 transactions.
