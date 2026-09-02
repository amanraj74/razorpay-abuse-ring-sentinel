# Ablation Study — Abuse-Ring Sentinel

5 model variants trained on the same data, evaluated on the same held-out test set.
Each variant uses its OPTIMAL F1 threshold (not a fixed 0.5).

## Variants

| # | Variant | Description |
|---|---------|-------------|
| A | Rules only | Hand-coded heuristics — the system we're replacing |
| B | ML — behavioural only | 17 behavioural/velocity/network features, no graph |
| C | ML — graph only | 9 graph features only (contamination, centrality, ring) |
| D | **ML — full (ours)** | All 35 features |

## Results (each at its optimal threshold)

| Variant | Threshold | Precision | Recall | F1 | AUC-PR | FPR | Net Savings (₹) |
|---|---|---|---|---|---|---|---|
| A. Rules only | 0.510 | 0.032 | 0.072 | 0.044 | 0.028 | 0.063 | ₹-265,902 |
| B. ML — behavioural only | 0.180 | 1.000 | 0.578 | 0.733 | 0.603 | 0.000 | ₹381,365 |
| C. ML — graph only | 0.220 | 0.310 | 0.976 | 0.471 | 0.746 | 0.062 | ₹727,646 |
| D. ML — full (ours) | 0.900 | 0.839 | 0.880 | 0.859 | 0.925 | 0.005 | ₹704,881 |

**A→D uplift**: F1 +0.815, AUC-PR +0.897

## What the ablation answers

1. **Does graph help?** B→D uplift should be largest on the 3 adversarial rings.
2. **Does behavioural help?** C→D uplift should show on rings designed to age cleanly.
3. **Are we better than rules?** A→D uplift is the headline ROI proof.
4. **Each layer pays for itself.** If B and C are both significantly worse than D,
   both layers are doing real work.
