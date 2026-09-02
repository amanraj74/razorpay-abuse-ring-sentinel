# Drift Report — Abuse-Ring Sentinel

Population Stability Index + Kolmogorov-Smirnov on top 10 features.

| Feature | PSI | KS p-value | Drift Alert |
|---|---|---|---|
| `node_pagerank` | 0.0035 | 0.5566 | no |
| `amount_log` | 0.0019 | 0.1572 | no |
| `customer_avg_amount_30d` | 0.0076 | 0.0000 | YES |
| `amount_bucket` | 0.0011 | 0.7588 | no |
| `node_degree` | 0.0029 | 1.0000 | no |
| `hour_of_day` | 0.0127 | 0.5257 | no |
| `is_sub_threshold` | 0.0002 | 1.0000 | no |
| `device_sharing_count` | 0.0117 | 1.0000 | no |
| `node_betweenness_centrality` | 0.0010 | 0.4523 | no |
| `is_night` | 0.0018 | 0.9986 | no |

**1/10 features show drift (PSI > 0.25 or KS p < 0.01)**
