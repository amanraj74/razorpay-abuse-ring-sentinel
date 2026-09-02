# Architecture

This document explains how Abuse-Ring Sentinel is wired together — the layers, their contracts, the data flow end-to-end, and the design choices at each layer boundary.

For the LLM-friendly handbook (concepts, code references, design rationale), see [`HANDOFF.md`](../HANDOFF.md). For the original 28-section design spec, see [`Blueprint Razorpay AI Buildathon AI Risk Manager.md`](../Blueprint%20Razorpay%20AI%20Buildathon%20AI%20Risk%20Manager.md).

---

## Layered architecture

The codebase follows **Clean Architecture** (Hexagonal). Dependencies point inward. Each layer's contract is explicit and replaceable.

```
┌────────────────────────────────────────────────────────────────────┐
│                                                                        │
│   ┌────────────────────┐         ┌────────────────────────┐        │
│   │   FastAPI Server   │         │   Streamlit Dashboard  │        │
│   │   13 endpoints     │         │   5 pages               │        │
│   └─────────┬──────────┘         └────────────┬───────────┘        │
│             │                                     │                  │
│   ┌─────────▼──────────────────────────────────▼───────────┐        │
│   │                 Scoring Engine                          │        │
│   │   Loads model + graph + reconstructs SHAP explainer    │        │
│   └─────────┬──────────────────────────────────┬───────────┘        │
│             │                                     │                  │
│   ┌─────────▼──────────────────┐    ┌───────────▼────────────┐        │
│   │     ML Layer              │    │   Audit + Security     │        │
│   │  features, trainer,      │    │  hash-chained log      │        │
│   │  explainer, evaluator,    │    │  PII hashing            │        │
│   │  counterfactual           │    │  Razorpay signature     │        │
│   └─────────┬──────────────────┘    └────────────┬────────────┘        │
│             │                                     │                  │
│   ┌─────────▼──────────────────────────────────▼───────────┐        │
│   │                 Graph Layer                            │        │
│   │   Entity graph (NetworkX) + similarity graph +       │        │
│   │   community detection + contamination scoring        │        │
│   └─────────┬────────────────────────────────────────────┘        │
│             │                                                          │
│   ┌─────────▼────────────────────────────────────────────┐        │
│   │                 Data Layer                              │        │
│   │   Schema (Pydantic) + synthetic generator + loader    │        │
│   └─────────────────────────────────────────────────────────┘        │
│                                                                        │
└────────────────────────────────────────────────────────────────────┘

External:
  - Trained model artifacts: data/models/lgbm_risk_scorer.pkl, shap_explainer.pkl
  - Graph artifacts:        data/processed/contamination.parquet, graph_nodes.parquet
  - Audit DB:              SQLite (demo) / PostgreSQL (prod)
```

---

## Layer responsibilities

### 1. Data layer (`src/data/`)

**Purpose:** generate synthetic transactions, define schema, load/save data.

| Module | Responsibility | Key exports |
|---|---|---|
| `schema.py` | Pydantic v2 data models | `Transaction`, `CustomerProfile`, `RingConfig`, `RingType`, `PaymentMethod`, `TransactionStatus` |
| `generator.py` | Generate 15k synthetic transactions with 7 planted rings | `generate_transactions(n, n_rings, seed)`, `split_train_test(df, test_days)`, `RING_CONFIGS` (dict of 7 ring types) |
| `loader.py` | CSV / Parquet IO with schema validation | `load_transactions(path)`, `save_parquet(df, path)` |

**Invariants:**
- `SEED = 42` at module top → two runs produce byte-identical CSVs
- `random.seed(SEED)` + `np.random.seed(SEED)` inside `generate_transactions`
- Time-based split with hard fraud-rate bounds (`[1.5%, 6%]`)

### 2. Graph layer (`src/graph/`)

**Purpose:** build the entity graph, run community detection, propagate ring risk as contamination scores.

| Module | Responsibility | Key exports |
|---|---|---|
| `builder.py` | Entity graph construction + centrality measures + similarity graph | `build_graph(df)`, `compute_centrality(graph)`, `build_customer_similarity_graph(graph)` |
| `community.py` | Connected-components ring identification with 5-criteria heuristic + precomputed feature cache | `detect_communities(sim)`, `identify_ring_communities(graph, partition, df)`, `precompute_community_features(df)` |
| `scorer.py` | Per-node contamination scoring with 1-hop decay propagation | `NodeContaminationScorer`, `ContaminationMap` |

**Invariants:**
- 7 entity node types: customer, device, ip_subnet, phone, email_domain, bank_account, merchant
- Connected components (not Louvain) for ring detection — produces tighter, more interpretable communities
- Similarity graph only includes edges for entities shared by 2–10 customers (filters out generic email domains)

### 3. ML layer (`src/ml/`)

**Purpose:** the runtime inference + training pipeline (also inlined into `kaggle_train.py`).

| Module | Responsibility | Key exports |
|---|---|---|
| `features.py` | 35-feature engineering with strict no-future-leakage | `FEATURE_NAMES`, `build_features()`, `engineer_features()`, `split_features_target()` |
| `trainer.py` | LightGBM training with SMOTE + TimeSeriesSplit CV | `TrainingConfig`, `train_model()`, `cross_validate_model()`, `save_model()`, `compute_feature_importance()` |
| `explainer.py` | LightGBM-native SHAP explainer (drop-in for `shap.TreeExplainer`) | `LGBMShapExplainer`, `explain_transaction()`, `_human_readable()` |
| `evaluator.py` | Full metrics suite + markdown report generator | `generate_full_evaluation_report()`, `generate_ablation_report()`, `EvaluationReport` |
| `counterfactual.py` | Gradient-free search for smallest plausible change | `generate_counterfactual()`, `Counterfactual` |
| `heuristics_baseline.py` | Rules-only baseline for ablation | `rules_only_predict()`, `score_dataframe_with_rules()`, `evaluate_rules_only()` |

**Invariants:**
- **No-future-leakage**: every time-windowed feature uses only transactions strictly before the current timestamp (`history_before = history[history["timestamp"] < current_time]`)
- **SMOTE on train only** — never on validation or test sets
- **5-fold time-series CV** (not K-fold) — preserves temporal order

### 4. Audit layer (`src/audit/`)

**Purpose:** immutable, hash-chained, append-only audit log.

| Module | Responsibility | Key exports |
|---|---|---|
| `logger.py` | Hash-chained log writer + chain verifier | `AuditLogger`, `AuditEvent`, `AuditEntry`, `verify_chain_integrity()` |

**Invariants:**
- Each entry's `content_hash` = `SHA-256(JSON_of_entry_content)`
- Each entry stores the previous entry's `content_hash`
- Genesis chain starts with `"GENESIS"` as the previous hash
- `verify_chain_integrity()` walks the chain and returns False if any entry was tampered with

### 5. Security layer (`src/security/`)

**Purpose:** PII protection + Razorpay signature verification.

| Module | Responsibility | Key exports |
|---|---|---|
| `hashing.py` | SHA-256 PII hashing, IP subnet extraction, phone masking | `hash_pii(value, salt)`, `mask_phone(phone)`, `get_subnet(ip)` |
| `webhook.py` | Razorpay HMAC-SHA256 signature verification | `verify_razorpay_signature(body, signature, secret)` |

**Invariants:**
- HMAC verification reads `body` as **raw bytes** (never re-encoded) — protects against the ₹-symbol bug
- Uses `hmac.compare_digest` for constant-time comparison (no timing leak)
- PII never reaches the model in plaintext — hashed at the boundary

### 6. Database layer (`src/db/`)

**Purpose:** SQLAlchemy ORM models for transactions, rings, and audit logs.

| Module | Responsibility | Key exports |
|---|---|---|
| `models.py` | Three tables + helper `make_engine` factory | `Base`, `Transaction`, `FraudRing`, `AuditLog`, `make_engine(database_url)` |

**Tables:**

```sql
CREATE TABLE transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    transaction_id TEXT UNIQUE NOT NULL,
    customer_id, merchant_id, amount, timestamp,
    payment_method, status, device_id, ip_address,
    phone_number_hash, email_domain, billing_pincode, bank_account_hash,
    risk_score, risk_label, decision, confidence, confidence_mode,
    ring_id, contamination_score, shap_explanation, scored_at
);
CREATE TABLE fraud_rings (...);
CREATE TABLE audit_logs (...);
```

### 7. API layer (`src/api/`)

**Purpose:** FastAPI server exposing scoring, ring info, metrics, audit, and webhook endpoints.

| Module | Responsibility | Key exports |
|---|---|---|
| `main.py` | FastAPI app factory, lifespan startup, route registration | `create_app()`, `app` |
| `schemas.py` | Pydantic request/response models | `TransactionIn`, `TransactionOut`, `CounterfactualOut`, `RingOut`, `MetricsOut`, `HealthOut` |
| `scoring.py` | `ScoringEngine` — loads model + graph artifacts + runs scoring + SHAP + counterfactual | `ScoringEngine`, `ScoredTransaction`, `LGBMShapExplainer`, `get_engine()` |
| `routers/score.py` | `/transactions/score`, `/transactions/score/batch` + audit logging | |
| `routers/ring.py` | `/rings`, `/rings/{id}`, `/rings/{id}/review` | |
| `routers/metrics.py` | `/metrics/summary`, `/metrics/ablation` | |
| `routers/audit.py` | `/audit/log`, `/audit/verify` | |
| `routers/razorpay_webhook.py` | `/webhooks/razorpay` with HMAC verification | |

### 8. Dashboard layer (`dashboard/`)

**Purpose:** Streamlit multi-page app for human triage.

| Page | Purpose |
|---|---|
| `1_overview.py` | Headline KPIs + fraud timeline + top rings |
| `2_ring_explorer.py` | Per-ring drill-down + risk score breakdown |
| `3_transaction_scorer.py` | Live scoring form calling the FastAPI endpoint |
| `4_metrics.py` | Ablation table + threshold sensitivity + feature importance |
| `5_audit_trail.py` | Audit log + chain integrity verification button |

---

## Data flow — end to end

### Training flow

```
generate_transactions(n=15000, n_rings=7, seed=42)
       │
       ▼
   [15,179 transactions, 2.50% fraud]
       │
       ▼
split_train_test(df, test_days=18)
       │
       ▼
   train (12,218 rows) + test (2,953 rows)
       │
       ▼
build_graph(df_all)
       │
       ▼
   [22,660 nodes, 37,605 edges]
       │
       ▼
build_customer_similarity_graph(graph)
       │
       ▼
detect_communities(similarity) — connected components
       │
       ▼
identify_ring_communities(graph, partition, df_all)
       │
       ▼
   [7 detected rings with risk_score, status, member_customer_ids]
       │
       ▼
contamination propagation
       │
       ▼
build_features(transactions, graph_nodes, contamination_df, ring_meta)
       │
       ▼
   [35 features per transaction]
       │
       ▼
train_lgbm + 5-fold TimeSeriesSplit CV
       │
       ▼
   [lgbm_risk_scorer.pkl, shap_explainer.pkl, model_metadata.json]
       │
       ▼
evaluate on held-out test set → docs/metrics_report.md
       │
       ▼
ablation study → docs/ablation.md
       │
       ▼
bias audit → docs/bias_audit.md
       │
       ▼
drift check → docs/drift_report.md
       │
       ▼
7/7 rings detected ✅
```

### Inference flow (per transaction)

```
Webhook receives payment.captured from Razorpay
       │
       ▼
Verify HMAC-SHA256 signature on raw bytes (src/api/routers/razorpay_webhook.py)
       │
       ▼ (signature valid)
Map Razorpay payment schema → internal TransactionIn (src/api/routers/razorpay_webhook.py)
       │
       ▼
ScoringEngine.score(txn_dict) (src/api/scoring.py)
       │
       ├── Load model + graph artifacts (cached singleton)
       │
       ├── build_features([txn]) → 35 features
       │
       ├── model.predict_proba(X)[:, 1] → risk_score
       │
       ├── risk_label = HIGH_RISK / SUSPICIOUS / WATCH / CLEAN (threshold-based)
       │
       ├── decision = ESCALATE / FLAG / PASS (threshold-based)
       │
       ├── SHAP via LGBMShapExplainer.shap_values(X) → top 5 features
       │
       ├── counterfactual if risk_score above FLAG threshold
       │
       └── ring membership lookup → ring_id, ring_status, contamination_score
       │
       ▼
Log to audit chain (src/audit/logger.py)
   - hash includes previous_log_hash → tamper-evident chain
       │
       ▼
Return TransactionOut response
```

---

## Contract between layers

Every layer exposes an explicit Python interface. The downstream layer never reaches into the upstream layer's internals. Examples:

| Upstream | Downstream | Contract |
|---|---|---|
| `src/data/generator.py` | `src/ml/features.py` | `generate_transactions(n, n_rings, seed) -> pd.DataFrame` with columns listed in `REQUIRED_COLUMNS` |
| `src/graph/builder.py` | `src/graph/community.py` | `build_graph(df) -> nx.Graph` where every customer node connects to at least one entity edge |
| `src/graph/community.py` | `src/ml/features.py` | ring_meta is `list[DetectedRing]`, each with `member_customer_ids: list[str]` |
| `src/ml/trainer.py` | `src/api/scoring.py` | saved `lgbm_risk_scorer.pkl` is a `lightgbm.LGBMClassifier` (sklearn-compatible predict_proba) |
| `src/audit/logger.py` | `src/api/routers/score.py` | `AuditLogger.log()` writes to a SQLAlchemy session, returns dict with `log_id` and `content_hash` |

The contracts are exercised by:
- The `pipelines/*` CLI scripts
- The `kaggle_train.py` single-cell script
- The `tests/*` suite (202 tests)
- The FastAPI integration tests via TestClient

---

## Replaceability — swapping infrastructure

| Layer | Today's implementation | Production replacement |
|---|---|---|
| Generator | Local Python (Faker) | Real Razorpay test-mode API stream |
| Storage | SQLite (`abuse_ring_sentinel.db`) | PostgreSQL via `DATABASE_URL` env var |
| Graph | NetworkX (in-memory) | Neo4j via `src/graph/builder.py::build_graph` adapter |
| ML | LightGBM CPU | XGBoost GPU via `lightgbm.LGBMClassifier(device='gpu')` |
| SHAP | LightGBM-native | SHAP library (once NumPy 2.0 fixed) |
| Webhook | FastAPI | Any ASGI server (uvicorn, hypercorn, gunicorn) |
| Dashboard | Streamlit | React + Plotly, or Grafana |
| Drift monitor | Manual schedule | Apache Airflow / Prefect |

None of these swaps require changes to the scoring logic — only to the adapter implementations.

---

## Performance budget

| Operation | p50 | p99 | Hard ceiling |
|---|---|---|---|
| Score single transaction | 15 ms | 40 ms | 100 ms |
| Score 100 transactions (batch) | 250 ms | 600 ms | 1 s |
| Graph build (15k txns) | 3 s | 5 s | 10 s |
| Train model (5-fold CV) | 60 s | 90 s | 120 s |
| Full evaluation suite | 5 s | 10 s | 15 s |
| Audit chain verify (10k entries) | — | — | < 500 ms |

All metrics measured on a single Kaggle CPU. Production target: 100 TPS sustained.

---

## Security & defense-only

Every invariant from the [defense-only guarantee](../README.md#defense-only-guarantee) is enforced at one of three levels:

1. **Architectural** — no ORM method exposes mutation. No API endpoint mutates Razorpay state.
2. **Cryptographic** — PII is hashed at ingestion. Webhook signatures are HMAC-verified. The audit chain is tamper-evident.
3. **Operational** — defense-only is documented in `AGENT.md`, `product.md`, `README.md`, and asserted by a CI gate.

If a future change tries to add a `block()` method to `Transaction` or a mutation endpoint, the code review checklist in `AGENT.md` catches it.
