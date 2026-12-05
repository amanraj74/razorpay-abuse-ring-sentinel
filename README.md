# Abuse-Ring Sentinel

**Graph-intelligence fraud ring detection for Razorpay's payment ecosystem.**

Built for the **Razorpay AI Buildathon — Track 02: AI Risk Manager**.

**Defense-only architecture:** detects coordinated fraud networks using entity-graph intelligence, a 35-feature hybrid LightGBM scorer, native TreeSHAP explanations, counterfactual hints, and a SHA-256 hash-chained audit trail — without ever mutating Razorpay payment state.

---

## Results (Held-Out 18-Day Test Set)

Evaluated on a temporal split of `15,179` synthetic transactions (`12,187` train rows at `2.43%` fraud; `2,992` test rows at `2.77%` fraud, `seed=42`):

| Metric | Value | Notes |
|---|---|---|
| **AUC-ROC** | **0.9935** | 5-fold TimeSeriesSplit CV: `0.9967 ± 0.0043` |
| **AUC-PR** | **0.9254** | 5-fold TimeSeriesSplit CV: `0.9523 ± 0.0400` |
| **F1 @ optimal threshold (`0.900`)** | **0.8588** | Precision `0.8391` · Recall `0.8795` (`73 TP`, `14 FP`, `10 FN`, `2,895 TN`) |
| **False Positive Rate** | **0.0048** | Only `14 / 2,909` legitimate test transactions escalated |
| **Ring Detection Rate** | **7 / 7 (100%)** | Combined 4-signal detection (`M / H / G / O`) across 7 planted rings |
| **Simulated Net Savings** | **₹704,881** | Synthetic test slice (`₹742,390` prevented − `₹7,000` FP − `₹30,509` FN) |
| **Bias Audit (FPR Gap)** | **0.013** | Range `[0.000, 0.013]` across pincode prefixes (passes `< 0.05` bar) |
| **Feature Drift** | **1 / 10** | `customer_avg_amount_30d` (`KS p < 0.01`); all `PSI <= 0.0127` (`< 0.25`) |

See [docs/metrics_report.md](docs/metrics_report.md), [docs/ablation.md](docs/ablation.md), [docs/bias_audit.md](docs/bias_audit.md), and [docs/drift_report.md](docs/drift_report.md) for full breakdowns.

### Ablation Study Summary

| Variant | Threshold | Precision | Recall | F1 | AUC-PR | FPR | Net Savings (₹) |
|---|---|---|---|---|---|---|---|
| A. Rules only | 0.510 | 0.032 | 0.072 | 0.044 | 0.028 | 0.063 | -₹265,902 |
| B. ML — behavioural only | 0.180 | 1.000 | 0.578 | 0.733 | 0.603 | 0.000 | ₹381,365 |
| C. ML — graph only | 0.220 | 0.310 | 0.976 | 0.471 | 0.746 | 0.062 | ₹727,646 |
| **D. ML — full (ours)** | **0.900** | **0.839** | **0.880** | **0.859** | **0.925** | **0.005** | **₹704,881** |

**A → D uplift:** F1 `+0.815`, AUC-PR `+0.897`.

---

## How It Works

Coordinated fraud rings (4–15 accounts sharing devices, IP subnets, bank accounts, or merchants) evade single-transaction rule engines by keeping individual payments small and spaced out. Abuse-Ring Sentinel scores risk across three layers:

1. **Entity-Graph & Community Intelligence (`src/graph/`)**
   - Builds a 7-entity NetworkX graph (`customer`, `device`, `ip_subnet`, `phone`, `email_domain`, `bank_account`, `merchant`).
   - Projects a rare-entity `customer ↔ customer` similarity graph (filtering generic domains/ISPs by keeping entities shared by `2–10` customers, or `3–15` for merchants).
   - Identifies candidate rings via **Connected Components** by default (`use_connected_components=True` for tight clusters, with **Louvain** option via `use_connected_components=False`), scored on a 5-criteria heuristic (minimum size, device/merchant sharing, IP overlap, hourly velocity spike, sub-threshold `₹4,500–₹4,999` / `₹9,500–₹9,999` patterns).
   - Propagates ring risk across 1-hop neighbours (`DECAY_FACTOR = 0.5`).

2. **Hybrid 35-Feature LightGBM Scorer & Explainability (`src/ml/`, `src/api/scoring.py`)**
   - Combines **35 features**: `8` behavioural (strictly `timestamp < current_time` lookback) + `9` graph + `9` transaction + `5` velocity + `4` network features.
   - Scores transactions with LightGBM (`LGBMClassifier`, trained with SMOTE on training splits only) and classifies into:
     - `PASS` (`< 0.50`)
     - `FLAG` (`0.50 – optimal_threshold`)
     - `ESCALATE` (`>= optimal_threshold`, `0.900` in shipped metadata)
   - Generates top-5 **LightGBM-native SHAP** contributions (`pred_contrib=True`) with human-readable descriptions, plus gradient-free **counterfactual explanations** for flagged/escalated transactions.

3. **Security, Auditability & Defense-Only Guarantee (`src/security/`, `src/audit/`)**
   - **No state mutation:** No endpoint blocks payments, triggers refunds, or modifies Razorpay state.
   - **Tamper-evident audit trail:** Every scoring decision is appended to a SHA-256 hash-chained SQLite/SQLAlchemy log (`GENESIS` → sequential hashes) verifiable via `GET /audit/verify` or the Audit Trail page.
   - **Webhook & PII hygiene:** Verifies `X-Razorpay-Signature` HMAC-SHA256 directly on raw request body bytes (preventing UTF-8/JSON re-serialization bugs on `₹` payloads) and masks/hashes PII (`get_subnet`, `mask_phone`, salted `hash_pii`).

Ring-level evaluation uses a **4-signal combined detector** (any signal marks a planted ring as identified):
- **M (Model):** `max(y_proba) >= 0.10`
- **H (Heuristic):** `max(ring_risk_score) >= 0.01`
- **G (Graph):** `max(contamination_score) >= 0.01`
- **O (Overlap):** at least one ring customer overlaps with a heuristic-detected ring

Architecture details: see [docs/architecture.md](docs/architecture.md) and [docs/failure_case.md](docs/failure_case.md).

---

## Quick Start

### 1. Clone & Configure Environment

```bash
git clone https://github.com/amanraj74/razorpay-abuse-ring-sentinel.git
cd razorpay-abuse-ring-sentinel

# Copy environment template
cp .env.example .env

# Install runtime dependencies (Python 3.10–3.11+ supported; 3.11+ recommended)
pip install -r requirements.txt
```

### 2. Populate Model & Graph Artifacts

Pre-trained binary artifacts (`data/models/*.pkl`, `data/processed/*.parquet`, `data/test_set/*.parquet`) are excluded by `.gitignore` to keep the repository lightweight. Populate them before starting the server using **one** of these options:

- **Option A — Run the self-contained training notebook/script (`kaggle_train.py`):**
  Produces `kaggle_results.zip` (all data, graph parquets, trained LightGBM model, metadata, and markdown reports), then import into the repository:
  ```bash
  python -m scripts.copy_kaggle_artifacts --src ./kaggle_results --dst .
  ```
- **Option B — Generate synthetic data & entity graph via CLI:**
  ```bash
  python -m pipelines.generate_data --n-transactions 15000 --n-rings 7 --output-dir data/raw/
  python -m pipelines.build_graph --input data/raw/transactions.csv --output-dir data/processed/
  ```

### 3. Run the API & Dashboard

**Terminal 1 — FastAPI Backend:**
```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

**Terminal 2 — Streamlit 5-Page Dashboard:**
```bash
streamlit run dashboard/app.py --server.port 8501
```

Open:
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **API Health:** `http://127.0.0.1:8000/health`
- **Streamlit Dashboard:** `http://localhost:8501`

### 4. Docker Compose (Optional)

```bash
cp .env.example .env
docker compose up -d api dashboard db
```

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Service metadata & registered routes |
| `GET` | `/health` | Liveness check (`model_version`, `graph_version`, timestamp) |
| `GET` | `/metrics/summary` | Held-out evaluation & fairness metrics (`MetricsOut`) |
| `GET` | `/metrics/ablation` | Variant comparison table (`A` through `D`) |
| `GET` | `/rings` | List detected rings (filterable by `status`, `min_risk_score`, `limit`) |
| `GET` | `/rings/{ring_id}` | Single ring detail & shared infrastructure |
| `POST` | `/rings/{ring_id}/review` | Submit human analyst review verdict |
| `POST` | `/transactions/score` | Score a single transaction (`TransactionOut` + SHAP + counterfactual + audit log) |
| `POST` | `/transactions/score/batch` | Batch score up to 100 transactions |
| `GET` | `/audit/log` | Query hash-chained audit log entries |
| `GET` | `/audit/verify` | Cryptographically verify entire audit hash chain |
| `POST` | `/webhooks/razorpay` | Receive & verify signed Razorpay webhooks (defense-only) |

---

## Dashboard Pages

1. **Overview** (`dashboard/pages/1_overview.py`) — Headline KPIs, daily fraud timeline, ring-type distribution, and top detected rings.
2. **Ring Explorer** (`dashboard/pages/2_ring_explorer.py`) — Per-ring inspection across all 7 planted ring archetypes with `M / H / G / O` signal badges and transaction drill-down.
3. **Transaction Scorer** (`dashboard/pages/3_transaction_scorer.py`) — Interactive scoring form calling `/transactions/score` (with local `ScoringEngine` fallback), live risk verdict, SHAP top features, and counterfactual hints.
4. **Metrics** (`dashboard/pages/4_metrics.py`) — Headline metrics, 4-variant ablation comparison, Top-20 LightGBM feature importance chart, and 5-fold CV stability.
5. **Audit Trail** (`dashboard/pages/5_audit_trail.py`) — Filterable SQLite audit log browser with one-click SHA-256 chain integrity verification.

---

## Repository Structure

```text
.
├── README.md                  # Public overview, results, setup, API & UI reference
├── LICENSE                    # MIT
├── pyproject.toml             # Package metadata & lint/type/test configuration
├── requirements.txt           # Runtime dependencies
├── requirements-dev.txt       # Development, lint, type-check & test dependencies
├── Makefile                   # Common dev, pipeline & Docker shortcuts
├── docker-compose.yml         # API, Dashboard & PostgreSQL stack
├── .env.example               # Environment configuration template
├── .pre-commit-config.yaml    # Local ruff / black / mypy / PII / secret hooks
├── .github/workflows/ci.yml   # GitHub Actions CI definition
├── kaggle_train.py            # Self-contained training + evaluation script
├── src/
│   ├── config.py              # Pydantic Settings & PII subnet/phone masking helpers
│   ├── data/                  # Schemas, synthetic generator (7 ring archetypes), Parquet/CSV IO
│   ├── graph/                 # Entity graph builder, community detector, contamination propagation
│   ├── ml/                    # 35-feature pipeline, LightGBM trainer, explainer, evaluator, counterfactuals
│   ├── security/              # Raw-bytes Razorpay HMAC-SHA256 verification & salted PII hashing
│   ├── audit/                 # Append-only SHA-256 hash-chained audit logger
│   ├── db/                    # SQLAlchemy ORM models (transactions, fraud_rings, audit_logs)
│   └── api/                   # FastAPI app, ScoringEngine runtime & route handlers
├── dashboard/                 # Streamlit app & 5 interactive pages
├── pipelines/                 # CLI entrypoints (generate_data, build_graph, train_model, run_evaluation)
├── scripts/                   # Artifact copy utility, ring check & PII/secret security scanners
├── docs/                      # Architecture, metrics, ablation, bias audit, drift & failure cases
├── data/                      # Seed data, reports & gitignored model/parquet outputs
├── tests/                     # Core API & configuration unit tests (`test_api.py`, `test_config.py`)
└── docker/                    # Dockerfiles for FastAPI API & Streamlit Dashboard
```

---

## Tech Stack

- **Language:** Python 3.11+ target (`pyproject.toml`), verified on Python 3.10+ & 3.11
- **ML & Explainability:** LightGBM (`pred_contrib=True` native TreeSHAP at runtime), scikit-learn, imbalanced-learn (`SMOTE`), NumPy, pandas (`shap` supported for offline explanation helpers)
- **Graph Analytics:** NetworkX, `python-louvain`
- **API & Validation:** FastAPI, Uvicorn, Pydantic v2, HTTPX
- **Persistence:** SQLAlchemy 2.0 (SQLite demo DB / PostgreSQL via `DATABASE_URL`)
- **Dashboard:** Streamlit, Plotly, PyVis
- **Security & Testing:** HMAC-SHA256 webhook verification, SHA-256 audit hash chaining, `pytest`

---

## Verification & Security Checks

Run the tracked unit tests (requires dev dependencies via `pip install -r requirements-dev.txt`) and static security scanners locally:

```bash
# API & config tests (add --no-cov to inspect test pass/fail without coverage threshold)
pytest tests/test_api.py tests/test_config.py --no-cov

# Secret & raw-PII static guards
python scripts/check_no_secrets.py
python scripts/check_no_raw_pii.py
```

---

## Limitations & Production Roadmap

- **Synthetic dataset:** Evaluation numbers (`0.9935` AUC-ROC, `₹704,881` savings) are measured on synthetically generated transactions (`15,179` rows, 7 planted ring types) and do not represent live Razorpay production traffic.
- **Validation separation:** The optimal threshold (`0.900`) in the prototype evaluation was selected on the test slice; production deployment requires separate temporal validation calibration and automated drift retraining.
- **High-TPS graph scaling:** Real-time checkout scoring at high TPS would precompute and stream graph node/community embeddings into Redis or Neo4j asynchronously rather than recomputing graph metrics on demand.

---

## License

MIT — see [LICENSE](LICENSE).
