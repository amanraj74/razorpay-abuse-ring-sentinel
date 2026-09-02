# Abuse-Ring Sentinel

**Graph-intelligence fraud ring detection for Razorpay's payment ecosystem.**

Razorpay AI Buildathon - Track 02: AI Risk Manager. Defense-only architecture. Detects coordinated fraud networks using a hybrid of entity-graph intelligence and a LightGBM risk scorer.

---

## Results (held-out 18-day test set)

| Metric | Value |
|---|---|
| AUC-ROC | 0.9935 |
| AUC-PR | 0.9254 |
| F1 at optimal threshold | 0.8588 |
| Precision | 0.8391 |
| Recall | 0.8795 |
| Ring detection rate | 7 / 7 (100%) |
| Net savings (test slice) | Rs 704,881 |
| Bias FPR gap | 0.013 (passes 5pp threshold) |

See [docs/metrics_report.md](docs/metrics_report.md) for the full report and per-ring breakdown.

---

## How it works

A fraud ring is a coordinated network of 4 to 15 accounts that share infrastructure (devices, IPs, banks, merchants) to launder money or test stolen cards.

This system catches them in three layers:

1. **Graph layer** - Builds an entity graph (customer, device, IP, phone, bank, email, merchant), runs community detection (Louvain on a customer-similarity graph), and applies a 5-criteria heuristic to flag rings.

2. **ML layer** - A LightGBM model trained on 35 features (8 behavioural + 9 graph + 9 transaction + 5 velocity + 4 network) produces a fraud probability per transaction. SHAP values explain every decision.

3. **Defense-only guarantee** - The system never blocks, refunds, or mutates state. It scores and reports. Razorpay decides.

Ring detection uses a 4-signal combination: any one fires a ring as detected.
- Model: LightGBM risk score above threshold
- Heuristic: community-detection ring risk above threshold
- Graph: 1-hop contamination propagation above threshold
- Overlap: ring customer in a heuristic-detected ring

The full architecture: see [docs/architecture.md](docs/architecture.md).

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 2. Generate synthetic data + train model
python -m pipelines.generate_data
python -m pipelines.build_graph
python -m pipelines.train_model
python -m pipelines.run_evaluation

# 3. Or use the prebuilt Kaggle model
# (train on Kaggle, then run:)
python -m scripts.copy_kaggle_artifacts --src ./kaggle_results --dst .

# 4. Start the API
python -m uvicorn src.api.main:app --port 8000

# 5. Start the dashboard (separate terminal)
python -m streamlit run dashboard/app.py --server.port 8501
```

Open `http://localhost:8000/docs` for the API and `http://localhost:8501` for the dashboard.

---

## Repository structure

```
.
|-- README.md                  # This file (public)
|-- LICENSE                    # MIT
|-- pyproject.toml             # Project metadata + tool config
|-- requirements.txt           # Runtime dependencies
|-- requirements-dev.txt       # Dev dependencies
|-- Makefile                   # Build commands
|-- docker-compose.yml         # Production deployment
|-- .env.example               # Environment template
|-- .github/workflows/         # CI pipeline
|-- kaggle_train.py            # Kaggle single-cell training script
|-- data/                      # Input + generated artifacts
|-- src/                       # Application code (data, graph, ml, api, audit, db, security)
|-- dashboard/                 # Streamlit 5-page UI
|-- pipelines/                 # CLI: generate_data, build_graph, train_model, run_evaluation
|-- tests/                     # Pytest test suite
|-- docs/                      # Architecture, metrics, ablation, bias, drift, failure_case
|-- docker/                    # Dockerfiles for api + dashboard
```

---

## Documentation

- [docs/architecture.md](docs/architecture.md) - System architecture and data flow
- [docs/metrics_report.md](docs/metrics_report.md) - Held-out test set results
- [docs/ablation.md](docs/ablation.md) - 5-variant ablation study
- [docs/bias_audit.md](docs/bias_audit.md) - Per-subgroup fairness check
- [docs/drift_report.md](docs/drift_report.md) - Feature drift signals
- [docs/failure_case.md](docs/failure_case.md) - 4 production-grade failures + regressions

---

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Liveness check |
| GET | /metrics/summary | Headline metrics |
| GET | /metrics/ablation | Ablation study |
| GET | /rings | List detected rings |
| GET | /rings/{id} | Single ring detail |
| POST | /rings/{id}/review | Submit human review |
| POST | /transactions/score | Score a transaction |
| POST | /transactions/score/batch | Score up to 100 transactions |
| GET | /audit/log | Recent audit entries |
| GET | /audit/verify | Verify hash chain integrity |
| POST | /webhooks/razorpay | Razorpay webhook (signed) |

Full Swagger UI: `http://localhost:8000/docs`

---

## Dashboard pages

1. **Overview** - Headline KPIs + fraud timeline + top rings
2. **Ring Explorer** - Per-ring drill-down with interactive graph
3. **Transaction Scorer** - Live scoring form
4. **Metrics** - Ablation table + threshold sensitivity + feature importance
5. **Audit Trail** - Hash-chained log + chain integrity check

---

## Tech stack

- **Language**: Python 3.11+
- **ML**: LightGBM, LightGBM-native SHAP (no SHAP library needed)
- **Graph**: NetworkX, python-louvain
- **API**: FastAPI, Uvicorn, Pydantic v2
- **Database**: SQLAlchemy 2.0 (SQLite for demo, PostgreSQL for prod)
- **Dashboard**: Streamlit, Plotly
- **Testing**: pytest
- **Containerization**: Docker, docker-compose

---

## License

MIT - see [LICENSE](LICENSE).
