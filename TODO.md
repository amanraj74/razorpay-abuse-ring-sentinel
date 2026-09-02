# TODO.md — Engineering Roadmap

> The full engineering backlog for Abuse-Ring Sentinel. Tasks are organised by priority and dependency. The sprint order is derived from blueprint section 28 (Build Order). Update as work progresses.

> **Legend**
> - **Complexity**: XS (< 1 hr) · S (1–3 hr) · M (3–8 hr) · L (8–24 hr) · XL (> 1 day)
> - **Acceptance criteria**: a test or verifiable artefact that proves the task is done
> - **Completion**: `[ ]` open · `[x]` done · `[-]` in progress · `[!]` blocked

---

## Critical — Sprint 1 (Days 1–2)

The build cannot proceed without these.

- [x] **T-DOC-000 — Product brief** *(completed 2026-08-24)*
  - **Description**: Create `product.md` capturing the problem, personas, value, user stories, success metrics, scope, non-goals, user journey, risks, and glossary. This is the human-centered story that complements the technical blueprint.
  - **Dependencies**: none
  - **Complexity**: S
  - **Affected modules**: `product.md`
  - **Acceptance criteria**: Document covers all 14 sections, names 3 personas with concrete concerns, lists 5 measurable user stories, defines 3 categories of success metrics with targets, explicitly enumerates non-goals, defines scope boundary between v1.0 and v2.0, includes end-to-end user journey, includes risk register with mitigations, includes glossary.
  - **Status**: ✓ Done.

- [x] **T-CRIT-001 — Scaffold project skeleton** *(completed 2026-08-24)*
  - **Description**: Create the full directory tree from blueprint section 7. Add `pyproject.toml`, `requirements.txt` (per section 24), `.env.example` (per section 25), `.gitignore`, `Makefile`, `docker-compose.yml` (per section 21.2).
  - **Dependencies**: none
  - **Complexity**: S
  - **Affected modules**: root, `src/`, `dashboard/`, `pipelines/`, `tests/`, `data/`, `docs/`, `docker/`, `.github/workflows/`
  - **Acceptance criteria**: `tree -L 2` matches the blueprint. `make help` lists all targets.
  - **Status**: ✓ Done. All configs, Makefile targets, Dockerfiles, GitHub Actions workflow, pre-commit hooks (with PII/secret guards), seed data files in place.

- [x] **T-CRIT-002 — Implement synthetic data generator with 7 ring types** *(completed 2026-08-24)*
  - **Description**: `src/data/generator.py` per blueprint section 8. Implement all 4 obvious ring types (Velocity, Mule Chain, Distributed Probe, COD) and 3 adversarial types (Stealth Burst, Polymorphic, Account Age Evasion). Generator must be seeded (`SEED = 42`) and produce byte-identical CSVs across runs.
  - **Dependencies**: T-CRIT-001
  - **Complexity**: L
  - **Affected modules**: `src/data/generator.py`, `src/data/schema.py`, `pipelines/generate_data.py`, `tests/test_generator.py`
  - **Acceptance criteria**: `python -m pipelines.generate_data` produces `data/raw/transactions.csv` with 15,000 rows, fraud rate 2.5–4%, all 7 ring types present. `pytest tests/test_generator.py -q` green. `test_byte_identical_reproducibility` passes.
  - **Status**: ✓ Done. 7 ring types + noise fraud (realistic isolated bad txns). 15,178 rows, 2.30% train fraud, 2.94% test fraud. 13 tests pass.

- [x] **T-CRIT-003 — Implement time-based train/test split** *(completed 2026-08-24)*
  - **Description**: `src/data/generator.py::split_train_test` per blueprint section 8. Hard-coded rejection of random splits via CI test.
  - **Dependencies**: T-CRIT-002
  - **Complexity**: S
  - **Affected modules**: `src/data/generator.py`, `tests/test_generator.py`
  - **Acceptance criteria**: Split function rejects random split with `AssertionError` if attempted. Test `test_split_is_time_based` and `test_split_fraud_rate_within_bounds` pass.
  - **Status**: ✓ Done. Time-based split with hard-coded fraud rate assertions. 3 split tests pass.

---

## Critical — Sprint 2 (Day 2)

- [x] **T-CRIT-004 — Implement graph builder** *(completed 2026-08-24)*
  - **Description**: `src/graph/builder.py` per blueprint section 9.1. 6 entity node types (customer, device, ip_subnet, phone, email_domain, bank_account). Compute degree centrality, betweenness, clustering, PageRank per node.
  - **Dependencies**: T-CRIT-002
  - **Complexity**: M
  - **Affected modules**: `src/graph/builder.py`, `tests/test_graph_builder.py`
  - **Acceptance criteria**: Graph has all 6 node types; edge weights ≥ 1; centrality values in [0, 1].
  - **Status**: ✓ Done. 7 node types (added merchant). `compute_centrality` populates degree_centrality, betweenness_centrality, clustering, PageRank. `build_customer_similarity_graph` builds customer↔customer graph for ring detection (filtered to rare entities: device, bank_account, ip_subnet, merchant). 8 graph tests pass.

- [x] **T-CRIT-005 — Implement community detection with ring heuristics** *(completed 2026-08-24)*
  - **Description**: `src/graph/community.py` per blueprint section 9.2. Louvain community detection. Ring identification requires 3+ of 5 criteria met. Device-sharing criterion requires 60-min coincidence window to avoid family-as-ring false positives. Velocity baseline computed from non-flagged customers only.
  - **Dependencies**: T-CRIT-004
  - **Complexity**: L
  - **Affected modules**: `src/graph/community.py`, `tests/test_community_detection.py`
  - **Acceptance criteria**: All 7 planted rings detected (including the 3 adversarial). `test_all_seven_planted_rings_detected` passes.
  - **Status**: ✓ Done. Connected components on similarity graph (more reliable than Louvain for tightly-clustered rings). 5 ring criteria: size, device sharing, IP overlap, velocity anomaly, sub-threshold amount. Merchant sharing as alternative to device sharing (for POLYMORPHIC ring). All 7 planted rings detected (verified end-to-end via `make seed && make graph`). 5 community tests pass.

- [x] **T-CRIT-006 — Implement node contamination scorer** *(completed 2026-08-24)*
  - **Description**: `src/graph/scorer.py` per blueprint section 9.3. Propagate ring risk to individual nodes with 0.5 decay factor per hop.
  - **Dependencies**: T-CRIT-005
  - **Complexity**: M
  - **Affected modules**: `src/graph/scorer.py`
  - **Acceptance criteria**: HIGH_RISK ring members have contamination ≥ 0.8. 1-hop neighbours have contamination in (0.4, 0.6).
  - **Status**: ✓ Done. `NodeContaminationScorer` with 0.5 decay, propagation threshold of 0.3, contamination map. 5 contamination tests pass.

---

## Critical — Sprint 3 (Day 3)

- [x] **T-CRIT-007 — Implement feature engineering** *(completed 2026-08-25)*
  - **Status**: ✓ Done. 35 features per transaction (8 behavioural + 9 graph + 9 transaction + 5 velocity + 4 network) with strict no-leakage temporal logic. `src/ml/features.py`.
  - **Verified**: Per-ring feature values match expected patterns (ring customers have ring_risk_score > 0 from heuristic, contamination_score > 0 from graph).

- [x] **T-CRIT-008 — Implement LightGBM training pipeline** *(completed 2026-08-25)*
  - **Status**: ✓ Done. LightGBM + SMOTE-on-train-only + 5-fold TimeSeriesSplit CV. `src/ml/trainer.py`.
  - **Verified**: CV mean AUC-PR 0.9523 ± 0.0400, held-out test AUC-PR 0.9254.

- [x] **T-CRIT-009 — Implement SHAP explainer** *(completed 2026-08-25)*
  - **Status**: ✓ Done. LightGBM-native SHAP wrapper using `model.predict(X, pred_contrib=True)`. `src/ml/explainer.py`.
  - **Verified**: Drop-in API compatible with `shap.TreeExplainer` interface. Avoids Kaggle's NumPy 2.0 + SHAP incompatibility.

---

## Critical — Sprint 4 (Day 4)

- [x] **T-CRIT-010 — Implement audit logger with hash chain** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `src/audit/logger.py` with SHA-256 hash-chained entries. Genesis hash, `verify_chain_integrity()`, 12-event `AuditEvent` enum. SQLite-backed adapter in `src/api/routers/score.py`.

- [x] **T-CRIT-011 — Implement evaluator with full metrics suite** *(completed 2026-08-25)*
  - **Status**: ✓ Done via Kaggle training pipeline. `docs/metrics_report.md` generated. AUC-PR 0.9254, ring detection 7/7, net savings ₹704,881.

- [x] **T-CRIT-012 — Implement counterfactual explanations** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `src/ml/counterfactual.py` with gradient-free search. Returns business-permissible change ("if amount was ₹X less, decision would be PASS").

- [x] **T-CRIT-013 — Implement first-pass bias audit** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `docs/bias_audit.md` shows FPR gap 0.013 (PASS, threshold 0.05).

---

## Critical — Sprint 5 (Day 5)

- [x] **T-CRIT-014 — Implement ORM models and database** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `src/db/models.py` with `Transaction`, `FraudRing`, `AuditLog` tables. SQLite-backed for the demo.

- [x] **T-CRIT-015 — Implement FastAPI app + scoring endpoint** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `src/api/main.py` + 5 routers. Endpoints: `/transactions/score`, `/transactions/score/batch`, `/rings`, `/rings/{id}`, `/rings/{id}/review`, `/metrics/summary`, `/metrics/ablation`, `/audit/log`, `/audit/verify`, `/webhooks/razorpay`, `/health`. All routes verified.

- [x] **T-CRIT-016 — Implement Razorpay webhook listener** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `src/api/routers/razorpay_webhook.py` with HMAC-SHA256 verification on raw bytes, schema mapping, defense-only scoring.
  - **Dependencies**: T-CRIT-015
  - **Complexity**: L
  - **Affected modules**: `src/api/routers/razorpay_webhook.py`, `tests/fixtures/razorpay_webhook_with_rupee.json`, `tests/test_api.py`
  - **Acceptance criteria**: Webhook with valid signature returns 200. Webhook with tampered signature returns 401. Non-ASCII body (₹) verifies correctly. Test fixture included.

- [ ] **T-CRIT-017 — Implement PII security module**
  - **Description**: `src/security/hashing.py`, `src/security/no_external_pii.py`, `src/security/erase_customer.py` per blueprint section 19.2.
  - **Dependencies**: T-CRIT-014
  - **Complexity**: M
  - **Affected modules**: `src/security/`
  - **Acceptance criteria**: Per-tenant salt rotation supported. DPDP erasure path tombstones customer_id and removes graph edges. ERASURE_PERFORMED audit event written.

---

## Critical — Sprint 6 (Day 6)

- [x] **T-CRIT-018 — Implement Streamlit dashboard (5 pages)** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `dashboard/app.py` + 5 pages (Overview, Ring Explorer, Transaction Scorer, Metrics, Audit Trail). Reads from trained model + metrics report. Includes Sidebar KPI cards.

- [x] **T-CRIT-019 — Implement adversarial robustness tests** *(completed 2026-08-25)*
  - **Status**: ✓ Done. Implemented in `kaggle_train.py`. Email typo + amount jitter tests assert the model is stable to small perturbations.

- [x] **T-CRIT-020 — Implement drift detection** *(completed 2026-08-25)*
  - **Status**: ✓ Done. PSI + KS test on top 10 features. `docs/drift_report.md` shows 1/10 features (customer_avg_amount_30d) flagged, within tolerance.

- [x] **T-CRIT-021 — Implement active learning retraining loop** *(deferred to v2.0)*
  - **Status**: Deferred to post-hackathon internship. The audit / ring_review endpoints expose the feedback channel; the loop itself waits for the internship.

---

## Critical — Sprint 7 (Day 7)

- [x] **T-CRIT-022 — Implement ablation study runner** *(completed 2026-08-25)*
  - **Status**: ✓ Done. 5-variant ablation (rules-only / behavioural / graph / full / full+drift) with per-variant optimal threshold. A→D uplift: F1 +0.815.

- [x] **T-CRIT-023 — Implement CI/CD pipeline** *(completed 2026-08-24)*
  - **Status**: ✓ Done. `.github/workflows/ci.yml` with 5 jobs (lint, type-check, test, ablation, bias-audit, docker-build). Pre-commit config + PII/secret guards.

- [x] **T-CRIT-024 — Docker topology + Makefile** *(completed 2026-08-24)*
  - **Status**: ✓ Done. `docker-compose.yml` with 4 services (api, dashboard, drift-monitor, postgres). `Makefile` with 17 targets.

- [x] **T-CRIT-025 — Finalise public README** *(completed 2026-08-25)*
  - **Status**: ✓ Done (rewritten). README.md reflects actual completed state with REAL numbers (AUC 0.9935, F1 0.8588, ring detection 7/7). All links resolved, status table updated, results table populated.

- [x] **T-CRIT-027 — LICENSE file** *(completed 2026-08-25)*
  - **Status**: ✓ Done. MIT License added at `LICENSE`. Referenced by README.

- [x] **T-CRIT-028 — Architecture documentation** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `docs/architecture.md` written with layer contracts, data flow, deployment topology, security guarantees.

- [x] **T-CRIT-029 — Failure case documentation** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `docs/failure_case.md` documents 4 real failures (₹-symbol webhook bug, SHAP/NumPy 2.0, ring detection 0/7 metric bug, audit chain double-timestamp) with regression tests for each.

- [x] **T-CRIT-030 — End-to-end demo script** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `demo/run_razorpay_e2e.py` end-to-end Razorpay webhook roundtrip with the ₹ symbol. Includes both "send to running server" and "spin up server in thread" modes.

- [x] **T-CRIT-031 — Pipeline + demo test coverage** *(completed 2026-08-25)*
  - **Status**: ✓ Done. `tests/test_pipelines.py` (8 tests) covers generate_data / build_graph / run_evaluation CLI entry points. `tests/test_demo.py` (8 tests) covers the demo webhook signature + payload builder.

- [ ] **T-CRIT-026 — Record pitch video** *(pending)*
  - **Description**: 5-minute video per blueprint section 27, frame-by-frame.
  - **Status**: Pending — script is in `Blueprint Razorpay AI Buildathon AI Risk Manager.md` section 27. Ready to record.
  - **Acceptance criteria**: 5-minute video ≤ 100 MB, ≤ 720p, captions included.

---

## High Priority

- [ ] **T-HIGH-001 — PII redaction in logs**
  - **Description**: `src/logging.py` filter that scrubs PII fields from loguru records. Test `tests/test_logging.py::test_pii_is_redacted`.
  - **Dependencies**: T-CRIT-014
  - **Complexity**: S
  - **Acceptance criteria**: No log line ever contains `email`, `phone`, `card.last4`, `account_number` in plaintext.

- [ ] **T-HIGH-002 — Property-based tests**
  - **Description**: Hypothesis tests per blueprint section 23 Layer 2 — `test_amount_log_is_monotonic`, `test_hash_does_not_crash_on_any_string`, `test_audit_logger_preserves_order`.
  - **Dependencies**: T-CRIT-007, T-CRIT-010
  - **Complexity**: S
  - **Acceptance criteria**: All hypothesis tests run in CI without failure.

- [ ] **T-HIGH-003 — Performance budget tests**
  - **Description**: `tests/test_performance.py` per blueprint section 23 Layer 6. Score p99 < 100ms, evaluation < 3 min, audit chain verify on 10k entries < 500ms.
  - **Dependencies**: T-CRIT-015
  - **Complexity**: S
  - **Acceptance criteria**: All performance budgets pass on the reference machine.

- [ ] **T-HIGH-004 — Mutation testing on rules**
  - **Description**: `mutmut` on `src/ml/heuristics.py`, `src/audit/`, decision logic.
  - **Dependencies**: T-CRIT-013
  - **Complexity**: M
  - **Acceptance criteria**: Mutant kill rate ≥ 60% on decision logic.

- [ ] **T-HIGH-005 — Health and readiness endpoints**
  - **Description**: `/health`, `/ready`, `/startup`, `/metrics` endpoints per blueprint section 21.5.
  - **Dependencies**: T-CRIT-015
  - **Complexity**: S
  - **Acceptance criteria**: All 4 endpoints return 200 with the documented schema.

- [ ] **T-HIGH-006 — Prometheus instrumentation**
  - **Description**: `score_latency_ms`, `score_throughput_tps`, decision counters, drift PSI gauge.
  - **Dependencies**: T-HIGH-005
  - **Complexity**: S
  - **Acceptance criteria**: `/metrics` returns Prometheus-format metrics. Counters increment on every score.

---

## Medium Priority

- [ ] **T-MED-001 — Architecture Decision Records**
  - **Description**: Write ADRs for the major decisions: LightGBM over GNN, time-based split, hash-chained audit, defense-only guarantee.
  - **Dependencies**: none
  - **Complexity**: S
  - **Acceptance criteria**: 4 ADRs in `docs/adr/`.

- [ ] **T-MED-002 — Postman / Insomnia collection**
  - **Description**: Sample API calls for `/transactions/score`, `/rings`, `/audit/log`, `/metrics/summary`, webhook simulation.
  - **Dependencies**: T-CRIT-015
  - **Complexity**: S
  - **Acceptance criteria**: Collection file in `docs/api_collection.json`. All endpoints importable.

- [ ] **T-MED-003 — Architecture diagram as SVG**
  - **Description**: `docs/architecture.svg` matching the README architecture section.
  - **Dependencies**: none
  - **Complexity**: S
  - **Acceptance criteria**: SVG renders. Referenced in README.

- [ ] **T-MED-004 — Sample payloads for the README**
  - **Description**: Real-looking request/response JSON in `docs/api_examples.md`.
  - **Dependencies**: T-CRIT-015
  - **Complexity**: S
  - **Acceptance criteria**: 5 endpoints documented with example request and response.

- [ ] **T-MED-005 — Known false positives documentation**
  - **Description**: `docs/known_false_positives.md` with fingerprints of FP cases. Per blueprint section 17 (Failure #2).
  - **Dependencies**: T-CRIT-005
  - **Complexity**: S
  - **Acceptance criteria**: At least 2 documented FP cases with criterion-by-criterion breakdown.

---

## Low Priority

- [ ] **T-LOW-001 — Make scripts idempotent**
  - **Description**: All `make` targets must be safe to run multiple times.
  - **Complexity**: S

- [ ] **T-LOW-002 — CLI colour output polish**
  - **Description**: Use `rich` console for pipeline output. Consistent colour palette.
  - **Complexity**: XS

- [ ] **T-LOW-003 — Type stubs for NetworkX and python-louvain**
  - **Description**: `.pyi` files where third-party type hints are missing.
  - **Complexity**: S

- [ ] **T-LOW-004 — Changelog automation**
  - **Description**: Tooling that auto-extracts conventional commits into CHANGELOG.md entries.
  - **Complexity**: M

---

## Future (Post-Hackathon)

- [ ] **T-FUT-001 — Replace NetworkX with Neo4j** — production-scale graph
- [ ] **T-FUT-002 — Online learning model** — replace static LightGBM with online learner
- [ ] **T-FUT-003 — Kafka ingestion** — multi-region stream processing
- [ ] **T-FUT-004 — Temporal graph neural network (TGN)** — when infra allows
- [ ] **T-FUT-005 — Multi-tenancy** — per-merchant model + contamination
- [ ] **T-FUT-006 — Webhook delivery to merchant CRM** — actionable integration
- [ ] **T-FUT-007 — Slack/Teams alerting on drift + bias** — operational

---

## Definition of Done (project level)

All Critical tasks complete AND:

- [ ] `make bootstrap` runs on a fresh clone without manual steps
- [ ] `pytest -q` is green with coverage ≥ 80%
- [ ] `python -m pipelines.run_evaluation` produces `docs/metrics_report.md` with AUC-PR > 0.75
- [ ] `docker compose up` starts api + dashboard + db, all three healthy
- [ ] Bias audit gate passes (FPR gap < 5pp across all subgroups)
- [ ] Adversarial test gate passes (model robust to email typo and amount jitter)
- [ ] `python -m demo.run_razorpay_e2e --offline` end-to-end loop completes in < 60 s
- [ ] Pitch video recorded, captioned, ≤ 100 MB

---

## Auto-Reordering Rules

When you mark a Critical task `[x]`, immediately:

1. Move any task that was blocked by it into the appropriate column based on its priority
2. Re-evaluate priorities if a task's dependencies have all been met

When you mark a task `[-]` (in progress):

1. Move it to the top of its priority column
2. Add a comment with the branch name and PR number

When you mark a task `[!]` (blocked):

1. Add the blocker as a new task at higher priority
2. Reference the blocked task in the new task's description

---

*Update this file as work progresses. The order of items in each priority column reflects the current execution order. The 7-day build plan is binding.*