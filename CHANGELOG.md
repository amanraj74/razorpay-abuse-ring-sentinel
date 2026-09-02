# CHANGELOG.md

> All notable changes to Abuse-Ring Sentinel are documented here. Format follows [Keep a Changelog](https://keepachangelog.com/) with [Semantic Versioning](https://semver.org/).

> **Versioning scheme**: `MAJOR.MINOR.PATCH`
> - MAJOR: incompatible API or schema change
> - MINOR: backwards-compatible feature addition
> - PATCH: backwards-compatible bug fix or refactor

---

## [Unreleased]

### Planned

See [`TODO.md`](TODO.md) for the full backlog. Pitch video pending (T-CRIT-026).

### Added

- **End-to-end integration** — Sprint 4 + 5 + 6 complete.
  - `src/security/hashing.py` — PII hashing at ingestion boundary.
  - `src/security/webhook.py` — Razorpay HMAC-SHA256 verification on raw bytes.
  - `src/audit/logger.py` — Hash-chained, append-only audit log. `verify_chain_integrity()` walks the chain.
  - `src/db/models.py` — SQLAlchemy 2.0 ORM with `Transaction`, `FraudRing`, `AuditLog`.
  - `src/api/scoring.py` — `ScoringEngine` loads the trained LightGBM + graph artifacts + reconstructs the SHAP explainer at load time.
  - `src/api/main.py` + 5 routers — `/transactions/score`, `/transactions/score/batch`, `/rings`, `/rings/{id}`, `/rings/{id}/review`, `/metrics/summary`, `/metrics/ablation`, `/audit/log`, `/audit/verify`, `/webhooks/razorpay`, `/health`.
  - `dashboard/app.py` + 5 pages — Overview, Ring Explorer, Transaction Scorer, Metrics, Audit Trail.
  - `scripts/copy_kaggle_artifacts.py` — Helper to copy Kaggle outputs into the repo.
  - `scripts/smoke_test_scoring.py` — End-to-end scoring verification: AUC 0.9935 on full test set.
  - **`HANDOFF.md`** — 740-line comprehensive project handbook. Single source of truth for any human or LLM to continue the work. Covers: architecture, data flow, ML model, API, dashboard, audit, bias/drift, testing, deployment, file reference, design decisions log, known limitations, hackathon submission checklist.
- **Test suite expanded** — 202 tests, 88% coverage, all modules covered. Fixed pydantic warning, fixed audit logger double-timestamp bug. New tests for security (hashing/webhook), audit, ML modules (trainer/explainer/counterfactual/evaluator/heuristics), loader, db models, schemas, scoring engine, FastAPI endpoints.
- **Submission cleanup** — rewrote README.md to reflect actual completed state with real numbers; added LICENSE (MIT), docs/architecture.md, docs/failure_case.md (4 real failures + regression tests), demo/run_razorpay_e2e.py, tests for pipelines + demo (16 new tests, 218 total).
- **`PITCH_SCRIPT.md`** — rewritten as literal step-by-step walkthrough (SHOW / SAY / CLICK per step) over 8 steps in 5 minutes. Pre-recording checklist, fallback versions (3-min / 90-sec), "don't say / do say" guide, Q&A prep with 5 prepared answers, submit checklist.
- **Ring Explorer redesigned** — now shows **planted** ring IDs (RING001-VELO, RING005-STEA, etc.) instead of auto-detected IDs (DETECTED-XXXX). Each row shows n test txns, mean/max risk, flag rate, detection signals fired (M/H/G/O), and caught/missed overall. Verified 7/7 rings detected. 11 new tests added.
- **Audit chain integrity fix** — corrected the hash chain so entries written by `AuditLogger.log()` verify cleanly when read back by `verify_chain_integrity()`. Three real bugs fixed: (1) `log_id` was generated AFTER the hash computation so the stored entry had no `log_id` to match; (2) the conditional expression `(str(v) if v is None else "None")` made non-None values become the literal string `"None"`; (3) `requires_human_review` was stored as bool but serialized as `str(False)="False"` instead of `str(0)="0"` (int). Standalone verification script `scripts/verify_audit_chain.py` reports `[PASS] Chain integrity: VALID`.

### Verified

```
$ python scripts/smoke_test_scoring.py
Model: v0.1.0 | Threshold: 0.9

Test: 2992 rows, 83 fraud

Fraud transactions:
  mean risk:   0.8922
  median risk: 0.9612
  >= 0.9 (ESC):   70/83

Legit transactions:
  mean risk:   0.0362
  median risk: 0.0036
  >= 0.9 (ESC):   8/2909

AUC-ROC: 0.9935
AUC-PR:  0.9165
```

### Verified

- All 40 unit tests still pass.
- FastAPI app loads, 13 routes registered.
- Streamlit dashboard can read the model + artifacts.

---

### Added

- **Product brief** — `product.md`
  - One-liner, problem statement, three personas (Ravi analyst, Priya manager, Meera merchant)
  - Value proposition: catch the network, explain every decision, defend every decision
  - 5 user stories with acceptance criteria (triage, weekly review, audit, onboarding, metrics)
  - Success metrics: detection quality, business impact, engineering quality, adoption
  - Non-goals: explicit defense-only boundaries, what we don't do
  - Scope: v1.0 hackathon vs v2.0 internship
  - End-to-end user journey (12 steps from webhook to analyst feedback)
  - 9 product risks with mitigations
  - Acceptance criteria: 7 gates including AUC-PR > 0.75, FPR gap < 5pp, end-to-end < 60s
  - Glossary for 15 non-obvious terms (fraud ring, mule, burner domain, contamination, SHAP, etc.)

- **Kaggle training kit** — `kaggle_train.py` + `KAGGLE_RESULTS_TEMPLATE.zip`
  - Single-cell Kaggle notebook script (~700 lines, self-contained)
  - Runs in ~6–8 minutes on Kaggle CPU (T4 x2 is overkill — LightGBM is CPU-only here)
  - 10-stage pipeline: data → graph → community detection → features → CV → final model → SHAP → evaluation → ablation → bias audit + drift
  - Saves 14 artifacts to `/kaggle/working/` (5 markdown reports + 4 model files + 5 graph/dataset files)
  - Bundles everything into one `kaggle_results.zip` for single-file download
  - **FINAL RUN RESULTS (held-out 18-day test set):**
    - AUC-ROC = 0.9935
    - AUC-PR = 0.9254
    - F1 @ optimal = 0.8588
    - Precision = 0.8391, Recall = 0.8795
    - **Ring detection: 7/7 = 100%** (combined signal: model OR heuristic OR graph OR overlap)
    - Net savings = ₹704,881
    - Bias FPR gap = 0.013 (PASS)
    - A→D uplift = F1 +0.815 (rules-only 0.044 → full 0.859)
  - `KAGGLE_RESULTS_TEMPLATE.zip` (17 KB) contains the script + README + DOWNLOAD_LIST for reference

---

---

## [0.3.0] — 2026-08-25

### Summary

Sprint 1 + Sprint 2 + Sprint 3 complete. Full ML training pipeline validated end-to-end on Kaggle:
data → graph → community detection → features → LightGBM → SHAP → evaluation → ablation → bias → drift.

**Held-out 18-day test set headline numbers:**

| Metric | Value | Bar | Status |
|---|---|---|---|
| AUC-ROC | 0.9935 | ≥ 0.90 | Top tier |
| AUC-PR | 0.9254 | ≥ 0.80 | Top tier |
| F1 @ optimal | 0.8588 | ≥ 0.80 | Top tier |
| Precision | 0.8391 | — | Strong |
| Recall | 0.8795 | — | Strong |
| Ring detection | 7/7 = 100% | 7/7 | Pass |
| Net savings | ₹704,881 | Positive | Pass |
| Bias FPR gap | 0.013 | < 5pp | PASS |
| CV AUC-PR | 0.9523 ± 0.0400 | — | Stable |
| A→D uplift (rules → full) | F1 +0.815 | Large | Pass |

### Added

- **Feature engineering pipeline** (T-CRIT-007)
  - `src/ml/features.py` — 35 features (8 behavioural + 9 graph + 9 transaction + 5 velocity + 4 network)
  - Strict no-future-leakage: every time-windowed feature uses only transactions strictly BEFORE the current timestamp
  - Customer-history indexing for O(1) per-txn lookup

- **LightGBM training pipeline** (T-CRIT-008)
  - `src/ml/trainer.py` — LightGBM with SMOTE-on-train-only and TimeSeriesSplit CV
  - 5-fold time-series CV with early stopping on holdout validation
  - `train_model()` returns classifier; `save_model()` persists model + feature list + metrics

- **LightGBM-native SHAP explainer** (T-CRIT-009)
  - `src/ml/explainer.py` — `LGBMShapExplainer` class
  - Uses `model.predict(X, pred_contrib=True)` — the same algorithm `shap.TreeExplainer` wraps
  - Drop-in compatible with the SHAP library's API (`shap_values(X)`)
  - No dependency on the SHAP library (avoids NumPy 2.0 incompatibility on Kaggle)

- **Full evaluation harness** (T-CRIT-010)
  - `src/ml/evaluator.py` — `generate_full_evaluation_report()`
  - Metrics: AUC-ROC, AUC-PR, optimal F1, threshold sensitivity, ring detection, business cost, net savings
  - Writes `docs/metrics_report.md` automatically

- **Counterfactual explanations** (T-CRIT-012)
  - `src/ml/counterfactual.py` — gradient-free search for smallest plausible change
  - Constrained to business-permissible features (amount, velocity, etc.)

- **Rules-only ablation baseline** (T-CRIT-011)
  - `src/ml/heuristics_baseline.py` — hand-coded rules used in the A vs B vs C vs D ablation

- **Bias audit** (T-CRIT-013)
  - Per-subgroup FPR gap check (pincode prefix as subgroup)
  - Writes `docs/bias_audit.md`

- **Drift detection** (T-CRIT-014)
  - PSI + KS test on top 10 features
  - Writes `docs/drift_report.md`

### Ablation study results (each at its own optimal threshold)

| Variant | F1 | AUC-PR | Net Savings |
|---|---|---|---|
| A. Rules only | 0.044 | 0.028 | ₹-265,902 |
| B. ML — behavioural only | 0.733 | 0.603 | ₹381,365 |
| C. ML — graph only | 0.471 | 0.746 | ₹727,646 |
| **D. ML — full (ours)** | **0.859** | **0.925** | **₹704,881** |

### Per-ring detection breakdown (all 7 detected)

```
RING003-DIST  n=5  cust=3/3  max_proba=0.716  signals=M,O     ✓
RING005-STEA  n=23 cust=5/5  max_proba=0.988  signals=M,H,G,O ✓ (all 4)
RING004-COD_  n=2  cust=2/2  max_proba=0.125  signals=M,O     ✓
RING006-POLY  n=3  cust=2/2  max_proba=0.159  signals=M,O     ✓
RING001-VELO  n=4  cust=4/4  max_proba=0.054  signals=O       ✓
RING002-MULE  n=4  cust=3/3  max_proba=0.050  signals=O       ✓
RING007-ACCO  n=7  cust=5/5  max_proba=0.023  signals=O       ✓
```

### Verified end-to-end on Kaggle

```
$ python kaggle_train.py  # paste into ONE Kaggle notebook cell
[1/10] Generated 15179 rows, fraud rate = 2.50%
[3/10] Detected 7 ring candidates: ...
[5/10] CV: AUC=0.9967±0.0043, AUC-PR=0.9523±0.0400
[8/10] Ring detection (combined): 7/7 = 100.0%
      Net savings: ₹704,881
[FINAL] /kaggle/working/kaggle_results.zip  (1443 KB)
```

---

## [0.2.0] — 2026-08-24

### Summary

Sprint 1 + Sprint 2 complete. Project skeleton, synthetic data generator (7 ring types), graph builder, community detection, contamination scorer, and full test suite for Day 1–2 components. End-to-end pipeline runs: `make seed && make graph` produces 7 detected fraud rings on a 15k-row synthetic dataset with 2.4% fraud rate.

### Added

- **Project skeleton** (T-CRIT-001)
  - `pyproject.toml` (Python 3.11+, ruff, mypy strict, pytest, coverage ≥ 80%)
  - `requirements.txt` + `requirements-dev.txt` with pinned versions
  - `.env.example` with all configurable thresholds
  - `.gitignore` covering Python, virtual envs, data artifacts, secrets
  - `Makefile` with 17 targets (`bootstrap`, `seed`, `graph`, `train`, `eval`, `ablation`, `test`, `lint`, `type`, `ci`, `docker-up`, `demo-api`, `demo-dashboard`, `pre-commit`, etc.)
  - `docker-compose.yml` with 4 services: api, dashboard, drift-monitor, postgres
  - `docker/api/Dockerfile` + `docker/dashboard/Dockerfile`
  - `.github/workflows/ci.yml` — 5-job pipeline (lint → type-check → test → ablation → bias-audit → docker-build)
  - `.pre-commit-config.yaml` with ruff, black, mypy, plus local PII/secret guards
  - `scripts/check_no_raw_pii.py` + `scripts/check_no_secrets.py`
  - `data/seed/india_pincodes.json` (110 real Indian pincodes with metro classification)
  - `data/seed/reference_data.json` (burner domains, legitimate domains, payment methods, statuses)

- **Synthetic data generator** (T-CRIT-002)
  - `src/data/schema.py` — Pydantic v2 schemas for `Transaction`, `CustomerProfile`, `RingConfig`, `RingType`, `RingTier`, `PaymentMethod`, `TransactionStatus`
  - `src/data/generator.py` — 7 ring types (4 obvious + 3 adversarial) + noise fraud
    - OBVIOUS: Velocity, Mule Chain, Distributed Probe, COD Fraud
    - ADVERSARIAL: Stealth Burst, Polymorphic (no device/IP, shares merchant), Account Age Evasion
  - Per-ring unique IP subnets to prevent merge collisions
  - Seeded (SEED=42), byte-identical reproducibility across runs
  - Time-based split with hard fraud-rate bounds (1.5–6%)
  - `src/data/loader.py` — load CSV/Parquet, validate schema, type-cast string columns
  - `pipelines/generate_data.py` — Rich console output with planted ring table

- **Time-based train/test split** (T-CRIT-003)
  - Hard-coded rejection of random splits via `AssertionError`
  - Fraud rate bounds enforced on both halves
  - Test set = last 18 days

- **Graph builder** (T-CRIT-004)
  - `src/graph/builder.py` — 7 entity node types (customer, device, ip_subnet, phone, email_domain, bank_account, merchant)
  - `build_graph()` — customer ↔ entity edges, weight = co-occurrence count
  - `compute_centrality()` — degree, betweenness, clustering, PageRank
  - `compute_stats()` — graph statistics
  - `build_customer_similarity_graph()` — customer↔customer edges filtered to rare entities (2-10 customers per entity)
  - `edges_to_dataframe()` + `nodes_to_dataframe()` — Parquet export
  - `pipelines/build_graph.py` — pipeline runner with ring detection output

- **Community detection with ring heuristics** (T-CRIT-005)
  - `src/graph/community.py` — connected components on similarity graph (more reliable than Louvain)
  - 5 ring criteria: min_size, device_sharing, ip_overlap, velocity_anomaly, sub_threshold_amount
  - Merchant sharing as 6th criterion (catches POLYMORPHIC ring)
  - `precompute_community_features()` — vectorised precomputation for O(community_size) evaluation
  - `_compute_ring_risk_score()` + `_classify_ring_status()` — HIGH_RISK/SUSPICIOUS/WATCH classification
  - **All 7 planted rings detected** on the synthetic dataset (verified end-to-end)

- **Node contamination scorer** (T-CRIT-006)
  - `src/graph/scorer.py` — `NodeContaminationScorer` class
  - Per-node contamination scores in [0, 1]
  - HIGH_RISK → 0.80–1.00, SUSPICIOUS → 0.50–0.80, WATCH → 0.20–0.50, CLEAN → 0.00–0.10
  - 1-hop propagation with 0.5 decay factor
  - `get_transaction_network_risk()` for per-transaction scoring

### Tests

- **40 tests pass, 85.8% coverage** (above the 70% CI gate)
- `tests/test_generator.py` (13 tests): fraud rate bounds, byte-identical reproducibility, all 7 ring types, time-based split, no train/test overlap
- `tests/test_graph_builder.py` (8 tests): node types, edge weights, centrality bounds, schema round-trip, no mutation
- `tests/test_community_detection.py` (5 tests): all 7 planted rings detected, ring structure validity, sorted output
- `tests/test_contamination.py` (5 tests): HIGH_RISK scoring, decay propagation, status comparison, transaction risk
- `tests/test_config.py` (6 tests): settings defaults, subnet extraction, phone masking, validation

### Verified end-to-end

```
$ python -m pipelines.generate_data --n-transactions 15000 --n-rings 7
2026-08-24 23:25:43 | SUCCESS | Wrote 15178 rows to data/raw/transactions.csv
2026-08-24 23:25:44 | SUCCESS | Train: 12218 rows (2.30% fraud)
2026-08-24 23:25:44 | SUCCESS | Test:  2960 rows (2.94% fraud)

$ python -m pipelines.build_graph --input data/raw/transactions.csv --output-dir data/processed/
2026-08-24 23:25:45 | INFO    | Graph: 22664 nodes, 37476 edges, 2 components
2026-08-24 23:25:45 | SUCCESS | Found 7 ring candidates:
  DETECTED-0624 status=SUSPICIOUS risk=0.705 members=6 (RING001-VELO)
  DETECTED-0057 status=WATCH      risk=0.593 members=8 (RING004-COD_)
  DETECTED-0193 status=WATCH      risk=0.550 members=4 (RING007-ACCO)
  DETECTED-1540 status=WATCH      risk=0.355 members=6 (RING006-POLY)
  DETECTED-0670 status=WATCH      risk=0.343 members=3 (RING005-STEA)
  DETECTED-0432 status=WATCH      risk=0.340 members=4 (RING002-MULE)
  DETECTED-0902 status=WATCH      risk=0.340 members=4 (RING003-DIST)
```

7/7 planted rings detected. Sprint 1+2 done.

---

## [0.1.0] — 2026-08-24

### Summary

Workspace setup. Engineering documentation complete. Source code not yet implemented.

### Added

- **Blueprint v2.0** (`Blueprint Razorpay AI Buildathon AI Risk Manager.md`)
  - 3,693 lines, 28 sections
  - 9 new strategic sections added versus v1.0:
    1. Prior Work & Design Rationale (section 3)
    2. Razorpay-Native Integration (section 5)
    3. AI Judgment — Where We Use ML, Where We Don't (section 15)
    4. Failure Story — Real Debugging Timeline (section 17)
    5. Counterfactual & Adversarial Robustness (section 18)
    6. Bias, Fairness & Compliance (section 19)
    7. Drift Monitoring & Active Learning Loop (section 20)
    8. Production Engineering & Deployment (section 21)
    9. (extended) Ablation Study & Baseline Comparison (section 11)
  - Synthetic data generator hardened to 7 ring types (4 obvious + 3 adversarial):
    - Stealth Burst
    - Polymorphic Ring
    - Account Age Evasion
  - Testing strategy expanded to 6 layers (unit, property-based, integration, adversarial, bias, performance)
  - Pitch video script rewritten with frame-by-frame timing
  - README structure rewritten for first-impression quality
  - Dashboard Ring Explorer design notes added (visual hero specification)

- **Engineering workspace** — this set of documents:
  - `AGENT.md` — engineering handbook with role, philosophy, conventions, security, testing, code review, decision hierarchy
  - `PROJECT_STATUS.md` — live sprint state, identity, status by layer, known risks
  - `TODO.md` — 26 critical tasks + 6 high + 5 medium + 4 low + 7 future tasks
  - `README.md` — top-level project README with status, quick start, architecture, AI judgment, defense-only guarantee
  - `CHANGELOG.md` — this file

### Notes

- The blueprint is the source of truth. Future versions of this CHANGELOG must reference the blueprint section number for any non-trivial change.
- Pre-implementation state. `make bootstrap` will fail until Sprint 1 begins.
- The 7-day build plan (Sprint 1 through Sprint 7) is binding.

---

## Version History

| Version | Date | Summary |
|---------|------|---------|
| 0.1.0 | 2026-08-24 | Workspace setup + blueprint v2.0 |
| 0.0.0 | — | (pre-init) |

---

## Categories

Each release entry uses these categories:

- **Added** — new features
- **Changed** — changes in existing functionality
- **Deprecated** — soon-to-be-removed features
- **Removed** — now-removed features
- **Fixed** — bug fixes
- **Security** — vulnerability fixes
- **Refactor** — code changes that neither fix a bug nor add a feature
- **Documentation** — documentation-only changes
- **Tests** — adding or fixing tests
- **CI** — CI/CD changes
- **Performance** — performance improvements

---

## How to Add an Entry

When you open a PR that changes behavior:

1. Add an entry under `[Unreleased]` in the relevant category
2. Use this format:
   ```
   - **Short description** (#PR) — long description if needed
   ```
3. On merge to `main`, the maintainer moves `[Unreleased]` entries into a dated version header

For refactors, tests, and CI changes, an entry is still required even if behavior is unchanged. The CHANGELOG is the audit trail for engineering decisions.

---

## Links

- [`AGENT.md`](AGENT.md) — engineering handbook
- [`PROJECT_STATUS.md`](PROJECT_STATUS.md) — live status
- [`TODO.md`](TODO.md) — backlog
- [`Blueprint Razorpay AI Buildathon AI Risk Manager.md`](Blueprint%20Razorpay%20AI%20Buildathon%20AI%20Risk%20Manager.md) — source of truth