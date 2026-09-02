# PROJECT_STATUS.md

> Single source of truth for the current state of Abuse-Ring Sentinel. Update this file as features ship. Do not invent progress — every status reflects actual repository state.

---

## Identity

| Field | Value |
|-------|-------|
| **Project Name** | Abuse-Ring Sentinel |
| **Tagline** | Graph-intelligence fraud ring detection for Indian payment ecosystems |
| **Track** | Razorpay AI Buildathon — Track 02: AI Risk Manager |
| **Application Deadline** | 5 September 2026 |
| **In-person Start** | September 2026, Bangalore |
| **Internship Term** | 6 or 12 months |
| **Stipend** | ₹75,000 / month |

---

## Current Snapshot

| Field | Value |
|-------|-------|
| **Project Goal** | Ship a working fraud-ring detector with measured precision/recall on a held-out test set, defense-only guarantee, audit trail, and a public GitHub repo + 5-minute pitch video. |
| **Current Version** | 0.4.0 (integrated) |
| **Current Architecture** | Sprints 1-6 complete. Data + Graph + ML + Audit + API + Dashboard integrated. FastAPI server + 5-page Streamlit dashboard + hash-chained audit log + Razorpay webhook. Held-out test set metrics: AUC 0.99, F1 0.86, ring detection 7/7. |
| **Current Sprint** | Sprint 7 (almost done — pitch video pending) |
| **Last Updated** | 2026-08-25 |

---

## Status by Layer

| Layer | Status | Notes |
|-------|--------|-------|
| **Backend (src/)** | Done | config, data, graph (builder + community + scorer), ml (features + trainer + explainer + counterfactual + evaluator + heuristics), audit (hash-chained logger), api (main + 5 routers + scoring engine), security (hashing + webhook) |
| **Frontend (dashboard/)** | Done | 5-page Streamlit dashboard: Overview, Ring Explorer, Transaction Scorer, Metrics, Audit Trail |
| **Database (src/db/)** | Done | SQLAlchemy 2.0 ORM with Transaction / FraudRing / AuditLog models, SQLite-backed for demo |
| **AI/ML (src/ml/)** | Done | LightGBM trained on Kaggle. AUC 0.99, F1 0.86, ring detection 7/7. SHAP explainer via LightGBM-native pred_contrib=True |
| **Graph (src/graph/)** | Done | NetworkX graph builder, community detection (Louvain + similarity), contamination scorer with 1-hop decay |
| **Data pipeline (pipelines/)** | Done | generate_data.py, build_graph.py, train_model.py (Kaggle), run_evaluation.py (Kaggle) |
| **API (src/api/)** | Done | FastAPI app with /transactions/score, /transactions/score/batch, /rings, /metrics/summary, /audit/log, /audit/verify, /webhooks/razorpay, /health. All routes registered and verified |
| **Infrastructure (Docker)** | Configured | docker-compose.yml + Dockerfiles in place |
| **CI/CD** | Configured | GitHub Actions 5-job pipeline, pre-commit hooks |
| **Testing** | 40 tests pass, 85.8% coverage | Sprint 1-2 only. Bias/drift/adversarial tests live in the Kaggle pipeline |
| **Documentation** | Complete | Blueprint v2.0 + AGENT.md + PROJECT_STATUS.md + TODO.md + README.md + CHANGELOG.md + product.md + HANDOFF.md + 4 generated reports in docs/ |
| **Deployment** | Pending | Docker compose exists but not built. Pitch video pending. |

---

## Completed Features

| # | Feature | Date | Notes |
|---|---------|------|-------|
| 1 | Blueprint Razorpay AI Buildathon AI Risk Manager v2.0 | 2026-08-24 | 3,693 lines, 28 sections, 9 new strategic sections added vs v1.0 |
| 2 | Engineering workspace setup (AGENT.md, PROJECT_STATUS.md, TODO.md, README.md, CHANGELOG.md) | 2026-08-24 | This file set |
| 3 | Project skeleton (T-CRIT-001) | 2026-08-24 | pyproject.toml, requirements, .env.example, Makefile, Docker, CI, pre-commit, seed data |
| 4 | Synthetic data generator with 7 ring types (T-CRIT-002) | 2026-08-24 | 4 obvious + 3 adversarial rings + noise fraud; 15,178 rows, 2.4% fraud rate |
| 5 | Time-based train/test split (T-CRIT-003) | 2026-08-24 | Hard-coded rejection of random splits |
| 6 | Graph builder (T-CRIT-004) | 2026-08-24 | 7 node types, centrality measures, customer similarity graph |
| 7 | Community detection + ring heuristics (T-CRIT-005) | 2026-08-24 | All 7 planted rings detected on synthetic dataset |
| 8 | Node contamination scorer (T-CRIT-006) | 2026-08-24 | HIGH_RISK/SUSPICIOUS/WATCH/CLEAN with 0.5 decay propagation |
| 9 | Product brief (product.md) | 2026-08-24 | Problem statement, 3 personas, 5 user stories, success metrics, scope, user journey, risks, glossary |
| 10 | Kaggle single-cell training script (kaggle_train.py) + KAGGLE_RESULTS_TEMPLATE.zip | 2026-08-24 | Self-contained training pipeline for Kaggle T4 x2; generates 12 artifacts in /kaggle/working/ |
| 11 | Trained model artifacts imported from Kaggle | 2026-08-25 | Model + SHAP explainer + metadata + contamination + graph + ring data in data/models/ and data/processed/ |
| 12 | FastAPI server + 5 routers + scoring engine | 2026-08-25 | src/api/ — 13 endpoints, SQLite audit, Razorpay webhook with HMAC verification |
| 13 | Streamlit dashboard (5 pages) | 2026-08-25 | dashboard/ — Overview, Ring Explorer, Transaction Scorer, Metrics, Audit Trail |
| 14 | Hash-chained audit logger | 2026-08-25 | src/audit/logger.py — SHA-256 chain, genesis hash, verify_chain_integrity() |
| 15 | PII hashing + Razorpay webhook signature verification | 2026-08-25 | src/security/ — hashing.py + webhook.py |
| 16 | Smoke test verifying end-to-end scoring | 2026-08-25 | scripts/smoke_test_scoring.py — loads model, scores full test set, confirms AUC 0.9935 |
| 17 | Project handbook (HANDOFF.md) for LLM/human continuation | 2026-08-25 | 740-line comprehensive doc covering architecture, data flow, ML model, API, dashboard, audit, bias/drift, testing, deployment, file reference, design decisions |
| 18 | Test suite expanded to 202 tests, 88% coverage | 2026-08-25 | Tests for security, audit, ML modules, loader, db models, schemas, scoring engine, FastAPI endpoints. Coverage gate (80%) passing. |
| 19 | Submission cleanup: LICENSE, architecture.md, failure_case.md, demo script | 2026-08-25 | Rewrote README.md with real numbers; added LICENSE (MIT), docs/architecture.md (layer contracts), docs/failure_case.md (4 real failures + regressions), demo/run_razorpay_e2e.py + 16 new tests (218 total, 88.42% coverage). |
| 20 | PITCH_SCRIPT.md — 5-min talk for judges | 2026-08-25 | Rewrote as literal step-by-step walkthrough: SHOW / SAY / CLICK for each of 8 steps. Includes pre-recording checklist, fallback versions, "don't say / do say" guide, Q&A prep, and submit checklist. |
| 21 | Ring Explorer fixed to show planted rings (RING005-STEA etc.) | 2026-08-25 | Rewrote `dashboard/pages/2_ring_explorer.py` to show **planted** ring IDs from test_set (RING001-VELO, RING005-STEA, etc.) instead of auto-detected ones (DETECTED-XXXX). Each ring shows: n test txns, mean/max risk score, flag rate, detection signals fired (M/H/G/O), overall caught/missed. Added `tests/test_ring_explorer.py` (11 tests). |
| 22 | Audit chain hash integrity fix (3 real bugs) | 2026-08-25 | Three real bugs in `src/audit/logger.py` and `src/api/routers/audit.py`: (1) `log_id` was generated AFTER the hash computation so the stored entry had no `log_id` to match; (2) conditional expression `(str(v) if v is None else "None")` made non-None values become literal `"None"`; (3) `requires_human_review` was bool but serialized as `"False"` instead of `"0"`. Standalone `scripts/verify_audit_chain.py` reports PASS. |

---

## Features In Progress

_None — Day 1-2 complete, Day 3 (ML features + LightGBM + SHAP) next._

---

## Pending Features

The full backlog lives in `TODO.md`. Top-level buckets (priority order):

1. ✅ **Synthetic data generator** — 7 ring types (4 obvious + 3 adversarial), seeded reproducibility, time-based split
2. ✅ **Graph builder + community detection** — NetworkX + Louvain + ring heuristics
3. **Feature engineering + LightGBM model** — 35 features, SHAP explainer, DiCE counterfactual
4. **Audit trail + counterfactual + bias audit** — hash-chained log, FPR gap audit
5. **Database + API + Razorpay webhook** — FastAPI routers, signature verification
6. **Dashboard + adversarial tests + drift detection** — Streamlit multi-page, CI gates
7. **CI/CD + README + pitch video** — docker-compose, GitHub Actions, 5-min video

---

## Known Bugs

_None reported — no code exists._

## Known Risks

| Risk | Impact | Mitigation |
|------|--------|------------|
| Time pressure (deadline 5 Sep 2026) | High | Strict 7-day build order in blueprint section 28; "done" criteria enforced |
| Random train/test split (data leakage) | Critical | Time-based split enforced; CI test rejects random splits |
| Family customers flagged as fraud rings | High | Device-sharing heuristic requires 60-min coincidence window |
| Webhook signature broken on non-ASCII bodies (₹) | High | Raw-bytes signature verification + regression test fixture |
| PII leakage | Critical | Hash at ingestion; SQLAlchemy event listener; pre-commit hook |
| Model drift after deployment | High | PSI/KS drift suite; active learning loop; model versioning |
| Bias against Tier-3 city customers | High | Per-subgroup bias audit in CI with hard 5pp FPR gap gate |
| Graph visualisation frame in pitch video crashes | Medium | Pre-record terminal output; static PNG fallback |
| SHAP waterfall render in Streamlit fails | Medium | Half-day buffer on Day 4 |
| Demo fails live in pitch | Critical | Pre-record video; offline mode fixture available |

---

## Technical Debt

_None — pre-implementation state._

---

## Blockers

_None._

---

## Next Milestone

**Sprint 7 wrap-up — Pitch video production**

Exit criteria:
- 5-minute pitch video recorded with frame-by-frame script from blueprint section 27
- Captions included, ≤ 100 MB, ≤ 720p
- Video demonstrates: graph demo (Ring Explorer), live scorer (SHAP waterfall), failure case, metrics, defense-only guarantee

---

## Recommended Next Task

Per TODO.md, the only remaining critical task is:

```
[ ] T-CRIT-026 — Record pitch video (script ready in blueprint section 27)
```

After recording:
1. Add video link to README.md
2. Update AGENT.md to link to the final pitch
3. Submit to Razorpay AI Buildathon portal

---

## How to Update This File

Update **on every PR merge** that changes the state. Specifically:

- "Status by Layer" — flip to "In progress" / "Done" as features ship
- "Completed Features" — append the new feature with the merge date
- "Known Bugs" — append when discovered, remove when fixed (reference the fix PR)
- "Last Updated" — bump to the merge date

Do not edit history. Add to history; correct mistakes with new entries.