# Product — Abuse-Ring Sentinel

> *The product story behind the code. Read this if you want to understand **why** Abuse-Ring Sentinel exists, **who** it serves, and **how** we measure success. For the technical design, see `Blueprint Razorpay AI Buildathon AI Risk Manager.md`. For how to run it, see `README.md`.*

---

## One-liner

Abuse-Ring Sentinel detects coordinated fraud rings in payment transactions by reading the relationships between entities — not just the rows — and routes every flagged decision to a human reviewer with a full, auditable explanation.

---

## The Problem

India's digital payments market is a ₹200+ lakh-crore ecosystem. Fraud is a real, growing, evolving tax on every transaction.

The fraud that hurts merchants most is not the lone bad actor. It is the **network**:

- A fraudster in Lucknow registers 12 synthetic identities, all using the same burner device, all transacting through the same Mumbai merchant, all splitting amounts just under the ₹5,000 velocity threshold so no single transaction trips a rule.
- A mule chain in Bangalore receives small UPI transfers from 50 compromised accounts, aggregates them, and cashes out before the day ends.
- A "polymorphic" ring in Delhi uses no shared device, no shared IP — only a shared merchant and a shared dispute cascade. Pure per-account signals miss it entirely.

Rule-based fraud systems catch the lone actor and miss the network. They are also easy for fraudsters to evade: rotate the device, rotate the IP, stay below the threshold. The bad guys learn the rules faster than the rules can be updated.

Meanwhile, every false positive — a legitimate customer wrongly flagged — costs the merchant money and trust. A frozen cart at checkout is a lost customer. A customer who feels harassed by repeated verification calls churns.

**The open problem:** How do you detect coordinated fraud rings in real time, explain every decision in plain English, and avoid the trap of being either too noisy (rule-based) or too opaque (deep model)?

That is the problem Abuse-Ring Sentinel is built to solve.

---

## The Users

Three personas. The system serves each differently.

### Persona 1 — Risk Analyst ("Ravi")
Sits in a Razorpay Trust & Safety pod. Triages flagged transactions. Has 30 seconds per case. Cares about:
- **Signal quality** — show me the one transaction I should look at, not 100.
- **Explanation** — tell me *why* this was flagged. Don't make me reverse-engineer your model.
- **Reversibility** — if I disagree, can I close this case quickly without your system fighting me?

Ravi uses the **Live Scorer** and **Audit Trail** pages of the dashboard. He works through 200 cases a day.

### Persona 2 — Risk Manager ("Priya")
Owns the fraud loss line item on the Razorpay P&L. Reports quarterly. Cares about:
- **Aggregate metrics** — are we catching more rings? Are false positives within budget?
- **Bias audit** — are we over-flagging a region, a payment method, a customer segment?
- **Drift signals** — is fraud changing faster than the model is updating?

Priya uses the **Overview** and **Metrics** pages. She is the audience for the docs/metrics_report.md and docs/bias_audit.md.

### Persona 3 — Merchant ("Meera")
Runs a 5,000-order/day D2C store. Receives fraud-related holds and chargebacks. Cares about:
- **Customer friction** — will my customers get wrongly blocked?
- **Recovery** — when I do lose a chargeback, did the system try to help me?
- **Transparency** — can I understand why a customer of mine was held?

Meera does not interact with Abuse-Ring Sentinel directly. She interacts with Razorpay's merchant dashboard, which consumes the verdict the Sentinel produces. She is the **downstream consumer** of every score.

---

## The Value

Three concrete, measurable value propositions.

### 1. Catch the network, not just the actor
Rule-based systems catch individuals. Abuse-Ring Sentinel catches the **ring** — the 8 synthetic identities sharing a device, the 4 mules moving money in a chain, the 6 accounts aging their way into a fraud burst. On the synthetic dataset, **7 of 7 planted rings** are detected, including 3 adversarial variants designed to defeat single-signal detectors.

### 2. Explain every decision
Every score is paired with a SHAP explanation ("here are the top 5 features that drove this score") and a counterfactual ("if the customer had done X, the decision would have been PASS"). The merchant can act on it. The analyst can defend it. The regulator can audit it. No black boxes.

### 3. Defend every decision
The audit chain is hash-chained and append-only. Three months from now, you can prove exactly which model version decided what, against which evidence, for at the merchant. The system never blocks a payment, never charges a customer, never mutates a merchant's state. It detects, flags, escalates. A human closes the loop.

---

## User Stories

Five stories the product must serve.

### Story 1 — Triage a flagged transaction
> **As Ravi the analyst, when a webhook fires payment.captured with risk_score 0.91, I want the dashboard to show me the transaction, the SHAP waterfall, and the ring it belongs to, so that I can decide in under 30 seconds whether to hold it or release it.**

Acceptance:
- One click from webhook to live score display.
- SHAP waterfall rendered in under 2 seconds.
- Ring membership visible: which ring, how many members, how active.
- Counterfactual visible: "if amount was ₹1,500 less, decision would be FLAG."

### Story 2 — Review a detected ring weekly
> **As Priya the risk manager, every Monday I want to see a list of newly detected rings with their risk scores and human-review status, so that I can allocate analyst time and report progress to leadership.**

Acceptance:
- Overview page shows ring count by status (WATCH / SUSPICIOUS / HIGH_RISK / CLEARED).
- Filtering by date range, status, risk score band.
- Export to CSV for the leadership deck.

### Story 3 — Audit a specific decision
> **As a Razorpay compliance officer, three months after a chargeback dispute, I want to retrieve the exact model version, the input features, and the audit trail entry for the disputed payment, so that I can defend Razorpay's fraud determination in court.**

Acceptance:
- Audit trail searchable by transaction_id.
- Each entry shows model_version, graph_version, top features, hash chain integrity.
- `verify_chain_integrity()` returns True.

### Story 4 — Onboard a new merchant
> **As a Razorpay integrations engineer, when a new merchant joins, I want to plug the Sentinel into their payment webhook in under 10 minutes, with no merchant-side engineering beyond copying a webhook URL.**

Acceptance:
- One curl command to register the webhook.
- One environment variable to point at Razorpay test-mode.
- README has a copy-pasteable example.

### Story 5 — Honest metrics
> **As a Razorpay ML evaluator, when I review the application, I want to see precision, recall, FP cost, ring detection rate, and an ablation study comparing rules-only / ML-only / graph-only / full, so that I can see whether the graph layer is doing real work.**

Acceptance:
- `docs/metrics_report.md` generated by `pipelines/run_evaluation.py`.
- `docs/ablation.md` with 5-variant comparison.
- FP cost in INR with the explicit formula and tunables.

---

## Success Metrics

How we know the product is working. Numbers below are **targets for v1.0** (the hackathon submission); the real values land in `docs/metrics_report.md` after evaluation.

### Detection quality (the bar the buildathon sets)

| Metric | Target | Why |
|--------|--------|-----|
| AUC-ROC (held-out 18 days) | ≥ 0.90 | Threshold-independent quality |
| AUC-PR (held-out 18 days) | ≥ 0.80 | Right metric for imbalanced data |
| Precision @ optimal F1 | ≥ 0.80 | At threshold ≈ 0.60 |
| Recall @ optimal F1 | ≥ 0.80 | We don't miss many |
| Ring detection rate | ≥ 7 / 7 planted | Catches the rings, including adversarial |
| Bias audit (FPR gap) | < 5pp | No subgroup gets over-flagged |

### Business impact

| Metric | Target | Why |
|--------|--------|-----|
| False positive cost (₹) | Below 70% of fraud prevented | The system pays for itself |
| Net savings | Positive at optimal threshold | The system makes money |
| Analyst time per case | < 30 seconds | Don't make triage harder |
| Audit chain integrity | 100% verified | No silent corruption |

### Engineering quality

| Metric | Target | Why |
|--------|--------|-----|
| Test coverage | ≥ 80% line, ≥ 70% branch | Confidence to refactor |
| Critical path coverage | ≥ 90% (audit, security, ml/) | Highest-risk code, highest scrutiny |
| Mutation test kill rate | ≥ 60% (rules + decision logic) | The tests actually test |
| p99 score latency | < 100ms | Live scorer is a hot path |
| Audit chain verify (10k entries) | < 500ms | Routine audit query |

### Adoption (post-hackathon)

These matter for the internship but are out of scope for v1.0:

- Number of Razorpay merchants opted into webhook delivery.
- Number of rings reviewed weekly by Ravi and Priya.
- Time-to-detection: from ring first transaction to ring flag.

---

## Non-Goals

The product is defined as much by what it doesn't do as what it does.

**We do not:**

- ❌ **Block a payment.** The system scores and escalates. A human closes the loop. This is the defense-only guarantee.
- ❌ **Charge back or refund.** That's a Razorpay policy decision, not a model decision.
- ❌ **Mutate merchant state.** The system never calls a mutation endpoint on a merchant's behalf.
- ❌ **Reveal customer identity.** PII is hashed at the boundary. The model never sees plaintext.
- ❌ **Pretend to be perfect.** When the model is uncertain, it falls back to rules and flags for human review. We say so in the response.
- ❌ **Replace the analyst.** The product augments the analyst. It does not automate the decision.

**We explicitly avoid:**

- ❌ Deep graph neural networks at this stage. GNNs are SOTA on benchmark fraud datasets but require GPU inference, dynamic-graph retraining, and a heavier explainability story than a 7-day build allows. The graph signal is captured via Louvain + hand-engineered contamination features.
- ❌ Learned drift detectors. A learned threshold is a learned way to ignore regressions. PSI / KS tests with hard, interpretable thresholds are the right call.
- ❌ Putting a model behind compliance checks. Hashing, blocklist lookup, threshold logic — all deterministic, auditable, explainable. ML would be anti-pattern here.

---

## Scope

### v1.0 — Hackathon submission (5 September 2026)

In scope:
- Synthetic data generator with 7 ring types (4 obvious + 3 adversarial).
- Graph builder, community detection, ring heuristics.
- LightGBM risk scorer with SHAP explanations.
- Counterfactual explanations.
- Hash-chained audit trail.
- Bias audit (per-subgroup FPR).
- Drift detection (PSI / KS test).
- FastAPI webhook integration with Razorpay test-mode.
- Streamlit dashboard (5 pages: Overview, Ring Explorer, Live Scorer, Metrics, Audit).
- Docker compose for local dev.
- GitHub Actions CI (4 gates: lint, type-check, test, docker build).
- Public GitHub repo + 5-minute pitch video.

Out of scope for v1.0 (future backlog):
- Production scale: Neo4j for graph, PostgreSQL for OLTP, Kafka for streaming.
- Online learning: replace static LightGBM with online learner that updates in real time.
- Multi-tenancy: per-merchant models and contamination.
- Active learning at scale: continuous analyst feedback → model retraining.
- Slack/Teams alerting on drift and bias.

### v2.0 — Internship phase (September 2026 onward)

If hired, the v2.0 scope is shaped by the internship program. Candidate directions:

- Integrate with Razorpay's production payment flow (test-mode first, then 1% canary, then 100%).
- Add temporal graph neural networks (TGN, DyRep) for the production-scale graph.
- Build the active learning loop end-to-end with Razorpay's analyst tooling.
- Add multi-region replication.
- Build the merchant-facing dashboard.

---

## User Journey

The end-to-end flow of a fraud detection event.

```
1. Merchant's customer pays via Razorpay checkout.
   ↓
2. Razorpay fires payment.captured webhook to /webhooks/razorpay.
   ↓
3. Sentinel verifies HMAC signature (HMAC-SHA256 on raw body bytes).
   ↓
4. Sentinel maps Razorpay payment schema to internal transaction.
   ↓
5. Sentinel extracts 35 features:
   - 8 behavioural (from customer's historical transactions)
   - 9 graph (degree, betweenness, contamination)
   - 9 transaction (amount, time, method)
   - 5 velocity (tx_count in 1h, 24h)
   - 4 network (device_tx_count, ip_subnet_tx_count)
   ↓
6. LightGBM produces risk_score ∈ [0, 1] and confidence.
   ↓
7. Decision logic:
   - risk_score ≥ 0.75 → ESCALATE (human review required)
   - 0.50 ≤ risk_score < 0.75 → FLAG (add to watch list)
   - risk_score < 0.50 → PASS
   ↓
8. SHAP top-5 features computed if risk_score ≥ 0.50.
   Counterfactual computed if risk_score ≥ 0.50.
   ↓
9. Audit log entry written (hash-chained, append-only).
   ↓
10. Response returned to Razorpay webhook caller:
    - decision, risk_score, ring_id, audit_log_id
    - top_features (if FLAG/ESCALATE)
    - counterfactual (if ESCALATE)
    ↓
11. If ESCALATE: transaction added to analyst queue.
    ↓
12. Analyst reviews in dashboard, clicks CONFIRMED_FRAUD or FALSE_POSITIVE.
    ↓
13. Analyst feedback flows to active learning loop.
    ↓
14. Weekly: model retrained on (training set ∪ analyst feedback).
```

The whole loop, from webhook to response, targets p99 < 100ms.

---

## Product Risks

What could make this product fail, and how we mitigate.

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Model is wrong in production | High | High | SHAP + counterfactual + human-in-the-loop = no irreversible action on model alone |
| PII leaks | Low | Critical | Hash at ingestion, ORM event listener, pre-commit guard, no model touches plaintext |
| Family customers flagged as fraud rings | Medium | Medium | 60-min device coincidence window requirement; tested |
| Webhook signature broken on ₹ symbol | Medium | High | Raw-bytes signature verification, regression test fixture |
| Bias against Tier-3 city customers | Medium | High | Bias audit in CI with 5pp FPR gap gate |
| Demo fails in pitch video | Medium | Critical | Pre-record terminal output, half-day buffer on Day 4, offline fixture available |
| Model drift after deployment | High | Medium | Weekly PSI/KS suite, active learning, model versioning |
| Hackathon scope exceeds 7 days | High | High | Strict 7-day plan in blueprint section 28; no scope creep |

---

## Acceptance Criteria

v1.0 is **shippable** when **all** of the following are green:

| # | Criterion | Pass mark |
|---|-----------|-----------|
| 1 | `make bootstrap` runs on a fresh clone | green, no manual steps |
| 2 | `pytest -q` is green | coverage ≥ 80% |
| 3 | `python -m pipelines.run_evaluation` produces a non-placeholder metrics report | AUC-PR > 0.75 |
| 4 | `docker compose up` starts api + dashboard + db | all three healthy |
| 5 | Bias audit gate | FPR gap < 5pp across all subgroups |
| 6 | Adversarial test gate | model robust to email typo and amount jitter |
| 7 | `python -m demo.run_razorpay_e2e --offline` | end-to-end loop completes in < 60s |

If any fails, the video cannot ship. Nothing destroys credibility faster than a broken demo.

---

## Stakeholders

| Stakeholder | Role | What they care about |
|-------------|------|----------------------|
| Razorpay panel | Evaluator | Problem taste, build quality, AI judgment, failure recovery |
| Ravi (analyst) | Day-to-day user | Triage speed, signal quality |
| Priya (manager) | Strategic user | Aggregate metrics, bias posture |
| Meera (merchant) | Downstream consumer | Customer friction, transparency |
| Engineering team (post-hire) | Build & operate | Maintainability, observability, incident response |
| Regulator (hypothetical) | External auditor | Audit chain integrity, PII handling, defense-only guarantee |

---

## Glossary

Plain-English definitions for the non-obvious terms.

- **Fraud ring** — A coordinated group of synthetic or compromised accounts operated by a single fraudster or fraud organization.
- **Mule account** — A bank or wallet account used by a fraud ring to receive and aggregate stolen funds before cashing out.
- **Burner domain** — A throwaway email domain (tempmail.xyz, guerrillamail.com) used to register synthetic accounts. Listed in `data/seed/reference_data.json`.
- **Velocity threshold** — A per-account transaction limit (₹5,000, ₹10,000) used by rule-based systems. Fraud rings stay just below it.
- **Mule chain** — A sequence of mule accounts A → B → C → D, used to obscure the originator of stolen funds.
- **Polymorphic ring** — A fraud ring that uses no shared device, no shared IP, only shared merchant and dispute pattern. Hardest to detect per-account.
- **Account age evasion** — A fraud ring that ages its accounts for 30+ days with legitimate-looking history before exploiting it.
- **Contamination score** — Per-node (customer / device / IP / etc.) score that captures how much ring risk has propagated to that node.
- **Defense-only** — The architectural property that the system never blocks, charges, or mutates state. It detects and escalates; humans act.
- **Audit chain** — A hash-chained, append-only log where every entry's hash includes the previous entry's hash. Tampering with any entry breaks the chain. `verify_chain_integrity()` returns True if the chain is intact.
- **SHAP** — SHapley Additive exPlanations. A method to attribute a model's prediction to individual features. Higher SHAP value = more contribution to the score.
- **Counterfactual** — The smallest change to a transaction's features that would flip the decision (e.g., "if amount was ₹1,500 less, decision would be PASS").
- **AUC-PR** — Area Under the Precision-Recall Curve. The right metric for imbalanced data (where fraud is 3% of transactions).

---

## One Page Summary

If you read nothing else, read this.

**What:** A defense-only fraud ring detection system for Razorpay's payment ecosystem.
**Who:** Risk analysts, risk managers, and downstream merchants.
**Why:** Rule-based systems miss coordinated fraud networks. Deep models are opaque. Neither explains decisions in plain English.
**How:** Graph intelligence (Louvain community detection) + LightGBM risk scorer + SHAP/counterfactual explanations + hash-chained audit trail.
**Success:** AUC-PR > 0.80 on held-out test set. 7/7 planted rings detected. FP cost below 70% of fraud prevented. Bias audit passes with FPR gap < 5pp.
**What we don't do:** Block payments, charge customers, mutate merchant state, reveal customer identity, pretend to be perfect, replace the analyst.

---

*This document is the product brief. It evolves as the team learns from buildathon feedback. Engineering details live in the blueprint. Engineering conventions live in `AGENT.md`. Live sprint state lives in `PROJECT_STATUS.md`. Roadmap lives in `TODO.md`. Version history in `CHANGELOG.md`.*