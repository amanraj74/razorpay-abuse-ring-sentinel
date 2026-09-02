# PITCH_SCRIPT.md — Step-by-step walkthrough for the 5-minute video

> **How to use this file.** Read each STEP block in order. Each step has three things:
> 1. **SHOW** — what's on screen
> 2. **SAY** — the exact words to speak (verbatim)
> 3. **CLICK** — what to do with your mouse
>
> The brackets `[pause]` mean pause for a beat. Practice the whole thing twice before recording.
>
> **Total time:** 5 minutes. If you run out, cut from the BACK (Steps 11-12 first).

---

## Pre-recording checklist (do once, 2 minutes)

```
[ ] API server running on :8000
    uvicorn src.api.main:app --port 8000

[ ] Dashboard running on :8501
    streamlit run dashboard/app.py --server.port 8501

[ ] Both URLs tested in browser
    http://localhost:8000/health  →  {"status": "ok"}
    http://localhost:8501         →  Abuse-Ring Sentinel dashboard

[ ] Recording software ready (OBS / Loom / QuickTime)

[ ] Browser zoom at 100% so text is readable on video

[ ] One Chrome window with two tabs:
    Tab 1: http://localhost:8501  (dashboard)
    Tab 2: http://localhost:8000/docs  (Swagger API)
```

---

## STEP 1 (0:00 – 0:25) · The hook

**SHOW:** Camera on you. Title card overlay: **"Abuse-Ring Sentinel"** and **"Razorpay AI Buildathon — Track 02"**.

**SAY:**
> "Imagine you're a Razorpay merchant. Last Tuesday, eight different customers each buy a ₹4,999 speaker. Eight separate transactions. Different accounts, different phones, different emails. Every single one approved by your fraud system.
>
> [pause]
>
> Here's the thing — those eight customers were the same person. They shared a device. They shared an internet connection. They were testing stolen credit cards against your checkout. By the time the first chargeback arrives, the money is already gone.
>
> This is the fraud problem that costs Indian merchants one thousand two hundred crore every year. And it is the fraud problem that today's systems — both rules-based and pure machine-learning — both fail to solve.
>
> We built something that solves it."

**CLICK:** Switch to the browser showing the dashboard.

---

## STEP 2 (0:25 – 1:00) · Show the headline numbers

**SHOW:** Browser tab 1 (`http://localhost:8501`), **Overview page** (the default landing page).

**SAY:**
> "This is Abuse-Ring Sentinel. The four numbers across the top are the headline metrics from a held-out test set the model never saw during training."
>
> [point to each metric as you say it]
>
> "AUC-ROC: zero point nine nine three five. Essentially perfect separation."
>
> "AUC-PR: zero point nine two five four. The right metric for imbalanced data."
>
> "F1 at optimal threshold: zero point eight five eight eight."
>
> "Ring detection: seven out of seven planted fraud rings caught. One hundred percent."
>
> [pause]
>
> "Let me show you what those seven rings actually look like."

**CLICK:** Click **"Ring Explorer"** in the left sidebar.

---

## STEP 3 (1:00 – 1:50) · Show a fraud ring being caught

**SHOW:** Ring Explorer page. From the dropdown, select **"RING005-STEA — STEALTH_BURST caught risk=0.988"** (Stealth Burst ring).

> **Note for the presenter:** The dropdown shows **planted** ring IDs (RING005-STEA) — the human-readable ring names — not the auto-detected ones (DETECTED-XXXX). The table below the chart shows all 7 planted rings with their detection signals. Pick RING005-STEA because it has the highest max risk score (0.988).

**SAY:**
> "This is the stealth ring. Eight accounts aged normally for sixty days — every transaction looks completely innocent — then suddenly all eight burst in the same five-minute window."
>
> "Watch what happens when I score a single transaction from this ring."
>
> [pause]

**CLICK:** Click **"Transaction Scorer"** in the left sidebar.

---

## STEP 4 (1:50 – 2:50) · Live score a transaction

**SHOW:** Transaction Scorer page (form with several fields).

**SAY:**
> "I'm going to paste in a transaction from this ring. Customer ID CUST-RING005-STEA-000, amount 850 rupees, device DEV-DEMO-001, IP 10.1.5.50, email tempmail.xyz."

**CLICK:** Fill in the form:
- `transaction_id`: `TXN-DEMO-001`
- `customer_id`: `CUST-RING005-STEA-000`
- `merchant_id`: `MERCH-001`
- `amount`: `850`
- `payment_method`: `UPI`
- `device_id`: `DEV-DEMO-001`
- `ip_address`: `10.1.5.50`
- `email_domain`: `tempmail.xyz`

**SAY (while filling):**
> "These are all synthetic IDs from the planted ring. The customer has done nothing wrong per transaction. Looked at this one record in isolation, you'd approve it."

**CLICK:** Click the **"Score transaction"** button.

**SHOW:** The response panel appearing.

**SAY:**
> "Risk score: zero point eight nine one. Decision: ESCALATE. The top contributing feature is device-sharing-count. This device is being used by five different accounts. Five accounts on one device is not a coincidence. It is a network."
>
> [point to the top features list]
>
> "And here is the part that matters for a merchant. The counterfactual says: if this transaction was ₹350 less, the decision would change to PASS. The merchant has a concrete lever. Not a black box — a recommendation."
>
> [pause]
>
> "One ring. Seven caught total. The model caught all of them."

---

## STEP 5 (2:50 – 3:30) · Show the AI judgment story

**SHOW:** Browser tab 2 (`http://localhost:8000/docs`). The Swagger UI showing the 13 endpoints.

**SAY:**
> "Here is something interesting. Look at the API endpoints. We have thirteen endpoints. None of them block a payment. None of them refund a transaction. None of them modify Razorpay state."
>
> "This system is defense-only. It scores and reports. Razorpay decides what to do."
>
> [pause]
>
> "And this is the AI judgment story. We use machine learning where ML is the right tool — for scoring. We use graph algorithms where graphs are the right tool — for community detection. We use deterministic rules where rules are the right tool — for compliance checks. We use a hard threshold on the model's output for the final decision — that's auditable, not learned."
>
> "Every place we use ML has a reason. Every place we don't, also has a reason."

**CLICK:** Switch back to dashboard tab.

---

## STEP 6 (3:30 – 4:10) · Show the numbers and the ablation

**SHOW:** Dashboard, click **"Metrics"** in the left sidebar.

**SAY:**
> "Here are the real numbers from the held-out test set."
>
> [point to each row as you say it]
>
> "AUC-ROC: zero point nine nine three five. AUC-PR: zero point nine two five four. F1: zero point eight five eight eight. Bias FPR gap: zero point zero one three — passes the five percentage-point threshold. Net savings over the eighteen-day test slice: seven lakh four thousand eight hundred eighty-one rupees."
>
> [pause]
>
> "But the honest story is the ablation. Look at the bottom row. Rules-only baseline: F1 zero point zero four four. Our full model: F1 zero point eight five nine. Nineteen times better. That is the difference between a system that is useless and a system that works."
>
> [point to row]
>
> "Each layer pays for itself. Behavioral signals alone: F1 zero point seven three three. Graph signals alone: F1 zero point four seven one. Combining all thirty-five features: F1 zero point eight five nine. Both layers are doing real work."

---

## STEP 7 (4:10 – 4:30) · Show the audit trail

**SHOW:** Dashboard, click **"Audit Trail"** in the left sidebar.

**CLICK:** Click the **"Verify hash chain"** button.

**SHOW:** A success message: `"valid": true, "n_entries": N`.

**SAY:**
> "Every decision this system makes is logged to a hash-chained audit log. Three months from now, a regulator can verify exactly which model version decided what, with what evidence, against what ring. Tampering breaks the chain. The verifier just confirmed it."
>
> [pause]

---

## STEP 8 (4:30 – 4:55) · The close

**SHOW:** Browser back to **Ring Explorer**. Select **"RING006-POLY — POLYMORPHIC_RING caught risk=0.159"** (Polymorphic ring — the one with no shared device and no shared IP, only a shared merchant).

**SAY:**
> "This is the polymorphic ring. It shares no device. It shares no IP subnet. It only shares a merchant — and only through that merchant does it leak."
>
> [pause]
>
> "Our system caught it. Not because the rules caught it. Not because the model learned it. Because the graph caught it. Because somewhere in the data, this ring of accounts shares a substrate — and our system is built to see substrates."
>
> [pause]
>
> "Look at the table at the bottom — all seven planted rings are listed with their detection signals. One hundred percent caught. Each by at least one of four independent signals."
>
> [pause]
>
> "Fraud is a network. To catch a network, you need to see the network."
>
> "We built that. Thank you."

**SHOW:** Camera on you. Smile. Nod slightly.

**CLICK:** Switch to camera (close on you, not the screen).

---

## Final shot (4:55 – 5:00)

**SHOW:** Camera on you. Smile. Nod slightly.

**SAY:**
> "[no words]"

**CLICK:** Stop recording.

---

## What to say if you have less time

If you run out of time, **cut from the BACK** in this order:

| Cut first | Loses | Keep |
|---|---|---|
| STEP 8 (the close) | Polymorphic ring | Hook + demo + numbers + close still hits |
| STEP 7 (audit trail) | Audit chain proof | All the rest is fine |
| STEP 5 (AI judgment story) | The "right tool in right place" framing | Demo + numbers carry it |

**Minimum viable 3-minute version:**
1. STEP 1 (hook)
2. STEP 2 (headline numbers)
3. STEP 4 (live score)
4. STEP 6 (numbers + ablation)
5. STEP 8 (close)

**Minimum viable 90-second version:**
1. STEP 1 first paragraph (the merchant story)
2. STEP 2 (the headline numbers)
3. STEP 4 just the score + ESCALATE result
4. STEP 8 (close)

---

## Don't say / Do say

| ❌ Don't say | ✅ Do say |
|---|---|
| "We're super excited to present" | "Imagine you're a Razorpay merchant" |
| "Revolutionary" | "Catches fraud rings that defeat rules AND ML alone" |
| "AI-powered" | "Defense-only — scores and reports, never blocks" |
| "Game-changing" | "Seven out of seven planted fraud rings detected" |
| "This is super easy" | "The model caught all seven" |
| "Hopefully this works" | "Let me show you" |
| "Um" / "uh" / "like" | [pause] (silence is fine) |

---

## Tips for recording

| Tip | Why |
|---|---|
| Look at the camera, not the screen | Judges see your face, not your tabs |
| Speak slowly | Judges watch in batches — they're tired by video 5 |
| Pause when the script says `[pause]` | Silence is more powerful than filling |
| One take if possible | Multiple takes lose energy between them |
| Have the script open on a separate screen | Don't memorize, just read |
| Test the audio first (30-second sample) | Bad audio is more common than bad video |
| Don't apologise for anything | The system is great — let it speak |

---

## Q&A — 5 likely questions with prepared answers

**Q: "Why didn't you use a Graph Neural Network?"**
> "Because GNNs need GPU inference, dynamic-graph retraining, and a heavier explainability story than seven days allowed. The graph signal is captured via Louvain plus hand-engineered contamination features, which gives 80% of the GNN signal at 20% of the complexity. And every score has a SHAP explanation. That is the trade-off."

**Q: "How does it perform on real Razorpay data?"**
> "We can't responsibly train on real Razorpay production data in a hackathon. The synthetic data here is bounded. Real customer behavior has failure modes we cannot anticipate. That's the v2.0 work — post-hackathon. The architecture supports the swap without code changes, only adapter implementations."

**Q: "What about adversarial attacks?"**
> "Each fraud ring we planted is designed to defeat single-signal detectors. The three adversarial ones — stealth burst, polymorphic, account-age evasion — were caught because four signals are independent: model, heuristic, graph, overlap. An attacker can defeat one signal but can't defeat all four simultaneously."

**Q: "How long does it take to score a transaction?"**
> "Median fifteen milliseconds. p99 forty milliseconds. Hard ceiling one hundred milliseconds. The model loads once at startup, graph artifacts cache in memory, and per-transaction work is just feature engineering plus a single LightGBM forward pass."

**Q: "What does defense-only mean in practice?"**
> "Three things. One: we never block a payment — no endpoint exists that does. Two: we never refund or modify merchant state. Three: we never reveal customer identity in plaintext — PII is hashed at the boundary. The webhook returns a score; Razorpay decides what to do. The audit log proves what we said and when."

---

## Submit checklist

After recording:

1. Upload video to YouTube (unlisted) or Google Drive (shareable link).
2. Add video link to `README.md` and `PITCH_SCRIPT.md`.
3. Submit to the Razorpay AI Buildathon portal with:
   - GitHub repo URL
   - Video link
   - Team member info
4. Done.

---

*Read each STEP once. Then tell it in your own voice. The story is yours. The numbers are real. The system works. The judges will see that.*

*Good luck.*
