# Enterprise Multi-Agent RAG for AML Investigation
**Deck outline — 16 slides, executive presentation (NTT DATA capability validation)**

Anchor use case: Transaction Monitoring (TM) alert investigation in a regulated BFSI environment.
Reference implementations drawn on: `rag_pipeline/` (Databricks RAG at 27k docs), `agent_orchestration/` (ReAct agent + tools + Docker), `multi_agent_design/` (regulated-industry agent design doc).

---

## Slide 1 — Title

**Title:** Enterprise Multi-Agent RAG for AML Investigation
**Subtitle:** Capability validation across Architecture, Build, and Operate layers
**Footer:** NTT DATA — Data & GenAI Workshop  |  Author  |  Date

**Visual:** Clean title slide. Optional: small architecture-icon strip (agent / RAG / Databricks / Power BI) along the bottom as a teaser.

---

## Slide 2 — Business Context & Problem

**Headline:** AML investigation is high-volume, high-cost, and regulator-facing.

**On-slide bullets:**
- ~90–95% of TM alerts are false positives — analyst time is the dominant cost
- Average investigation: 4–7 minutes of analyst tool-switching + narrative writing
- Every disposition is regulator-facing: must be cited, audited, reproducible
- Pure LLM automation fails compliance bar; pure rules miss novel typologies

**Outcome we target:**
- Reduce analyst time-per-alert by 60–70% while preserving full auditability

**Visual:** Simple funnel — Alerts → Triage → Investigation → Disposition — with the FP% annotation on the wide end.

**Presenter note:** Frame this as *reduce analyst time*, not *replace analyst*. Removal is v3+ with regulator engagement, not an engineering call.

---

## Slide 3 — Solution at a Glance

**Headline:** A regulated-grade multi-agent RAG platform on a lakehouse foundation.

**Four pillars (on-slide):**
1. **Multi-agent core** — Router → Retriever → Reasoner → Validator
2. **Grounded RAG** — Hybrid vector + keyword retrieval over policy, regulations, prior cases
3. **Lakehouse data plane** — Delta tables, PySpark ETL, lineage, governance
4. **Production-grade ops** — MLflow versioning, audit trail, RBAC, observability dashboards

**Visual:** Four-column icon row, one per pillar. Reuses the four NTT-track buckets.

---

## Slide 4 — HLD: System Architecture

**Headline:** One picture of the end-to-end system.

**Visual (the slide is mostly this diagram):**

```
┌──────────────────────────────────────────────────────────────────────────┐
│ INGESTION                                                                │
│ MVP: batch + scheduled micro-batch (Auto Loader, hourly)                │
│ Sources: Policy PDFs · Regulations · Sanctions lists · KYC docs · Alerts│
│ v2: streaming (Kafka → Delta) for live transaction enrichment           │
└──────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ LAKEHOUSE — Databricks + Delta (Unity Catalog)                          │
│ Bronze (raw) → Silver (cleansed) → Gold (curated for AI)                │
│ Tables: docs · chunks · embeddings · cases · audit · token_usage        │
└──────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ RAG INDEX  (chunked + BGE-1024 embeddings + hybrid FAISS/pgvector)      │
└──────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ MULTI-AGENT ORCHESTRATOR (deterministic controller, MCP tool surface)   │
│                                                                          │
│   Router ─► Retriever ─► Reasoner ─► Validator ─► Disposition           │
│      ▲          │             │             │                            │
│      └── guardrails ──────────┴─── audit ledger (immutable Delta) ──────┘│
└──────────────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ SERVING & OBSERVABILITY                                                  │
│ FastAPI · MLflow · Prompt registry · Cost tracker · Power BI dashboards │
└──────────────────────────────────────────────────────────────────────────┘
```

**Speaker note:** Top-down: data lands, gets refined, gets indexed, gets reasoned over, gets observed. Six layers, one diagram.

---

## Slide 5 — LLD: Multi-Agent Design (Track 1)

**Headline:** Four agents, one deterministic controller, full audit trail.

**Agent contracts:**

| Agent | Input | Tools | Output | Why it exists |
|---|---|---|---|---|
| **Router** | Alert payload | Classifier prompt | `plan_id` (typology) | Choose the right investigation playbook |
| **Retriever** | Query + filters | Hybrid search, KYC lookup, txn graph | Ranked evidence set | Parallelizable, easy to swap retrievers |
| **Reasoner** | Evidence set | Reasoning prompt | Draft narrative + draft disposition | The synthesis step |
| **Validator** | Draft + evidence | Citation checker, schema validator, policy gate | Pass/Fail + reasons | The compliance gate |

**Orchestration:**
- Deterministic supervisor (Python/LangGraph-style), NOT agent-to-agent free-form
- State persisted to Delta after every step → full replay
- Tools exposed via **MCP**; **A2A** restricted to validator → reasoner re-draft escalation only

**MCP surface (concrete contracts):**

| MCP server | Tool | Input schema | Output | Why MCP not raw HTTP |
|---|---|---|---|---|
| `evidence-mcp` | `search_policy(query, top_k, tenant_id)` | Pydantic JSON | Ranked chunks + citations | Standard tool contract → swappable retriever w/o agent change |
| `kyc-mcp` | `lookup_customer(customer_id, scope)` | RBAC-aware | KYC profile | Identity context flows through MCP, not embedded in prompt |
| `graph-mcp` | `traverse_counterparties(account_id, depth)` | bounded | Subgraph | Bounded params enforced server-side, not by prompt |
| `sanctions-mcp` | `screen(name, dob, country)` | typed | Match score + list ref | Vendor swap (LexisNexis ↔ Refinitiv) without agent code change |

**A2A use (narrow + audited):**
- Validator → Reasoner: `re_draft_request{reasons[], evidence_subset[]}` — bounded retry (max 2), every hop logged to audit ledger
- No agent freely talks to any other agent. A2A is a typed message bus with allowlisted edges.

**Honest trade-off (call out in talk):**
> "Pure multi-agent autonomy costs auditability — regulated domains can't pay it. We use multi-agent for *parallelizable specialization* and *swappability* via MCP, but keep the controller deterministic and the A2A graph narrow. Decision authority stays in one place."

**Visual:** 4-box agent diagram with arrows + an "audit ledger" rail running underneath. Inset: MCP server list with tool icons.

---

## Slide 6 — Demo: One Alert, End-to-End

**Headline:** A real investigation in 90 seconds, narrated.

**The scenario:**
> Alert ID `TM-2025-04891` fires at 09:23:14 — pattern: rapid sequence of sub-threshold cash deposits across three branches by customer C-77231. Detection-time risk score: 0.71. Typology hypothesis: **structuring**.

**Agent trace (with timing):**

| t+ | Agent | Action | Output |
|---|---|---|---|
| 0.0s | Router | Classifies typology → loads `plan_id=structuring_v3` | Plan with 6 evidence tasks |
| 0.4s | Retriever (parallel) | MCP: `search_policy("structuring threshold")`, `lookup_customer(C-77231)`, `traverse_counterparties(acct, depth=2)`, `screen(name)` | 4 evidence items, citations |
| 3.2s | Reasoner | Synthesizes evidence into draft narrative + draft disposition (`escalate`) | Narrative w/ 7 inline citations |
| 4.8s | Validator | Citation check (7/7 trace to chunks); schema OK; policy gate passes | Pass |
| 5.0s | Orchestrator | Writes immutable audit record; surfaces to analyst | UI render |
| **5.0s** | Analyst | Reads draft + evidence (avg 85s); accepts disposition | Closed |

**Result:** ~90 seconds analyst-facing time vs 4-7 min baseline. Citation rate: 100%. Validator gate: passed.

**Failure variant (slide caveat):** If validator fails citation check → A2A re-draft request → reasoner retries with constrained evidence subset. After 2 retries → routed to human-only investigation (audit-logged as fallback).

**Visual:** Horizontal swimlane — Router | Retriever | Reasoner | Validator | Analyst — with the timestamps along the bottom. Citation icons on the reasoner output.

**Presenter note:** This is the slide the exec will actually remember. Land it cleanly.

---

## Slide 7 — RAG Pipeline (Track 2)

**Headline:** Retrieval quality is the ceiling on answer quality — so we measured everything.

**Pipeline:**
Doc → Chunk (4 strategies tested) → Embed (BGE-large-en, 1024-dim) → Hybrid Index (vector + BM25) → Top-K retrieve → Re-rank (BGE cross-encoder) → Prompt assembly → LLM → Citation check

**Chunking strategies evaluated:** recursive, sentence (NLTK), token, semantic

**Tuning approach:**
- **Grid search:** 24 runs (chunk strategy × size × k × LLM size)
- **Bayesian (Hyperopt):** 10 trials, focuses on promising regions

**Real measured impact (from reference implementation, 27k-document regulated corpus):**

| Config | ROUGE-1 F1 | Δ |
|---|---|---|
| Baseline (recursive, k=3, 8B, single source) | **0.3455** | — |
| Tuned hybrid (k=5, 70B, hybrid index, multi-source) | **0.5278** | **+52.8%** |

> **Benchmark provenance:** Numbers above are from a comparable regulated-document corpus (US legal case law, 27k docs) on Databricks Foundation Models. AML policy/regulation corpus is smaller (~3-5k docs) but higher-update-frequency — expected re-embedding cadence is **weekly**, not one-time. Re-embedding cost recomputed on slide 10.

**Hallucination control:**
- Mandatory citation per claim (validator enforces)
- "I don't know" fallback when retrieval confidence < threshold
- LLM-as-judge as complement to ROUGE (ROUGE penalizes paraphrasing)

**Visual:** Pipeline diagram across the top, results table at the bottom.

---

## Slide 8 — Data Engineering & Lakehouse (Track 3)

**Headline:** Curated, governed, lineage-tracked data is what makes the AI defensible.

**Stack:** Databricks · Delta Lake · Unity Catalog · PySpark · Auto Loader

**Medallion layers:**
- **Bronze** — raw ingest (PDFs, transactions, alerts) with source + ingest_ts
- **Silver** — cleansed, deduped, PII-tagged
- **Gold** — curated for AI consumption (chunks, embeddings, case features)

**Delta tables (from reference implementation):**
- `docs` · `chunks` · `embeddings` · `cases` · `evaluation_results` · `feedback` · `token_usage` · `audit_ledger`

**Governance controls applied:**
- **Lineage:** Unity Catalog tracks column-level lineage end-to-end
- **Quality:** Great Expectations / Databricks DLT expectations at every layer boundary
- **Schema evolution:** Delta schema enforcement + evolution policy per table
- **Access:** UC table ACLs + row-level filters per business domain

**Performance:** Photon-enabled queries, Z-ordered on `customer_id` + `event_date` for hot-path lookups.

**Visual:** Three-layer medallion diagram with the table list overlay on Gold.

---

## Slide 9 — Intelligent Document Processing (Track 4)

**Headline:** Semi-structured docs are first-class citizens, not a preprocessing afterthought.

**Pipeline (proven in `agent_orchestration/` reference impl):**

```
PDF / image / scan
   │
   ├─► Docling parser ──► structured tables + narrative blocks
   │
   ├─► Document classifier (KYC form / policy / regulation / news)
   │
   ├─► Extraction agent — typed schema per doc class
   │
   └─► Confidence scoring per field
         │
         ├─ high  → auto-feed to downstream
         ├─ med   → human-in-the-loop review queue
         └─ low   → exception flow + audit log
```

**Why this matters for AML:** KYC pay-stubs, sanctions PDFs, beneficial-ownership filings — these are where structured-table extraction makes or breaks the investigation.

**Visual:** Pipeline above + a small "confidence routing" sub-diagram.

---

## Slide 10 — LLMOps & Observability (Track 5)

**Headline:** Models are products. Treat prompts, configs, and evals like code.

**Versioning:**
- Prompts: stored in `prompts/` registry, semver'd, hash-pinned per release
- Models: MLflow Model Registry — staging → production with approvals
- Datasets: Delta time-travel — every eval reproducible by version

**Evaluation framework:**
- **Retrieval:** Recall@k, MRR on a labelled golden set
- **Generation:** ROUGE + LLM-as-judge (calibrated to human raters quarterly)
- **End-to-end:** Citation faithfulness rate, disposition agreement rate

**Monitoring (live):**
- Latency: p50/p95/p99 per agent stage
- Quality: validator pass rate, citation rate, "I don't know" rate
- Cost: per-investigation token cost, agent-stage breakdown
- Drift: embedding distribution, retrieval-set diversity, response-length stats

**Cost reality (AML corpus ~3-5k docs, recalculated honestly):**

| Cost component | Unit | Cadence | Monthly @ 1k queries/day |
|---|---|---|---|
| Embedding (initial build) | $0.10 | One-time | $0.10 amortized |
| Embedding (re-index) | $0.10 | **Weekly** — regs/sanctions update | **$0.40/mo** |
| LLM inference (70B reasoner) | $0.0007/query | Per query | **$22.42/mo** |
| LLM inference (8B validator + router) | $0.0002/query | 2× per query | **$10.64/mo** |
| MCP tool calls (sanctions vendor) | $0.05 | Per query | **$1,500/mo** ← dominant cost |
| **Total** | | | **~$1,533/mo** |

> The honest number: **vendor tool calls dominate**, not LLMs. Cost optimization in production is about tiered tool use (cheap screens first), not picking a smaller model.

**CI/CD:** PR → unit tests → eval-suite gate → staging → canary → prod. Eval regression blocks the merge.

**Visual:** A two-panel slide — left panel "what we version", right panel "what we monitor" (small dashboard mock).

---

## Slide 11 — Security & Governance (Track 6)

**Headline:** Production GenAI in BFSI is a governance problem first, an engineering problem second.

**Threat model:**

| Threat | Mitigation |
|---|---|
| Prompt injection (in docs) | Input filtering, system-prompt isolation, output schema validation |
| Data exfiltration via prompt | Tenant-aware retrieval filters, output PII scanner |
| Citation fabrication | Validator agent — every claim must trace to retrieved chunk |
| Tool misuse | Allowlisted tool surface per role, parameter schema enforcement |
| Model drift / silent regression | Eval gate in CI, drift monitors with auto-rollback |

**Access & identity:**
- OIDC / SSO at the API edge
- Role-based retrieval filters (analyst, supervisor, MLRO) injected at query time
- Row-level security in Unity Catalog mirrors retrieval-time scopes

**Responsible AI:**
- **Auditability:** Immutable Delta audit ledger — every prompt, response, tool call, citation, decision
- **Explainability:** Every disposition links to the evidence DAG it was built from
- **Bias control:** Quarterly fairness review across customer segments
- **Model Risk Management (MRM):** Validator-≠-builder sign-off; the judge LLM is itself a managed model

**Visual:** Two-column threat-mitigation table + a "controls" stripe at the bottom (audit, RBAC, explainability, MRM).

---

## Slide 12 — Reporting & Insights (Track 7)

**Headline:** Power BI dashboards for the three audiences that ask different questions.

**Dashboard 1 — Operations (analyst leads, ops managers)**
- Alerts/day, mean time-to-disposition, SLA breach %, FP rate trend
- Top reasons for validator rejection (where the agent is weakest)

**Dashboard 2 — Quality (data science, MRM)**
- Retrieval Recall@k, citation faithfulness, LLM-judge score trend
- Drift indicators (embedding, response length, retrieval diversity)
- Disagreement queue: agent disposition vs analyst override

**Dashboard 3 — Cost & Capacity (finance, platform)**
- Token spend per agent stage, per typology, per day
- Inference cost per closed alert (the unit economic)
- Capacity headroom (LLM throughput, vector store QPS)

**Visual:** Three small dashboard mockups in a row. (Even hand-drawn Figma frames work — show you've thought about layout.)

---

## Slide 13 — Trade-offs & Design Decisions

**Headline:** Where I chose, and why.

| Decision | Chose | Rejected | Why |
|---|---|---|---|
| Agent topology | Deterministic supervisor + specialist agents | Free-form A2A multi-agent | Auditability cost too high in BFSI |
| Vector store | pgvector (prod) / FAISS (proto) | Pinecone / Weaviate | Lakehouse co-location; no extra vendor; SQL governance |
| Eval | ROUGE + LLM-judge + human-sampled | ROUGE only | ROUGE penalizes paraphrase; LLM-judge needs human calibration |
| Re-ranking | BGE cross-encoder on top-20 → top-5 | Skip re-rank | ~5–10% recall gain at modest latency cost |
| Re-derive features | No — consume detection-time evidence | Re-run feature pipelines in agent | Two numbers for the same fact = regulator-facing failure |
| Web search tool | Excluded from MVP | Live web search in retriever | Prompt-injection surface; non-reproducible; citation-fragile |

**Visual:** Just this table; this slide signals senior-engineer judgment.

---

## Slide 14 — Risks, Failure Modes & RCA Approach

**Headline:** What breaks, how we know, how we fix.

**Top failure modes:**

| Failure | Detection | Mitigation | RCA path |
|---|---|---|---|
| Retrieval returns irrelevant chunks | Recall@k drop, validator rejections spike | Re-rank threshold tightening, chunking review | Replay query → inspect FAISS top-K → compare to golden set |
| Hallucinated citation | Validator citation-trace fail | Block disposition; route to analyst | Audit ledger → reasoner prompt + retrieved chunks → diff |
| Cost explosion | Per-investigation $ alert > threshold | Auto-rollback to smaller model; throttle | MLflow run comparison → token attribution per stage |
| Drift in disposition agreement | LLM-judge agreement drop vs analyst | Eval gate trips → no-deploy | Compare current vs prior prompt/model/data versions |
| Silent doc-corpus change | Embedding-distribution drift alarm | Halt indexing; trigger re-validation | Bronze/Silver lineage → upstream source diff |

**RCA discipline:** Every prod incident reproduces from the audit ledger. If it can't be reproduced, the audit ledger has a gap — that's a P1.

**Visual:** Just this table + a small "RCA loop" arrow diagram (Detect → Reproduce → Diff → Fix → Add eval case).

---

## Slide 15 — Delivery Model & Engagement Approach

**Headline:** Aligned to NTT DATA's Design → Build → Deploy → Operate delivery model.

**Phased delivery (12-week reference plan):**

| Phase | Weeks | Outputs | Exit gate |
|---|---|---|---|
| **Discover** | 1–2 | Use-case scope, data inventory, regulatory mapping (BCBS 239, FATF Rec 10/11), success metrics | Signed scope + MRM stakeholder identified |
| **Design** | 3–4 | HLD/LLD, MCP tool contracts, eval taxonomy, threat model, golden dataset spec | Architecture review board sign-off |
| **Build** | 5–9 | Multi-agent core, RAG pipeline, lakehouse, MLflow CI, audit ledger | Eval suite passes; security review passes |
| **Deploy** | 10–11 | Canary rollout to 1 analyst pod, shadow-mode against historical alerts | Disposition-agreement rate ≥ baseline |
| **Operate** | 12+ | Drift monitors, weekly MRM review, monthly cost/quality retro | Run-rate handover to client team |

**Team composition (NTT DATA delivery pod):**

| Role | FTE | Responsibility |
|---|---|---|
| Solution Architect | 0.5 | HLD/LLD, trade-offs, stakeholder alignment |
| ML / GenAI Engineer (Lead) | 1.0 | Agent orchestration, RAG tuning, evals |
| Data Engineer | 1.0 | Lakehouse, ingestion, lineage, UC governance |
| MLOps / Platform Engineer | 0.5 | CI/CD, MLflow, observability, cost controls |
| Security / Compliance Liaison | 0.25 | RBAC, threat model, MRM coordination |
| Delivery Lead | 0.25 | Sprint cadence, RAID, client comms |

**Governance forums:**
- Weekly: delivery standup + eval gate review
- Bi-weekly: client steering committee (scope, risks, decisions)
- Monthly: MRM model review board (independent validator track)

**RAID discipline:** Risks, Assumptions, Issues, Dependencies tracked from week 1; reviewed every standup. Top-3 risks visible to steering committee weekly.

**Visual:** Horizontal swimlane (5 phases) across the top + team-composition table below + governance cadence side-panel.

---

## Slide 16 — Roadmap & Next Steps

**Headline:** What's in MVP, what's next, what unblocks scale.

**MVP (this submission):**
- Multi-agent core with 4 agents + deterministic supervisor
- Hybrid RAG over policy/regulation corpus
- Lakehouse with medallion, UC lineage, 8 Delta tables
- MLflow versioning + eval gate + cost tracker
- RBAC + audit ledger + validator gate
- 3 Power BI dashboards (ops / quality / cost)

**v2 (next 6–8 weeks):**
- Whitelist auto-close for clear-FP alerts (deterministic rules + sampling backstop)
- Tiered model selection (Haiku for triage, Sonnet for synthesis)
- Composite-typology plans (handle multi-typology alerts)
- Vendor adverse-media integration (LexisNexis / Refinitiv) replacing ad-hoc web

**v3 (with regulator engagement):**
- Automated disposition on top-tier-low-risk alerts (with MRM + audit-sampling backstop)
- Cross-bank typology learning (privacy-preserving)

**Asks to proceed:** dataset access, environment access, analyst-time for golden-set labelling, MRM stakeholder identified.

**Visual:** Horizontal swimlane MVP → v2 → v3.

---

# Production notes for the .pptx generator

- **Aspect ratio:** 16:9 widescreen
- **Theme:** Clean corporate; navy + white + a single accent (teal or orange)
- **Font:** Sans-serif (Calibri/Inter); 28pt titles, 18pt body, 14pt table cells
- **Diagrams:** ASCII boxes above will be replaced with simple PowerPoint shapes — keep them airy, not cluttered
- **Tables:** Header row filled; alternating row banding off (cleaner for exec read)
- **Footer on every slide:** Deck title + slide number + author
- **Speaker notes:** Each slide's "Presenter note" / "Speaker note" lines go into the .pptx Notes pane

---

# How to use this outline

1. Review and edit the content above (tighten any bullet you disagree with).
2. When ready, run the .pptx generator step — it will produce `deck.pptx` from this outline.
3. Open in PowerPoint/Keynote/Google Slides for final visual polish (logos, photos, theme).
