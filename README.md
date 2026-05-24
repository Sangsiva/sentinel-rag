# sentinel-rag

Enterprise multi-agent RAG for regulated investigation workflows. Anchored on **AML / Transaction Monitoring** as the use case; architecture is reusable for adjacent BFSI / Healthcare / Government domains.

Submission for a Data & GenAI capability validation covering seven tracks: multi-agent architecture, RAG, lakehouse data engineering, intelligent document processing, LLMOps, security & governance, and reporting.

---

## Deck

The 16-slide executive deck is the headline deliverable.

- **Live (Google Slides):** [Enterprise Multi-Agent RAG for AML Investigation](https://docs.google.com/presentation/d/1KPJ_glVKB153clJsU1-N3hWTjn6r0MH8/edit)
- **Local:** [`deck.pptx`](deck.pptx)
- **Outline (markdown):** [`deck_outline.md`](deck_outline.md)
- **Generator:** [`generate_deck.py`](generate_deck.py)

---

## Repo layout

```
.
├── assignment.md                  Original brief
├── deck.pptx                      16-slide executive deck (widescreen)
├── deck_outline.md                Slide-by-slide content + speaker notes
├── generate_deck.py               python-pptx generator (regenerable)
└── reference_implementations/
    ├── rag_pipeline/              Databricks RAG @ 27k docs
    │                              Chunking grid search · Bayesian tuning · cost tracking
    │                              MLflow + Delta tables + ROUGE eval
    ├── agent_orchestration/       FastAPI + ReAct agent + MCP-style tools
    │                              pgvector · Docling PDF parsing · Docker Compose
    │                              Guardrails: SQL validation, hallucination detection
    └── multi_agent_design/        Regulated-industry multi-agent design doc
                                   Typed DAG plans · validator gates · audit ledger
```

---

## Regenerate the deck

```bash
python3 -m venv .deck_venv
.deck_venv/bin/pip install python-pptx
.deck_venv/bin/python generate_deck.py
```

> **Note on Keynote:** python-pptx-generated `.pptx` files are sometimes rejected by Apple Keynote. Upload to Google Drive (which opens cleanly in Slides) or open in Microsoft PowerPoint.

---

## Architecture at a glance

```
Ingest → Lakehouse (medallion) → RAG index → Multi-agent orchestrator → Serving
                                              │
                                              ▼
                                    Router → Retriever → Reasoner → Validator
                                              │             │
                                              └─── MCP tool surface (evidence / KYC / graph / sanctions)
                                              └─── Immutable Delta audit ledger
```

Key design choice: **deterministic supervisor over free-form multi-agent.** Multi-agent for parallelizable specialization and swappability via MCP; controller stays deterministic and the agent-to-agent graph stays narrow. Decision authority lives in one place — a hard requirement for regulated domains.

See [`deck_outline.md`](deck_outline.md) slide 5 (LLD) and slide 13 (trade-offs) for the full reasoning.

---

## Reference implementations

The three folders under `reference_implementations/` are **pattern proofs** drawn from prior regulated-domain work, not the integrated AML system. Each demonstrates one capability area independently:

| Folder | Proves | Headline numbers |
|---|---|---|
| `rag_pipeline/` | Databricks RAG at scale + tuning discipline | ROUGE-1 F1 0.3455 → 0.5278 (+52.8%) via grid + Bayesian search across 24 configs |
| `agent_orchestration/` | Agent + tool orchestration + guardrails | Multi-tool ReAct agent with SQL injection guards, hallucination detection, Docker deployment |
| `multi_agent_design/` | Regulated-industry agent design discipline | Typed DAG plans, validator gates, MRM-aware audit ledger |

---

## Not included in MVP (called out honestly)

- Live Kafka streaming — batch + scheduled micro-batch in MVP, streaming targeted for v2
- Pure-LLM disposition — analyst stays in the loop for MVP; reduced-supervision tier is v3 with MRM sign-off
- Live web search as an agent tool — excluded by design (prompt-injection surface, non-reproducible, citation-fragile)

---

## License

Private. Reference implementations are drawn from prior takehome work; all client / company references have been scrubbed.
