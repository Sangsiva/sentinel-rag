# Legal RAG Pipeline — Architecture Diagram

---

## Full System Architecture

```
+=========================================================================+
|                    DATABRICKS WORKSPACE                                  |
+=========================================================================+
|                                                                         |
|  +-------------------+     +-------------------+                        |
|  |   HuggingFace     |     |   HuggingFace     |                        |
|  | ChicagoHAI/       |     | PleIAs/SEC        |                        |
|  | CaseSumm          |     | (Financial 10-K)  |                        |
|  | (27,070 legal     |     | (SEC filings)     |                        |
|  |  cases)           |     |                   |                        |
|  +--------+----------+     +--------+----------+                        |
|           |                         |                                   |
|           v                         v                                   |
|  +--------------------------------------------------+                   |
|  |        STEP 1: Load & Clean Data                  |                   |
|  |  - Rename: opinion->text, syllabus->summary       |                   |
|  |  - Drop nulls, empty rows                         |                   |
|  |  - Save to Delta Table (Unity Catalog)             |                   |
|  +--------------------------------------------------+                   |
|           |                         |                                   |
|           v                         v                                   |
|  +--------------------------------------------------+                   |
|  |     DELTA TABLE: workspace.legal.cases            |                   |
|  |     [text | summary]                              |                   |
|  +--------------------------------------------------+                   |
|           |                                                             |
|           v                                                             |
|  +--------------------------------------------------+                   |
|  |        STEP 2: Chunk & Embed                      |                   |
|  |                                                   |                   |
|  |  +-----------------+    +---------------------+   |                   |
|  |  | Text Splitter   |    | Chunking Strategies |   |                   |
|  |  | chunk_size=800  |    | - recursive         |   |                   |
|  |  | overlap=150     |    | - sentence (NLTK)   |   |                   |
|  |  |                 |    | - token             |   |                   |
|  |  |                 |    | - semantic           |   |                   |
|  |  +---------+-------+    +---------------------+   |                   |
|  |            |                                      |                   |
|  |            v                                      |                   |
|  |  +--------------------+                           |                   |
|  |  | databricks-        |                           |                   |
|  |  | bge-large-en       | ---> [0.02, -0.8, ...]    |                   |
|  |  | (Embedding Model)  |      1024-dim vectors     |                   |
|  |  +--------------------+                           |                   |
|  +--------------------------------------------------+                   |
|           |                                                             |
|           v                                                             |
|  +--------------------------------------------------+                   |
|  |        HYBRID FAISS INDEX                         |                   |
|  |  +---------------------+  +-------------------+   |                   |
|  |  | Legal chunks        |  | Financial chunks  |   |                   |
|  |  | (CaseSumm)          |  | (SEC 10-K)        |   |                   |
|  |  | source: legal_N     |  | source: fin_N     |   |                   |
|  |  +---------------------+  +-------------------+   |                   |
|  |        In-memory vector store (Facebook FAISS)    |                   |
|  +--------------------------------------------------+                   |
|           |                                                             |
|           v                                                             |
|  +--------------------------------------------------+                   |
|  |        STEP 3: RAG Pipeline (LCEL)                |                   |
|  |                                                   |                   |
|  |  User Question                                    |                   |
|  |       |                                           |                   |
|  |       v                                           |                   |
|  |  +--------------+                                 |                   |
|  |  | bge-large-en | --> question vector             |                   |
|  |  +--------------+                                 |                   |
|  |       |                                           |                   |
|  |       v                                           |                   |
|  |  +--------------+                                 |                   |
|  |  | FAISS Search | --> Top-k chunks (legal + fin)  |                   |
|  |  | (k=3 or k=5) |                                 |                   |
|  |  +--------------+                                 |                   |
|  |       |                                           |                   |
|  |       v                                           |                   |
|  |  +------------------------------------------+     |                   |
|  |  | LLaMA 3.1 8B / 70B Instruct              |     |                   |
|  |  |                                          |     |                   |
|  |  |  INPUT:                                  |     |                   |
|  |  |  +-- chunk 1 (context)                   |     |                   |
|  |  |  +-- chunk 2 (context)                   |     |                   |
|  |  |  +-- chunk 3 (context)                   |     |                   |
|  |  |  +-- user question                       |     |                   |
|  |  |                                          |     |                   |
|  |  |  OUTPUT:                                 |     |                   |
|  |  |  +-- generated answer/summary            |     |                   |
|  |  +------------------------------------------+     |                   |
|  +--------------------------------------------------+                   |
|           |                                                             |
|           v                                                             |
|  +--------------------------------------------------+                   |
|  |        STEP 4: Evaluation & Feedback              |                   |
|  |                                                   |                   |
|  |  +----------------+    +----------------------+   |                   |
|  |  | ROUGE Scores   |    | User Feedback UI     |   |                   |
|  |  | - ROUGE-1      |    | [Good] [Bad]         |   |                   |
|  |  | - ROUGE-2      |    |                      |   |                   |
|  |  | - ROUGE-L      |    | Auto-flag if:        |   |                   |
|  |  | (P / R / F1)   |    | ROUGE < 0.25 OR bad  |   |                   |
|  |  +-------+--------+    +----------+-----------+   |                   |
|  |          |                        |               |                   |
|  |          v                        v               |                   |
|  |  +----------------+    +----------------------+   |                   |
|  |  | Delta Table    |    | Delta Table          |   |                   |
|  |  | evaluation_    |    | feedback             |   |                   |
|  |  | results        |    | (flagged_for_review) |   |                   |
|  |  +----------------+    +----------------------+   |                   |
|  +--------------------------------------------------+                   |
|           |                                                             |
|           v                                                             |
|  +--------------------------------------------------+                   |
|  |        STEP 5: Cost Optimization                  |                   |
|  |                                                   |                   |
|  |  +-------------------+    +-------------------+   |                   |
|  |  | Token Counter     |    | Cost Estimator    |   |                   |
|  |  | - input tokens    |    | $/1M tokens       |   |                   |
|  |  | - output tokens   |    | 8B: $0.20/1M      |   |                   |
|  |  | - embed tokens    |    | 70B: $0.90/1M     |   |                   |
|  |  +--------+----------+    | BGE: $0.10/1M     |   |                   |
|  |           |               +--------+----------+   |                   |
|  |           v                        v              |                   |
|  |  +--------------------------------------------+   |                   |
|  |  | Delta Table: workspace.legal.token_usage    |   |                   |
|  |  +--------------------------------------------+   |                   |
|  +--------------------------------------------------+                   |
|           |                                                             |
|           v                                                             |
|  +--------------------------------------------------+                   |
|  |        STEP 6: Experiment Tracking                |                   |
|  |                                                   |                   |
|  |  +--------------------------------------------+   |                   |
|  |  |              MLflow                         |   |                   |
|  |  |  /legal-rag-evaluation                      |   |                   |
|  |  |                                             |   |                   |
|  |  |  +-- Single Run (baseline)                  |   |                   |
|  |  |  +-- Grid Search (24 runs)                  |   |                   |
|  |  |  +-- Hyperopt (10 trials, Bayesian)         |   |                   |
|  |  |                                             |   |                   |
|  |  |  Logged: params, ROUGE scores, tags         |   |                   |
|  |  +--------------------------------------------+   |                   |
|  +--------------------------------------------------+                   |
|                                                                         |
+=========================================================================+
```

---

## Data Flow Summary

```
HuggingFace (Legal + Financial)
        |
        v
  Delta Table (Unity Catalog)
        |
        v
  Chunk (4 strategies) --> Embed (BGE) --> FAISS (hybrid index)
        |
        v
  Question --> Retrieve top-k --> LLM (LLaMA) --> Answer
        |
        v
  ROUGE Eval + User Feedback + Token Cost --> Delta Tables
        |
        v
  MLflow (Grid Search + Hyperopt) --> Best Config
```

---

## Delta Tables Created

| Table | Purpose |
|-------|---------|
| `workspace.legal.cases` | Raw legal case data |
| `workspace.legal.evaluation_results` | ROUGE scores per run |
| `workspace.legal.feedback` | User ratings + flagged answers |
| `workspace.legal.token_usage` | Token counts + cost per run |

---

## Endpoints Used

| Purpose | Endpoint |
|---------|----------|
| Embeddings | `databricks-bge-large-en` (1024-dim) |
| LLM (base) | `databricks-meta-llama-3-1-8b-instruct` |
| LLM (large) | `databricks-meta-llama-3-3-70b-instruct` |
| Vector Store | FAISS (in-memory) |

---

## Stretch Goals Implemented

| Stretch Goal | Status |
|-------------|--------|
| 1. Hybrid RAG (legal + financial FAISS) | Done |
| 2. User Feedback Loop + auto-flagging | Done |
| 4. Token Counter + Cost Estimator | Done |
| 3. Fine-Tuning (needs GPU) | Skipped |
| 5. Model Serving (needs paid tier) | Skipped |
