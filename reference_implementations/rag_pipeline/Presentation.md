# Legal RAG Pipeline — Enterprise RAG Assessment
### Databricks GenAI Hackathon Presentation

---

## Slide 1: Title

**Legal RAG Pipeline on Databricks**
Retrieval-Augmented Generation for U.S. Legal Case Summarization

- Candidate: Siva
- Platform: Databricks (Free Trial)
- Dataset: ChicagoHAI/CaseSumm (27,070 cases)
- Duration: 3 Days

---

## Slide 2: Problem Statement

**Goal:** Build a RAG pipeline that summarizes U.S. legal case documents
using Databricks-hosted LLMs.

**Challenge:**
- Legal opinions are thousands of words long
- LLMs have context limits — can't process full documents
- Need to retrieve only the most relevant sections
- Must evaluate quality against expert-written summaries

**Solution:** Retrieval-Augmented Generation (RAG)
- Split documents into chunks
- Find relevant chunks using vector similarity
- Feed only relevant chunks to LLM for answer generation

---

## Slide 3: Architecture Overview

```
  HuggingFace                  HuggingFace
  CaseSumm (Legal)             PleIAs/SEC (Financial)
       |                            |
       v                            v
  +-----------------------------------------+
  |  Delta Table (Unity Catalog)            |
  |  workspace.legal.cases                  |
  +-----------------------------------------+
       |
       v
  +-----------------------------------------+
  |  Chunk (4 strategies available)         |
  |  RecursiveCharacter | Sentence          |
  |  Token              | Semantic          |
  +-----------------------------------------+
       |
       v
  +-----------------------------------------+
  |  Embed: databricks-bge-large-en         |
  |  1024-dimensional vectors               |
  +-----------------------------------------+
       |
       v
  +-----------------------------------------+
  |  FAISS Hybrid Index                     |
  |  Legal chunks + Financial chunks        |
  +-----------------------------------------+
       |
       v
  +-----------------------------------------+
  |  LLM: LLaMA 3.1 8B Instruct            |
  |  Top-k chunks + question = answer       |
  +-----------------------------------------+
       |
       v
  +-----------------------------------------+
  |  Evaluate: ROUGE + User Feedback        |
  |  Track: MLflow + Cost Estimator         |
  +-----------------------------------------+
```

---

## Slide 4: Step 1 — Data Loading

**Dataset:** ChicagoHAI/CaseSumm
- 27,070 U.S. legal cases from HuggingFace
- Full case opinions + expert syllabus summaries

**Processing:**
- Renamed columns: `opinion` -> `text`, `syllabus` -> `summary`
- Cleaned nulls and empty rows
- Saved as Delta table in Unity Catalog: `workspace.legal.cases`

**Why Delta Table?**
- Version controlled, ACID compliant
- Queryable via SQL
- Native to Databricks ecosystem

---

## Slide 5: Step 2 — Chunk & Embed

**Chunking:**
- chunk_size = 800 characters
- chunk_overlap = 150 characters
- 50 cases processed -> ~500 chunks

**Why chunk?**
- Legal opinions are 10,000+ words
- LLM context window is limited
- Smaller chunks = more precise retrieval

**Embedding:**
- Model: `databricks-bge-large-en`
- Each chunk -> 1024-dimensional vector
- Stored in FAISS (Facebook AI Similarity Search)

**4 Chunking Strategies Available:**

| Strategy | How it splits |
|----------|--------------|
| Recursive | paragraph -> sentence -> word |
| Sentence | sentence boundaries (NLTK) |
| Token | exact token count |
| Semantic | by meaning/topic change |

---

## Slide 6: Step 3 — RAG Pipeline

**How it works:**

```
User Question
     |
     v
Embed question (bge-large-en)
     |
     v
FAISS similarity search -> Top 3 chunks
     |
     v
Prompt = chunks + question
     |
     v
LLaMA 3.1 8B generates answer
     |
     v
Generated Summary
```

**Key Design:**
- LCEL (LangChain Expression Language) chain
- Parameterized: k, LLM endpoint, embedding model all configurable
- One prompt template shared across all flows

---

## Slide 7: Step 4 — ROUGE Evaluation

**Comparing RAG output vs. expert-written syllabus**

| Metric | Precision | Recall | F1 |
|--------|-----------|--------|----|
| ROUGE-1 | 0.6168 | 0.2400 | 0.3455 |
| ROUGE-2 | 0.1792 | 0.0693 | 0.1000 |
| ROUGE-L | 0.3271 | 0.1273 | 0.1832 |

**Interpretation:**
- **High Precision (0.62)** -> what we generated is accurate
- **Low Recall (0.24)** -> ground truth covers more legal doctrine
- This is expected — RAG answers a specific question, ground truth covers everything

**ROUGE Limitation:**
ROUGE measures word overlap, not semantic meaning.
"Treaty stipulation" vs "legal ruling" = same meaning, different words, low ROUGE.

---

## Slide 8: Stretch Goal 1 — Hybrid RAG

**Multi-Source Indexing: Legal + Financial**

| Source | Dataset | Purpose |
|--------|---------|---------|
| Legal | ChicagoHAI/CaseSumm | U.S. legal case opinions |
| Financial | PleIAs/SEC (10-K filings) | SEC financial compliance |

**How it works:**
- Both datasets chunked with same strategy
- Each chunk tagged with source metadata
- Merged into single FAISS index
- One query retrieves from both sources automatically

**Result:**
- ROUGE-1 F1 improved from 0.3455 -> 0.5278 (+52.8%)
- More diverse context = better answers

---

## Slide 9: Stretch Goal 2 — User Feedback Loop

**Continuous Improvement System**

```
RAG generates answer
        |
        v
  [Good]  [Bad]     <- User clicks button
        |
        v
Delta Table: workspace.legal.feedback
        |
        v
Auto-flag if ROUGE < 0.25 OR user said "bad"
        |
        v
Flagged answers = candidates for retraining
```

**Stored per feedback:**
- Timestamp, question, answer, ground truth
- ROUGE score, user rating
- `flagged_for_review` boolean

**Why it matters:**
Production systems need human-in-the-loop feedback
to continuously improve answer quality.

---

## Slide 10: Stretch Goal 3 — Cost Optimization

**Token Usage for One RAG Call:**

| Component | Tokens | Cost | % Total |
|-----------|--------|------|---------|
| Input (prompt) | 583 | $0.000117 | 0.02% |
| Output (answer) | 230 | $0.000046 | 0.01% |
| Embeddings (chunks) | 5,244,847 | $0.524485 | 99.97% |
| **TOTAL** | | **$0.524647** | |

**Key Insight:**
- Embedding = 99.97% of cost, but it's **one-time**
- Each query after that costs only **$0.0002**
- 70B model queries cost $0.0007 — still negligible

**Monthly Projection (1,000 queries/day):**

| Model | Monthly Cost |
|-------|-------------|
| LLaMA 8B | $5.32/month |
| LLaMA 70B | $22.42/month |

---

## Slide 11: Parameter Optimization

**Grid Search — 24 combinations tested:**
- 3 chunk strategies x 2 chunk sizes x 2 k values x 2 LLMs
- All logged to MLflow for comparison

**Hyperopt — Bayesian Optimization:**
- Smarter than grid search — learns from each run
- 10 trials to find best params (vs 24 grid runs)
- Databricks-native integration

| Approach | Runs | Strategy |
|----------|------|----------|
| Grid Search | 24 | Try all combinations |
| Hyperopt | 10 | Learn and focus |

**All results tracked in MLflow:**
- Experiments -> legal-rag-evaluation
- Compare runs side-by-side

---

## Slide 12: Performance Comparison

**Baseline vs. Stretch Goals**

| Feature | Baseline | Stretch Goals |
|---------|----------|---------------|
| RAG Pipeline | Yes | Yes |
| Delta Table Storage | Yes | Yes |
| ROUGE Evaluation | Yes | Yes |
| MLflow Tracking | Yes | Yes |
| Parameterized Notebook | Yes | Yes |
| Hybrid Multi-Source RAG | No | Yes |
| User Feedback Loop | No | Yes |
| Cost Optimization | No | Yes |
| Grid Search | No | Yes |
| Hyperopt (Bayesian) | No | Yes |
| **Total Features** | **5** | **12** |

**ROUGE-1 F1: 0.3455 -> 0.5278 (+52.8%)**

---

## Slide 13: Delta Tables & Data Persistence

| Table | Purpose | Mode |
|-------|---------|------|
| `workspace.legal.cases` | Raw legal data | Overwrite |
| `workspace.legal.evaluation_results` | ROUGE scores per run | Append |
| `workspace.legal.feedback` | User ratings + flags | Append |
| `workspace.legal.token_usage` | Token counts + costs | Append |

All tables in Unity Catalog — queryable, versioned, production-ready.

---

## Slide 14: Recommendations

**For Better Quality:**
1. Use `k=5` — more context chunks = better recall
2. Switch to LLaMA 70B — stronger reasoning
3. Try `sentence` chunking — preserves legal sentence structure
4. Use more specific questions — better retrieval

**For Production:**
1. Use BERTScore alongside ROUGE — measures semantic similarity
2. Deploy feedback loop — continuous quality monitoring
3. Schedule grid search runs — track quality over time
4. Monitor token costs per endpoint

**Stretch Goals Not Attempted (Infrastructure Limitation):**
- Fine-tuning: requires GPU (A100/V100) not available on free trial
- Model Serving: requires paid Databricks tier

---

## Slide 15: Summary

**Built a complete RAG pipeline on Databricks that:**

1. Loads and cleans 27,070 legal cases from HuggingFace
2. Chunks and embeds documents using Databricks Foundation Models
3. Builds a hybrid FAISS index over legal + financial sources
4. Generates summaries using LLaMA 3.1 8B via RAG
5. Evaluates with ROUGE metrics (table + chart)
6. Collects user feedback with auto-flagging
7. Tracks token usage and estimates API costs
8. Optimizes parameters via Grid Search and Hyperopt
9. Logs everything to MLflow for comparison

**3 out of 5 stretch goals completed.**
**ROUGE-1 F1 improved +52.8% over baseline.**

---

## Slide 16: Thank You

**Deliverables:**
- Working Databricks notebook (parameterized, end-to-end)
- Architecture diagram
- Performance comparison table
- This presentation

**Tools Used:**
- Databricks (Unity Catalog, MLflow, Foundation Model APIs)
- LangChain (LCEL, FAISS, text splitters)
- HuggingFace (CaseSumm, SEC filings)
- ROUGE scorer, tiktoken, ipywidgets, matplotlib

**Questions?**
