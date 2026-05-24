# Databricks GenAI Assessment — RAG Pipeline Overview

---

## Full Pipeline

```
╔══════════════════════════════════════════════════════════════════╗
║           DATABRICKS GenAI ASSESSMENT - FULL PIPELINE           ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## STEP 1: Load Data

```
  HuggingFace
  ChicagoHAI/CaseSumm
  ┌─────────────────┐
  │  text           │  ──→  Delta Table (workspace.legal)
  │  summary        │       in Unity Catalog
  └─────────────────┘
```

---

## STEP 2: Chunk & Embed

```
  Delta Table
       │
       ▼
  ┌─────────────────────────────────┐
  │  RecursiveCharacterTextSplitter │
  │  chunk_size=800                 │
  │  chunk_overlap=150              │
  └─────────────────────────────────┘
       │
       ▼ (each chunk)
  ┌──────────────────────┐
  │  databricks-         │  ──→  FAISS
  │  bge-large-en        │       Vector Store
  │  (embedding model)   │       [0.02, -0.8, ...]
  └──────────────────────┘
```

---

## STEP 3: Build RAG Pipeline

```
  User Question
       │
       ▼
  ┌──────────────────────┐
  │  bge-large-en        │  →  question vector
  └──────────────────────┘
       │
       ▼
  ┌──────────────────────┐
  │  FAISS Search        │  →  Top 3 matching chunks
  └──────────────────────┘
       │
       ▼
  ┌─────────────────────────────────────────┐
  │  databricks-meta-llama-3-1-8b-instruct  │
  │                                         │
  │  INPUT:                                 │
  │  ├── chunk 1 (legal text)               │
  │  ├── chunk 2 (legal text)               │
  │  ├── chunk 3 (legal text)               │
  │  └── user question                      │
  │                                         │
  │  OUTPUT:                                │
  │  └── generated answer/summary           │
  └─────────────────────────────────────────┘
```

---

## STEP 4: Evaluate with ROUGE

```
  RAG Generated Summary        Ground Truth Summary
  "The court ruled that..."    "Court held defendant..."
           │                            │
           └────────────┬───────────────┘
                        ▼
               ┌─────────────────┐
               │  ROUGE Scores   │
               ├─────────────────┤
               │ ROUGE-1 (words) │
               │ ROUGE-2 (pairs) │
               │ ROUGE-L (order) │
               └─────────────────┘
                        │
                        ▼
            ┌───────────────────────┐
            │  Table + Chart output │
            │  precision            │
            │  recall               │
            │  F1-score             │
            └───────────────────────┘
```

---

## STEP 5: Parameterize Notebook

```
  ┌──────────────────────────────────┐
  │  Parameters (easily changeable)  │
  ├──────────────────────────────────┤
  │  input_question = "..."          │
  │  k = 3  (chunks retrieved)       │
  │  embedding_endpoint = "bge..."   │
  │  llm_endpoint = "llama..."       │
  └──────────────────────────────────┘
```

---

## Judging Criteria

```
  Functionality  ████████████  30%
  Code Quality   ████████      20%
  Innovation     ████████      20%
  Evaluation     ████████      20%
  Presentation   ████          10%
```

---

## Endpoints Used

| Purpose | Endpoint |
|---------|----------|
| Embeddings | `databricks-bge-large-en` |
| LLM | `databricks-meta-llama-3-1-8b-instruct` |
| Vector Store | FAISS (in-memory) |
| Dataset | `ChicagoHAI/CaseSumm` (HuggingFace) |
| Delta Table | `workspace.legal` (Unity Catalog) |

---

## Instance Details

| Key | Value |
|-----|-------|
| Instance | `dbc-b56b4130-f451.cloud.databricks.com` |
| API Base URL | `https://dbc-b56b4130-f451.cloud.databricks.com/api/2.0` |
