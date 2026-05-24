# Document QA System - PDF Q&A System

A PDF Question & Answer system that indexes PDF documents (containing both narrative text and structured tables) and answers questions through a single REST API endpoint. The system automatically determines whether a question requires text retrieval, data computation, or both — and responds accordingly.

## Quick Start (OpenAI)

**Prerequisites:** Docker Desktop running + an OpenAI API key.

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env → uncomment and set your OpenAI key:
#   OPENAI_API_KEY=sk-your-key-here

# 2. Start the services (PostgreSQL + API server)
docker compose up --build -d

# 3. Build the indexer
docker build -f Dockerfile.indexer -t pdf-indexer .

# 4. Index the sample PDF
docker run -it \
  --network docqa_network \
  -v $(pwd)/data:/data \
  -e DATABASE_URL=postgresql://docqa:docqa_pass@db:5432/docqa_db \
  pdf-indexer /data/data_test_acme_q4_2024_report_1.pdf

# 5. Ask questions
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the Q4 highlights?"}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the sum of Headcount in Q3?"}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is your prediction seeing the highest headcount department between Q3 and Q4?"}'
```

> No Ollama or local model setup needed. Just Docker + OpenAI API key.

### Quick Start (Self-Hosted LLM / Ollama)

If you prefer to run everything locally without an API key, the system supports **Ollama** with `llama3.1` as a self-hosted LLM:

```bash
# 1. Install and start Ollama (https://ollama.com)
ollama serve
ollama pull llama3.1    # Must be llama3.1+ (supports tool calling)

# 2. Configure environment
cp .env.example .env
# No changes needed — Ollama is the default when OPENAI_API_KEY is not set

# 3. Start the services
docker compose up --build -d

# 4. Build & run indexer (same as OpenAI setup)
docker build -f Dockerfile.indexer -t pdf-indexer .
docker run -it \
  --network docqa_network \
  -v $(pwd)/data:/data \
  -e DATABASE_URL=postgresql://docqa:docqa_pass@db:5432/docqa_db \
  pdf-indexer /data/data_test_acme_q4_2024_report_1.pdf

# 5. Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the Q4 highlights?"}'
```

> **Note:** Ollama runs on your host machine; the Docker API container connects to it via `host.docker.internal`. The self-hosted option is fully free with no API costs. For best results (especially hybrid questions), OpenAI is recommended.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Prerequisites](#prerequisites)
- [Getting Started (Detailed)](#getting-started)
- [Usage Guide](#usage-guide)
- [API Reference](#api-reference)
- [Example Queries & Expected Results](#example-queries--expected-results)
- [How It Works](#how-it-works)
- [Guardrails & Safety](#guardrails--safety)
- [LLM Configuration](#llm-configuration)
- [Project Structure](#project-structure)
- [Design Decisions](#design-decisions)

---

## Overview

Many PDF documents contain a mix of narrative text (summaries, highlights, descriptions) and structured data (financial tables, metrics). This system handles both:

- **Textual questions** — answered by searching through document paragraphs using vector similarity (e.g., "What are the Q4 highlights?")
- **Analytical questions** — answered by generating and executing SQL queries on structured table data (e.g., "What's the sum of Headcount in Q3?")
- **Hybrid questions** — answered by combining both numerical data and textual context (e.g., "What's your prediction for the highest headcount department?")

The system uses a **LangGraph ReAct Agent** that autonomously decides which tool(s) to invoke for each question — no manual classification or routing required.

---

## Features

- **Single API endpoint** (`POST /query`) handles all three question types
- **Intelligent tool selection** — LLM agent decides whether to search text, query tables, or both
- **PDF parsing with Docling** — extracts both text content and structured tables with headers
- **Vector similarity search** — text chunks are embedded and stored in pgvector for semantic retrieval
- **Dynamic SQL generation** — LLM generates PostgreSQL JSONB queries based on the question and available table metadata
- **Auto-retry on SQL errors** — if a generated query fails, the system re-prompts the LLM with the error context
- **Flexible table storage** — JSONB format handles any table schema without predefined columns
- **Multi-LLM support** — works with OpenAI, Anthropic (Claude), or self-hosted Ollama (llama3.1)
- **Free local embeddings** — uses `all-MiniLM-L6-v2` (no API key needed for embeddings)
- **Fully containerized** — Docker Compose for the API + database, standalone container for indexing

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Docker Compose Network                     │
│                                                              │
│  ┌─────────────────────┐       ┌──────────────────────────┐ │
│  │   FastAPI Server     │       │  PostgreSQL + pgvector    │ │
│  │   (Port 8000)        │──────>│  (Port 5432)             │ │
│  │                      │       │                          │ │
│  │  POST /query         │       │  Tables:                 │ │
│  │    │                 │       │  - document_chunks       │ │
│  │    v                 │       │    (text + embeddings)   │ │
│  │  ReAct Agent         │       │  - table_data            │ │
│  │    ├─ search_documents│      │    (JSONB structured rows)│ │
│  │    └─ query_table_data│      │  - table_metadata        │ │
│  │                      │       │    (column info per table)│ │
│  └─────────────────────┘       └──────────────────────────┘ │
│            ^                              ^                  │
└────────────│──────────────────────────────│──────────────────┘
             │                              │
   ┌─────────│──────────────────────────────│────┐
   │   CLI Indexer (docker run -it)              │
   │                                             │
   │   PDF ──> Docling Parser                    │
   │             ├── Text ──> Chunk ──> Embed    │
   │             │            ──> document_chunks │
   │             └── Tables ──> Normalize         │
   │                          ──> table_data      │
   │                          ──> table_metadata  │
   └─────────────────────────────────────────────┘
```

---

## Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| PDF Parsing | **Docling** | Extracts both text and structured tables from PDFs |
| AI Framework | **LangChain + LangGraph** | ReAct agent with tool calling, prompt templates, embeddings |
| API Server | **FastAPI** | Async-ready REST API with automatic OpenAPI docs |
| Database | **PostgreSQL + pgvector** | Single DB for both vector similarity search and structured SQL |
| Embeddings | **all-MiniLM-L6-v2** | Free local model, 384-dimensional vectors |
| LLM | **OpenAI gpt-3.5-turbo**, **Anthropic Claude Sonnet**, or **Ollama llama3.1** | Auto-detected via environment variable |
| Containers | **Docker Compose** | API + DB as services, indexer as standalone container |

---

## Prerequisites

- **Docker** & **Docker Compose** (Docker Desktop or equivalent)
- **One of the following LLM providers:**
  - **OpenAI API key** (recommended for best results), OR
  - **Ollama** installed locally with `llama3.1` model pulled

---

## Getting Started

### Step 1: Clone and configure

```bash
cd document-qa
cp .env.example .env
```

Edit `.env` and set your LLM provider:

**Option A — OpenAI (recommended):**
```env
OPENAI_API_KEY=sk-your-key-here
```

**Option B — Ollama (free, local):**
```env
# Leave OPENAI_API_KEY empty or commented out
# OPENAI_API_KEY=
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

If using Ollama, make sure it's running with the `llama3.1` model:
```bash
ollama serve                    # Start Ollama server
ollama pull llama3.1            # Download the model (supports tool calling)
```

### Step 2: Start the services

```bash
docker compose up --build -d
```

This starts:
- **PostgreSQL + pgvector** on port 5432 (with schema auto-created via `init.sql`)
- **FastAPI server** on port 8000 (waits for DB to be healthy before starting)

Verify the services are running:
```bash
# Check containers
docker compose ps

# Check API health
curl http://localhost:8000/health
# Expected: {"status": "ok"}
```

### Step 3: Build the indexer

```bash
docker build -f Dockerfile.indexer -t pdf-indexer .
```

### Step 4: Index a PDF

Place your PDF in the `data/` directory, then run:

```bash
docker run -it \
  --network docqa_network \
  -v $(pwd)/data:/data \
  -e DATABASE_URL=postgresql://docqa:docqa_pass@db:5432/docqa_db \
  pdf-indexer /data/data_test_acme_q4_2024_report_1.pdf
```

You should see output like:
```
Indexing: /data/data_test_acme_q4_2024_report_1.pdf

[1/3] Parsing PDF with Docling...
  Parsed 8 text elements and 4 tables

[2/3] Processing text chunks...
  Created 6 text chunks

[3/3] Processing tables...
  Processed table 'table_page_2' (10 rows)
  Processed table 'table_page_3' (4 rows)
  Processed table 'table_page_4' (7 rows)
  Processed table 'table_page_5' (8 rows)

Done! Indexed 'data_test_acme_q4_2024_report_1.pdf' successfully.
```

### Step 5: Start querying

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the Q4 highlights?"}'
```

---

## Usage Guide

### Asking questions

Send a POST request to `/query` with your question:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "YOUR QUESTION HERE"}'
```

The system automatically determines the question type and uses the appropriate tool(s).

### Types of questions you can ask

**Textual questions** — about summaries, descriptions, highlights, or narrative content:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the Q4 highlights?"}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How was the Q4 quarter report so far for Acme Corp?"}'
```

**Analytical questions** — requiring calculations, aggregations, or data lookups:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the sum of Headcount in Q3?"}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the highest headcount department in Q4?"}'
```

**Hybrid questions** — combining data analysis with textual context:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is your prediction seeing the highest headcount department between Q3 and Q4?"}'
```

### Indexing multiple PDFs

You can index multiple PDFs — each one is stored with its source file name:

```bash
docker run -it \
  --network docqa_network \
  -v $(pwd)/data:/data \
  -e DATABASE_URL=postgresql://docqa:docqa_pass@db:5432/docqa_db \
  pdf-indexer /data/another_report.pdf
```

### Stopping the services

```bash
docker compose down         # Stop containers (keeps data)
docker compose down -v      # Stop containers and delete data
```

---

## API Reference

### POST /query

Ask a question about the indexed PDF documents.

**Request:**
```json
{
    "question": "What is the sum of Headcount in Q3?"
}
```

**Response:**
```json
{
    "question": "What is the sum of Headcount in Q3?",
    "question_type": "analytical",
    "answer": "The sum of Headcount in Q3 is 8,200.",
    "metadata": {
        "tools_used": ["query_table_data"],
        "sql_query": "SELECT SUM((row_data->>'headcount_q3')::NUMERIC) FROM table_data WHERE table_name = 'table_page_4'",
        "raw_result": "[{'sum': Decimal('8200')}]",
        "execution_time_ms": 3860
    }
}
```

**Response fields:**

| Field | Description |
|-------|-------------|
| `question` | The original question |
| `question_type` | `textual`, `analytical`, or `hybrid` — inferred from which tools the agent used |
| `answer` | The generated answer in natural language |
| `metadata.tools_used` | List of tools invoked: `search_documents`, `query_table_data`, or both |
| `metadata.sql_query` | The generated SQL query (only for analytical/hybrid questions) |
| `metadata.raw_result` | Raw query result from the database (only for analytical/hybrid questions) |
| `metadata.execution_time_ms` | Total processing time in milliseconds |

### GET /health

Health check endpoint.

**Response:**
```json
{"status": "ok"}
```

---

## Example Queries & Expected Results

### Textual: "How was the Q4 quarter report so far for Acme Corp?"

```json
{
    "question_type": "textual",
    "answer": "Acme Corp's Q4 quarter report shows a record quarter with revenue reaching $1.42B, a 14% increase year-over-year. The cloud services segment contributed 48% of total revenue, while the AI division revenue grew 36% YoY, reaching $310M. Net income improved by 18% compared to the previous quarter.",
    "metadata": {
        "tools_used": ["search_documents"],
        "execution_time_ms": 9780
    }
}
```

### Textual: "What are the Q4 highlights?"

```json
{
    "question_type": "textual",
    "answer": "The Q4 highlights include: Revenue reached $1.42B (14% YoY increase), Cloud services contributed 48% of total revenue, AI division revenue grew 36% YoY reaching $310M, Customer count increased to 48,000 active enterprise customers, Total employee headcount: 8,940 (vs 8,200 in Q3).",
    "metadata": {
        "tools_used": ["search_documents"],
        "execution_time_ms": 10649
    }
}
```

### Analytical: "What's the sum of Headcount in Q3?"

```json
{
    "question_type": "analytical",
    "answer": "The sum of Headcount in Q3 is 8,200.",
    "metadata": {
        "tools_used": ["query_table_data"],
        "sql_query": "SELECT SUM((row_data->>'headcount_q3')::NUMERIC) FROM table_data WHERE table_name = 'table_page_4'",
        "raw_result": "[{'sum': Decimal('8200')}]",
        "execution_time_ms": 3860
    }
}
```

### Analytical: "What's the highest headcount department in Q4?"

```json
{
    "question_type": "analytical",
    "answer": "The highest headcount department in Q4 is 2,620.",
    "metadata": {
        "tools_used": ["query_table_data"],
        "sql_query": "SELECT MAX((row_data->>'headcount_q4')::NUMERIC) FROM table_data WHERE table_name = 'table_page_4'",
        "raw_result": "[{'max': Decimal('2620')}]",
        "execution_time_ms": 3859
    }
}
```
> Note: The correct department is **R&D** with 2,620 employees. Larger LLMs (OpenAI, Claude) generate SQL that also returns the department name.

### Hybrid: "What's your prediction seeing the highest headcount dept between Q3 and Q4?"

**Expected answer (with OpenAI/larger models):**
> R&D has the highest headcount in both Q3 (2,450) and Q4 (2,620), growing 6.9% quarter-over-quarter. Acme Corp is opening a new R&D center in Austin, Texas to support hiring expansion in 2025, suggesting R&D headcount will continue growing.

```json
{
    "question_type": "hybrid",
    "metadata": {
        "tools_used": ["query_table_data", "search_documents"]
    }
}
```
> Note: Hybrid questions require the LLM to call both tools. Smaller models (llama3.1 8B) may only call one tool. OpenAI or larger models handle this reliably.

---

## How It Works

### Indexing Pipeline

When you run the indexer on a PDF, it goes through three stages:

```
PDF File
  │
  ▼
[1] Docling PDF Parser
  ├── Extracts text elements (paragraphs, bullet points, headings) with page numbers
  └── Extracts tables as structured DataFrames with headers and rows
  │
  ├──────────────────────┐
  ▼                      ▼
[2] Text Processing    [3] Table Processing
  │                      │
  │ Group text by page   │ Normalize column names
  │ Chunk (800 chars,    │   ("Headcount Q3" → "headcount_q3")
  │   100 overlap)       │ Detect numeric values
  │ Embed with           │ Store rows as JSONB in table_data
  │   all-MiniLM-L6-v2   │ Store column info in table_metadata
  │                      │
  ▼                      ▼
document_chunks table   table_data + table_metadata tables
```

### Query Pipeline

When a question arrives at the API:

```
Question: "What is the sum of Headcount in Q3?"
  │
  ▼
[1] LangGraph ReAct Agent receives the question
  │
  │  Agent decides which tool(s) to call based on the question
  │
  ├─── search_documents ────> Embed query → pgvector similarity search
  │                           → Returns top-5 relevant text chunks
  │
  └─── query_table_data ───> Fetch table metadata → LLM generates SQL
                              → Execute SQL on table_data
                              → Auto-retry if SQL fails
                              → Returns query results
  │
  ▼
[2] Agent synthesizes final answer from tool results
  │
  ▼
[3] Question type inferred from tools used:
    - search_documents only      → "textual"
    - query_table_data only      → "analytical"
    - both tools                 → "hybrid"
```

### Database Schema

```sql
-- Text chunks with vector embeddings (for semantic search)
document_chunks (
    id, source_file, page_number, chunk_index,
    content TEXT,
    embedding VECTOR(384)   -- HNSW index for fast similarity search
)

-- Structured table rows (flexible JSONB schema)
table_data (
    id, source_file, table_name, table_title,
    row_data JSONB           -- e.g., {"department": "R&D", "headcount_q3": 2450}
)

-- Table metadata (helps LLM generate correct SQL)
table_metadata (
    id, source_file, table_name, table_title,
    columns TEXT[],          -- e.g., ["department", "headcount_q3", "headcount_q4"]
    description TEXT
)
```

---

## Guardrails & Safety

The system includes multiple layers of protection:

| Guardrail | What it does |
|-----------|-------------|
| **Input validation** | Rejects questions shorter than 3 characters or longer than 1000 characters |
| **SQL injection protection** | Validates all LLM-generated SQL — only `SELECT` queries allowed. Blocks `DROP`, `DELETE`, `INSERT`, `UPDATE`, `ALTER`, `TRUNCATE`, and multi-statement queries |
| **SQL retry validation** | Retried SQL queries are also validated before execution |
| **Agent recursion limit** | Caps agent at 10 iterations to prevent infinite loops |
| **Hallucination detection** | If the agent answers without calling any tool, returns a safe fallback message instead of a potentially hallucinated answer |
| **Answer sanitization** | Strips tool-call hallucinations (where the model writes about calling tools instead of actually calling them) from the final answer |
| **Error sanitization** | Client receives a generic error message; raw database/LLM errors are only logged server-side |

---

## LLM Configuration

The system supports three LLM providers, configured via environment variables. Set one API key — the system auto-detects which provider to use:

| Provider | Model | Config | Best For |
|----------|-------|--------|----------|
| **OpenAI** | gpt-3.5-turbo | Set `OPENAI_API_KEY` | Reliable tool calling, good hybrid answers |
| **Anthropic** | claude-sonnet-4-20250514 | Set `ANTHROPIC_API_KEY` | Strong reasoning, excellent hybrid answers |
| **Ollama** | llama3.1 (8B) | Leave both API keys empty | Free local development, no API costs |

**Priority order:** OpenAI > Anthropic > Ollama (first key found wins).

**Embeddings** always use the local `all-MiniLM-L6-v2` model regardless of LLM choice (free, no API key needed, 384-dimensional vectors).

### OpenAI setup
```env
OPENAI_API_KEY=sk-your-key-here
```

### Anthropic setup
```env
ANTHROPIC_API_KEY=sk-ant-your-key-here
```

### Ollama setup (self-hosted, free)
```bash
# Install and start Ollama
ollama serve

# Pull the model (must support tool calling)
ollama pull llama3.1

# In .env: leave both API keys commented out
OLLAMA_BASE_URL=http://host.docker.internal:11434
```

> **Note:** The base `llama3` model does NOT support tool calling. You must use `llama3.1` or newer with Ollama.

---

## Project Structure

```
document-qa/
├── app/                            # FastAPI application
│   ├── __init__.py
│   ├── main.py                     # FastAPI app + /query and /health endpoints
│   ├── agent.py                    # LangGraph ReAct agent (tool selection + answer)
│   ├── config.py                   # LLM & embedding provider configuration
│   ├── database.py                 # SQLAlchemy engine + session factory
│   ├── models.py                   # Pydantic request/response models
│   ├── tools/                      # Agent tools
│   │   ├── __init__.py
│   │   ├── document_search.py      # Vector similarity search (pgvector)
│   │   └── table_query.py          # SQL generation + execution (JSONB)
│   └── schemas/                    # SQLAlchemy ORM models
│       ├── __init__.py
│       └── tables.py               # DocumentChunk, TableData, TableMetadata
│
├── indexer/                        # CLI PDF indexing tool
│   ├── __init__.py
│   ├── __main__.py                 # Entry point: python -m indexer
│   ├── cli.py                      # Argument parsing + orchestration
│   ├── pdf_parser.py               # Docling PDF parsing (text + tables)
│   ├── text_processor.py           # Text chunking (by page) + embedding
│   └── table_processor.py          # Table normalization + JSONB storage
│
├── data/                           # PDF files to index
│   └── data_test_acme_q4_2024_report_1.pdf
│
├── docker-compose.yml              # API + PostgreSQL services
├── Dockerfile.api                  # FastAPI server container
├── Dockerfile.indexer              # CLI indexer container
├── init.sql                        # Database schema (tables + pgvector extension)
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variable template
└── README.md                       # This file
```

---

## Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Agent vs classifier + chains** | LangGraph ReAct Agent | Agent autonomously selects tools per question — no misclassification risk, simpler architecture, self-correcting |
| **Single DB vs separate vector DB** | PostgreSQL + pgvector | One container handles both vector search and structured SQL; simpler Docker setup |
| **JSONB vs separate tables per PDF table** | JSONB `row_data` column | Different PDF tables have different schemas; JSONB handles this flexibly without DDL |
| **Local embeddings vs API** | all-MiniLM-L6-v2 | Free, no API key needed, works offline in Docker, good quality for retrieval |
| **Text chunking strategy** | Group by page, then chunk (800 chars, 100 overlap) | Preserves context better than per-element chunking; bullet points stay together |
| **SQL generation approach** | LLM generates JSONB SQL with auto-retry | Flexible for any question; retry with error context handles edge cases |
| **Indexer as separate container** | `docker run -it` standalone | Matches requirement for CLI indexing; runs independently of the API |
| **LLM provider** | OpenAI / Anthropic / Ollama | Auto-detected via env var; supports cloud APIs and self-hosted |
