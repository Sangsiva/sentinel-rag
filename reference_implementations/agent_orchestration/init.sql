-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Store text chunks with embeddings for vector similarity search
CREATE TABLE IF NOT EXISTS document_chunks (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    page_number INT,
    chunk_index INT,
    content TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL
);

-- HNSW index for fast cosine similarity search
CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

-- Store structured table data extracted from PDFs (JSONB for flexible schemas)
CREATE TABLE IF NOT EXISTS table_data (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    table_name TEXT NOT NULL,
    table_title TEXT,
    row_data JSONB NOT NULL
);

-- Index on table_name for fast filtering
CREATE INDEX IF NOT EXISTS idx_table_data_table_name ON table_data (table_name);

-- Store metadata about each table (helps LLM pick the right table for queries)
CREATE TABLE IF NOT EXISTS table_metadata (
    id SERIAL PRIMARY KEY,
    source_file TEXT NOT NULL,
    table_name TEXT NOT NULL,
    table_title TEXT,
    columns TEXT[],
    description TEXT
);
