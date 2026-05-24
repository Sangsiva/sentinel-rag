# Databricks notebook source
# MAGIC %md
# MAGIC ## Legal RAG Pipeline — Enterprise RAG Assessment
# MAGIC
# MAGIC This notebook builds a Retrieval-Augmented Generation (RAG) pipeline
# MAGIC for summarizing U.S. legal case documents using Databricks.
# MAGIC
# MAGIC **Pipeline Overview:**
# MAGIC 1. Load CaseSumm legal dataset from HuggingFace → Delta Table
# MAGIC 2. Chunk legal opinions → Embed using BGE → Store in FAISS
# MAGIC 3. Build RAG pipeline connecting FAISS retriever + LLaMA LLM
# MAGIC 4. Evaluate generated summaries using ROUGE metrics
# MAGIC 5. Log all experiments to MLflow for comparison
# MAGIC
# MAGIC **Dataset:** ChicagoHAI/CaseSumm (27,070 U.S. legal cases)
# MAGIC **Embedding Model:** databricks-bge-large-en
# MAGIC **LLM:** databricks-meta-llama-3-1-8b-instruct
# MAGIC **Vector Store:** FAISS (in-memory)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 0: Install Required Libraries
# MAGIC
# MAGIC Uncomment all lines below if running on a fresh cluster.
# MAGIC After running → comment back out → run next cell to restart Python.

# COMMAND ----------

%pip install -U datasets huggingface_hub fsspec
%pip install langchain-text-splitters
%pip install langchain langchain-core langchain-databricks langchain-community
%pip install faiss-cpu rouge-score
%pip install langchain-experimental
%pip install hyperopt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Parameters
# MAGIC
# MAGIC Change values here to test different configurations.
# MAGIC Run All after making changes — all cells use these variables.
# MAGIC
# MAGIC | Parameter | Description |
# MAGIC |-----------|-------------|
# MAGIC | embedding_endpoint | Databricks embedding model |
# MAGIC | chunk_size | Max characters per chunk |
# MAGIC | chunk_overlap | Shared characters between chunks |
# MAGIC | chunk_strategy | recursive / sentence / token / semantic |
# MAGIC | input_question | Question asked to RAG system |
# MAGIC | k | Number of chunks retrieved per query |
# MAGIC | llm_endpoint | Databricks LLM for generation |

# COMMAND ----------

# ── PARAMETERS — change here, then Run All ──────────────────────────

# Phase 1 — affects embedding & chunking (full re-run needed if changed)
embedding_endpoint = "databricks-bge-large-en"
chunk_size         = 800
chunk_overlap      = 150
chunk_strategy     = "recursive"  # options: recursive, sentence, token, semantic

# Phase 2 — affects retrieval & generation only
input_question     = "What is the constitutional provision for fugitives from justice, the state duty to surrender, and the habeas corpus procedure involved in this case?"
k                  = 3
llm_endpoint       = "databricks-meta-llama-3-1-8b-instruct"

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 1: Load & Prepare Legal Dataset
# MAGIC
# MAGIC Loads CaseSumm from HuggingFace — 27,070 U.S. legal cases.
# MAGIC Renames columns to match pipeline requirements:
# MAGIC - `opinion` → `text` (full legal case)
# MAGIC - `syllabus` → `summary` (ground truth)
# MAGIC
# MAGIC Saves cleaned data as a Delta table in Unity Catalog under `workspace.legal.cases`.

# COMMAND ----------

# imports needed for data loading
from datasets import load_dataset
import pandas as pd

# COMMAND ----------

# download CaseSumm dataset from HuggingFace
# contains 27,070 U.S. legal cases with full opinions and syllabus summaries
dataset = load_dataset("ChicagoHAI/CaseSumm")
print(dataset)

# COMMAND ----------

# convert to pandas and rename columns to match assessment requirements
# opinion  → text    (full legal case opinion)
# syllabus → summary (ground truth syllabus summary)
df = dataset["train"].to_pandas()
df = df.rename(columns={"opinion": "text", "syllabus": "summary"})
df = df[["text", "summary"]]

# remove null and empty rows
df = df.dropna()
df = df[df["text"].str.strip() != ""]
df = df[df["summary"].str.strip() != ""]

print(f"Total cases loaded: {len(df)}")
print(df.head(2))

# COMMAND ----------

# save cleaned data as Delta table in Unity Catalog
# workspace = catalog, legal = schema, cases = table name
spark_df = spark.createDataFrame(df)
spark.sql("CREATE SCHEMA IF NOT EXISTS workspace.legal")
spark_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("workspace.legal.cases")
print("Delta table saved successfully")

# COMMAND ----------

# verify Delta table saved correctly
verify_df = spark.table("workspace.legal.cases")
verify_df.show(2, truncate=80)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 2: Chunk & Embed Documents
# MAGIC
# MAGIC Splits legal opinions into overlapping chunks to preserve context.
# MAGIC Each chunk is converted to a vector using the Databricks embedding model.
# MAGIC All vectors are stored in a FAISS index for fast similarity search.
# MAGIC
# MAGIC **Why chunk?**
# MAGIC Legal documents are too long for LLM context windows.
# MAGIC Chunking breaks them into retrievable pieces while overlap
# MAGIC ensures meaning is not lost at boundaries.

# COMMAND ----------

# imports for chunking and embedding
# RecursiveCharacterTextSplitter → splits long text into smaller chunks
# DatabricksEmbeddings → connects to Databricks hosted embedding model
# FAISS → Facebook's vector store, stores and searches vectors in memory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DatabricksEmbeddings
from langchain_community.vectorstores import FAISS

# COMMAND ----------

# load Delta table back into memory for processing
# limit to 50 rows — Community Edition has compute limits
# 50 cases × ~10 chunks = ~500 embedding API calls
spark_df = spark.table("workspace.legal.cases")
pandas_df = spark_df.toPandas()
pandas_df = pandas_df.head(50)
print(f"Loaded {len(pandas_df)} cases for processing")

# COMMAND ----------

# chunking strategy selector
# chunk_size    → max characters per chunk
# chunk_overlap → shared characters between consecutive chunks
#                 prevents losing meaning at chunk boundaries
# Example:
#   chunk 1: characters 0    to 800
#   chunk 2: characters 650  to 1450  (shares 150 chars with chunk 1)
#   chunk 3: characters 1300 to 2100  (shares 150 chars with chunk 2)

def get_splitter(strategy, chunk_size, chunk_overlap, embeddings=None):
    if strategy == "recursive":
        # splits by paragraph → sentence → word boundaries in order
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    elif strategy == "sentence":
        # splits at sentence boundaries — never cuts mid-sentence
        from langchain_text_splitters import NLTKTextSplitter
        import nltk
        nltk.download("punkt",     quiet=True)
        nltk.download("punkt_tab", quiet=True)
        return NLTKTextSplitter(chunk_size=chunk_size)
    elif strategy == "token":
        # splits by tokens — exact control over LLM context size
        from langchain_text_splitters import TokenTextSplitter
        return TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
    elif strategy == "semantic":
        # splits based on meaning — each chunk = one complete idea
        from langchain_experimental.text_splitter import SemanticChunker
        return SemanticChunker(
            embeddings=embeddings,
            breakpoint_threshold_type="percentile"
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use: recursive, sentence, token, semantic")

# initialize embedding model first (needed for semantic chunking)
# bge-large-en converts text → vector of 1024 numbers
# similar text → similar vectors (close in vector space)
embeddings = DatabricksEmbeddings(endpoint=embedding_endpoint)
print(f"Connected to embedding model: {embedding_endpoint}")

# initialize splitter based on selected strategy
splitter = get_splitter(
    strategy=chunk_strategy,
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    embeddings=embeddings
)

# split all legal cases into chunks
all_chunks = []
for idx, row in pandas_df.iterrows():
    # split_text() breaks the long legal opinion into smaller pieces
    chunks = splitter.split_text(row["text"])
    # store each chunk with its source row index
    # source metadata helps trace which case a chunk came from
    for chunk in chunks:
        all_chunks.append({
            "text": chunk,
            "source": str(idx)  # row index = which case this chunk belongs to
        })

print(f"Strategy:             {chunk_strategy}")
print(f"Total chunks created: {len(all_chunks)}")
print(f"Sample chunk:\n{all_chunks[0]['text'][:200]}")

# COMMAND ----------

# create FAISS vector store from all chunks
# FAISS.from_texts() does two things:
# 1. calls bge-large-en API for every chunk → gets vectors
# 2. stores all vectors in FAISS index in memory
texts = [chunk["text"] for chunk in all_chunks]
print("Creating embeddings and building FAISS index...")
print("This may take a few minutes...")

vectorstore = FAISS.from_texts(
    texts=texts,
    embedding=embeddings
)
print(f"FAISS index created with {len(texts)} vectors")

# COMMAND ----------

# sanity check — test FAISS similarity search is working
# this is NOT part of the RAG pipeline — just verifying retrieval works
query = "court ruling on motion to dismiss"
results = vectorstore.similarity_search(query, k=3)

print("Top 3 similar chunks found:\n")
for i, doc in enumerate(results):
    print(f"--- Chunk {i+1} ---")
    print(doc.page_content[:200])
    print()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 3: Build RAG Pipeline
# MAGIC
# MAGIC Connects FAISS vector store to Databricks LLM to create
# MAGIC a retrieval-based Q&A system.
# MAGIC
# MAGIC **How it works:**
# MAGIC 1. User question → embedded → vector
# MAGIC 2. FAISS finds top-k most similar chunks
# MAGIC 3. Chunks + question passed to LLM as context
# MAGIC 4. LLM generates grounded answer from retrieved context

# COMMAND ----------

# imports for RAG pipeline
# ChatDatabricks      → connects to Databricks hosted LLM
# PromptTemplate      → defines how context + question are formatted for LLM
# RunnablePassthrough → passes input through unchanged in LCEL chain
# StrOutputParser     → extracts plain string from LLM response object
from langchain_databricks import ChatDatabricks
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# COMMAND ----------

# connect to Databricks LLM
# max_tokens=512 → LLM generates at most 512 tokens per response
llm = ChatDatabricks(
    endpoint=llm_endpoint,
    max_tokens=512
)

# prompt template tells LLM how to use retrieved context
# {context}  → filled with top-k chunks from FAISS
# {question} → filled with user's question
# turn FAISS vectorstore into a retriever
# k → number of chunks to retrieve per query (from parameters)
retriever = vectorstore.as_retriever(search_kwargs={"k": k})

# build the full RAG chain:
# question → embed → FAISS search → top-k chunks → prompt → LLM → answer
# chain_type="stuff" → stuffs all chunks into one prompt (simplest approach)
# shared prompt template — used by main pipeline, grid search, and hyperopt
# defined here so all cells below can access it
PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a legal assistant. Use the following context to answer the question.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {question}

Answer:"""
)

# LCEL chain: question → retriever → format chunks → prompt → LLM → string
# RunnablePassthrough passes the question through unchanged
# format_docs joins all retrieved chunks into one context string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | PROMPT
    | llm
    | StrOutputParser()
)
print("RAG pipeline ready")

# COMMAND ----------

# query the RAG pipeline with the input question from parameters
# flow: question → embed → FAISS → top-k chunks → LLM → answer
response = rag_chain.invoke(input_question)
print("Question:", input_question)
print("\nAnswer:", response)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 4: Evaluate with ROUGE
# MAGIC
# MAGIC Evaluates the RAG pipeline by comparing generated summaries
# MAGIC against ground truth syllabus summaries.
# MAGIC
# MAGIC **ROUGE Metrics:**
# MAGIC - ROUGE-1 → word overlap between generated and ground truth
# MAGIC - ROUGE-2 → word pair overlap (captures phrasing similarity)
# MAGIC - ROUGE-L → longest common sequence (captures sentence structure)
# MAGIC
# MAGIC **Scores reported:** Precision, Recall, F1 for each metric.
# MAGIC
# MAGIC **Note on ROUGE scores:**
# MAGIC ROUGE measures word overlap, not semantic meaning.
# MAGIC High precision = what we generated is accurate.
# MAGIC Low recall = ground truth covers more legal doctrine than queried.
# MAGIC This is expected behavior for targeted RAG queries.

# COMMAND ----------

# imports for evaluation
from rouge_score import rouge_scorer
import matplotlib.pyplot as plt

# COMMAND ----------

# select first legal case for evaluation
# ground_truth → the actual syllabus written by legal experts
ground_truth = pandas_df.iloc[0]["summary"]

# reuse response from Step 3 — no need to call RAG again
# response is already a plain string (LCEL StrOutputParser)
generated_summary = response

print("Generated Summary:\n", generated_summary)
print("\nGround Truth:\n", ground_truth)

# COMMAND ----------

# calculate ROUGE scores
# ROUGE-1 → overlap of single words
# ROUGE-2 → overlap of word pairs
# ROUGE-L → longest common sequence of words (order matters)
# use_stemmer=True → treats "ruling" and "ruled" as same word
scorer = rouge_scorer.RougeScorer(
    ["rouge1", "rouge2", "rougeL"],
    use_stemmer=True
)

# compare generated summary against ground truth
scores = scorer.score(ground_truth, generated_summary)

# build results table
# precision → how much of generated summary matches ground truth
# recall    → how much of ground truth is covered in generated summary
# F1        → balanced score between precision and recall
results = []
for metric, score in scores.items():
    results.append({
        "Metric":    metric.upper(),
        "Precision": round(score.precision, 4),
        "Recall":    round(score.recall, 4),
        "F1":        round(score.fmeasure, 4)
    })

scores_df = pd.DataFrame(results)
print(scores_df.to_string(index=False))

# COMMAND ----------

# visualize ROUGE scores as grouped bar chart
# one group per metric, 3 bars per group (precision, recall, F1)
metrics = scores_df["Metric"]
x       = range(len(metrics))
width   = 0.25

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar([i - width for i in x], scores_df["Precision"], width, label="Precision", color="steelblue")
ax.bar([i for i in x],         scores_df["Recall"],    width, label="Recall",    color="darkorange")
ax.bar([i + width for i in x], scores_df["F1"],        width, label="F1",        color="green")

ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_title("ROUGE Scores: Generated vs Ground Truth")
ax.set_ylabel("Score (0 to 1)")
ax.set_ylim(0, 1)
ax.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# save evaluation results to Delta table for tracking across runs
spark.createDataFrame([{
    "question":          input_question,
    "generated_summary": generated_summary,
    "ground_truth":      ground_truth,
    "chunk_strategy":    chunk_strategy,
    "chunk_size":        chunk_size,
    "k":                 k,
    "llm_endpoint":      llm_endpoint,
    "rouge1_f1":         float(scores["rouge1"].fmeasure),
    "rouge2_f1":         float(scores["rouge2"].fmeasure),
    "rougeL_f1":         float(scores["rougeL"].fmeasure)
}]).write.format("delta").mode("append") \
  .saveAsTable("workspace.legal.evaluation_results")

print("Evaluation results saved to workspace.legal.evaluation_results")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Experiment Tracking — MLflow
# MAGIC
# MAGIC Logs all parameters and ROUGE scores to MLflow for comparison.
# MAGIC
# MAGIC **View results:**
# MAGIC - Left sidebar → Experiments → legal-rag-evaluation
# MAGIC - Compare runs side by side
# MAGIC - Track which parameters give best ROUGE scores

# COMMAND ----------

import mlflow

mlflow.set_experiment("/legal-rag-evaluation")

with mlflow.start_run(run_name=f"{chunk_strategy} | k={k} | {llm_endpoint}"):

    # log all parameters
    mlflow.log_param("chunk_strategy",     chunk_strategy)
    mlflow.log_param("chunk_size",         chunk_size)
    mlflow.log_param("chunk_overlap",      chunk_overlap)
    mlflow.log_param("k",                  k)
    mlflow.log_param("llm_endpoint",       llm_endpoint)
    mlflow.log_param("embedding_endpoint", embedding_endpoint)

    # log full question as tag (no length limit)
    mlflow.set_tag("full_question", input_question)

    # log all ROUGE metrics
    mlflow.log_metric("rouge1_precision", scores["rouge1"].precision)
    mlflow.log_metric("rouge1_recall",    scores["rouge1"].recall)
    mlflow.log_metric("rouge1_f1",        scores["rouge1"].fmeasure)

    mlflow.log_metric("rouge2_precision", scores["rouge2"].precision)
    mlflow.log_metric("rouge2_recall",    scores["rouge2"].recall)
    mlflow.log_metric("rouge2_f1",        scores["rouge2"].fmeasure)

    mlflow.log_metric("rougeL_precision", scores["rougeL"].precision)
    mlflow.log_metric("rougeL_recall",    scores["rougeL"].recall)
    mlflow.log_metric("rougeL_f1",        scores["rougeL"].fmeasure)

    print(f"Run logged: {chunk_strategy} | k={k} | {llm_endpoint}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 6: Parameter Optimization — Grid Search
# MAGIC
# MAGIC **What it does:** Tests every combination of parameters automatically.
# MAGIC All results logged to MLflow for side-by-side comparison.
# MAGIC
# MAGIC **When to use:** When you want to exhaustively test all combinations
# MAGIC and clearly show which params gave best results.
# MAGIC
# MAGIC **Total runs = product of all list lengths**
# MAGIC Example: 3 strategies × 2 chunk_sizes × 2 k values × 2 llms = 24 runs
# MAGIC
# MAGIC > **This is the MAIN optimization step — run this.**
# MAGIC > Hyperopt in Step 7 is an optional advanced alternative.

# COMMAND ----------

import itertools
import mlflow
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import DatabricksEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_databricks import ChatDatabricks
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from rouge_score import rouge_scorer as rs

# ── GRID — add/remove values to control number of runs ──────────────
# tip: start small (comment out values) then expand
param_grid = {
    "chunk_strategy":     ["recursive", "sentence", "token"],
    "chunk_size":         [800, 1200],
    "chunk_overlap":      [150],           # fix overlap — less impact
    "k":                  [3, 5],
    "llm_endpoint":       [
                            "databricks-meta-llama-3-1-8b-instruct",
                            "databricks-meta-llama-3-3-70b-instruct"
                          ],
    "embedding_endpoint": ["databricks-bge-large-en"]  # fix embedding
}

# generate every combination
all_combinations = list(itertools.product(*param_grid.values()))
param_keys       = list(param_grid.keys())
print(f"Total runs to execute: {len(all_combinations)}")

# PROMPT already defined in Step 3 — used here for all grid runs
# ground truth for evaluation — same case used across all runs
ground_truth_gs = pandas_df.iloc[0]["summary"]

# store results from all runs
grid_results = []

mlflow.set_experiment("/legal-rag-evaluation")
print("Starting grid search...\n")

for i, combo in enumerate(all_combinations):
    p = dict(zip(param_keys, combo))
    print(f"Run {i+1}/{len(all_combinations)}: {p}")

    try:
        # Phase 1: chunk text using selected strategy
        splitter_gs = get_splitter(
            strategy=p["chunk_strategy"],
            chunk_size=p["chunk_size"],
            chunk_overlap=p["chunk_overlap"],
            embeddings=DatabricksEmbeddings(endpoint=p["embedding_endpoint"])
        )

        chunks_gs = []
        for idx, row in pandas_df.iterrows():
            for chunk in splitter_gs.split_text(row["text"]):
                chunks_gs.append(chunk)

        # Phase 1: embed chunks + build FAISS index
        emb_gs = DatabricksEmbeddings(endpoint=p["embedding_endpoint"])
        vs_gs  = FAISS.from_texts(texts=chunks_gs, embedding=emb_gs)

        # Phase 2: build RAG chain with current params (LCEL)
        llm_gs       = ChatDatabricks(endpoint=p["llm_endpoint"], max_tokens=512)
        retriever_gs = vs_gs.as_retriever(search_kwargs={"k": p["k"]})
        chain_gs = (
            {"context": retriever_gs | format_docs, "question": RunnablePassthrough()}
            | PROMPT
            | llm_gs
            | StrOutputParser()
        )

        # Phase 3: generate summary + evaluate with ROUGE
        gen_summary   = chain_gs.invoke(input_question)
        scorer_gs     = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores_gs     = scorer_gs.score(ground_truth_gs, gen_summary)

        r1 = round(scores_gs["rouge1"].fmeasure, 4)
        r2 = round(scores_gs["rouge2"].fmeasure, 4)
        rL = round(scores_gs["rougeL"].fmeasure, 4)

        # log to MLflow
        run_name = f"gs-run{i+1} | {p['chunk_strategy']} | k={p['k']} | cs={p['chunk_size']}"
        with mlflow.start_run(run_name=run_name):
            for key, val in p.items():
                mlflow.log_param(key, val)
            mlflow.set_tag("search_type",    "grid_search")
            mlflow.set_tag("full_question",  input_question)
            mlflow.log_metric("rouge1_f1",   r1)
            mlflow.log_metric("rouge2_f1",   r2)
            mlflow.log_metric("rougeL_f1",   rL)

        grid_results.append({**p, "rouge1_f1": r1, "rouge2_f1": r2, "rougeL_f1": rL})
        print(f"  ROUGE-1: {r1} | ROUGE-2: {r2} | ROUGE-L: {rL}")

    except Exception as e:
        print(f"  FAILED: {e}")
        continue

print("\nGrid search complete!")

# COMMAND ----------

# show ranked results table and best configuration
grid_df = pd.DataFrame(grid_results).sort_values("rouge1_f1", ascending=False)

print("=" * 75)
print("  GRID SEARCH RESULTS — Ranked by ROUGE-1 F1")
print("=" * 75)
print(grid_df.to_string(index=False))

print("\n" + "=" * 75)
print("  BEST CONFIGURATION (Grid Search):")
print("=" * 75)
best_gs = grid_df.iloc[0]
for col in grid_df.columns:
    print(f"  {col:<22} {best_gs[col]}")
print("=" * 75)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Step 7: Parameter Optimization — Hyperopt (OPTIONAL / STRETCH)
# MAGIC
# MAGIC > **This step is OPTIONAL — only run if you want bonus points.**
# MAGIC > Grid Search in Step 6 is sufficient for the assessment.
# MAGIC
# MAGIC **What it does:** Smarter parameter search using Bayesian Optimization.
# MAGIC Learns from each run and focuses on parameter regions that give better results.
# MAGIC
# MAGIC **Why better than Grid Search:**
# MAGIC
# MAGIC | | Grid Search | Hyperopt |
# MAGIC |--|-------------|---------|
# MAGIC | Strategy | Try all combinations | Learn & focus |
# MAGIC | Runs needed | 24 | 8-10 |
# MAGIC | Databricks native | No | Yes |
# MAGIC | MLflow integration | Manual | Automatic |
# MAGIC
# MAGIC **How it works:**
# MAGIC - Run 1: tries random params → gets ROUGE score
# MAGIC - Run 2: learns from Run 1 → tries better params
# MAGIC - Run 3: learns from Runs 1+2 → focuses on best region
# MAGIC - Finds best params in ~10 runs vs 24 grid runs

# COMMAND ----------

from hyperopt import fmin, tpe, hp, Trials, STATUS_OK
import mlflow
from rouge_score import rouge_scorer as rs

# ── HYPEROPT SEARCH SPACE ────────────────────────────────────────────
# hp.choice → picks from a list of options
# hyperopt will intelligently explore these options
search_space = {
    "chunk_strategy":  hp.choice("chunk_strategy",  ["recursive", "sentence", "token"]),
    "chunk_size":      hp.choice("chunk_size",       [800, 1000, 1200]),
    "chunk_overlap":   hp.choice("chunk_overlap",    [100, 150, 200]),
    "k":               hp.choice("k",                [3, 5, 7]),
    "llm_endpoint":    hp.choice("llm_endpoint",     [
                                    "databricks-meta-llama-3-1-8b-instruct",
                                    "databricks-meta-llama-3-3-70b-instruct"
                                 ]),
    "embedding_endpoint": hp.choice("embedding_endpoint", ["databricks-bge-large-en"])
}

# ground truth for evaluation
ground_truth_ho = pandas_df.iloc[0]["summary"]

def objective(params):
    """
    Called by hyperopt for each trial.
    Builds RAG pipeline with given params, evaluates with ROUGE.
    Returns negative ROUGE-1 F1 (hyperopt minimizes, we want to maximize).
    """
    try:
        # build pipeline with trial params
        emb_ho = DatabricksEmbeddings(endpoint=params["embedding_endpoint"])

        splitter_ho = get_splitter(
            strategy=params["chunk_strategy"],
            chunk_size=int(params["chunk_size"]),
            chunk_overlap=int(params["chunk_overlap"]),
            embeddings=emb_ho
        )

        chunks_ho = []
        for idx, row in pandas_df.iterrows():
            for chunk in splitter_ho.split_text(row["text"]):
                chunks_ho.append(chunk)

        vs_ho        = FAISS.from_texts(texts=chunks_ho, embedding=emb_ho)
        llm_ho       = ChatDatabricks(endpoint=params["llm_endpoint"], max_tokens=512)
        retriever_ho = vs_ho.as_retriever(search_kwargs={"k": int(params["k"])})

        chain_ho = (
            {"context": retriever_ho | format_docs, "question": RunnablePassthrough()}
            | PROMPT
            | llm_ho
            | StrOutputParser()
        )

        gen_sum_ho   = chain_ho.invoke(input_question)
        scorer_ho    = rs.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores_ho    = scorer_ho.score(ground_truth_ho, gen_sum_ho)

        r1_ho = scores_ho["rouge1"].fmeasure
        r2_ho = scores_ho["rouge2"].fmeasure
        rL_ho = scores_ho["rougeL"].fmeasure

        # log each trial to MLflow as a nested run
        with mlflow.start_run(nested=True):
            for key, val in params.items():
                mlflow.log_param(key, val)
            mlflow.set_tag("search_type",   "hyperopt")
            mlflow.set_tag("full_question", input_question)
            mlflow.log_metric("rouge1_f1",  r1_ho)
            mlflow.log_metric("rouge2_f1",  r2_ho)
            mlflow.log_metric("rougeL_f1",  rL_ho)

        print(f"  Trial params: {params} → ROUGE-1: {r1_ho:.4f}")

        # hyperopt minimizes loss → return negative F1 to maximize it
        return {"loss": -r1_ho, "status": STATUS_OK}

    except Exception as e:
        print(f"  Trial failed: {e}")
        return {"loss": 0, "status": STATUS_OK}

# run hyperopt optimization
# max_evals=10 → tries 10 smart combinations (vs 24 grid runs)
# tpe.suggest  → Tree of Parzen Estimators (Bayesian algorithm)
mlflow.set_experiment("/legal-rag-evaluation")

with mlflow.start_run(run_name="hyperopt-search"):
    trials    = Trials()
    best_ho   = fmin(
        fn=objective,        # function to minimize
        space=search_space,  # parameter search space
        algo=tpe.suggest,    # Bayesian optimization algorithm
        max_evals=10,        # number of trials (increase for better results)
        trials=trials
    )

print("\nHyperopt search complete!")
print("Best parameters found:")
print(best_ho)

# COMMAND ----------

# show hyperopt best results
# extract best trial result
best_trial_loss = min(t["result"]["loss"] for t in trials.trials)
best_rouge1     = round(-best_trial_loss, 4)

print("=" * 55)
print("  HYPEROPT BEST RESULT:")
print("=" * 55)
print(f"  Best ROUGE-1 F1: {best_rouge1}")
print(f"  Best params:     {best_ho}")
print("=" * 55)
print("\nView all trials in MLflow:")
print("  Experiments → legal-rag-evaluation → hyperopt-search")
print("  Expand nested runs to see each trial")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Results Summary

# COMMAND ----------

# final summary of this pipeline run
print("=" * 55)
print("      LEGAL RAG PIPELINE — RESULTS SUMMARY")
print("=" * 55)
print(f"  Dataset:            ChicagoHAI/CaseSumm")
print(f"  Cases processed:    {len(pandas_df)}")
print(f"  Total chunks:       {len(texts)}")
print(f"  Chunk strategy:     {chunk_strategy}")
print(f"  Chunk size:         {chunk_size} chars")
print(f"  Chunk overlap:      {chunk_overlap} chars")
print(f"  Embedding model:    {embedding_endpoint}")
print(f"  LLM:                {llm_endpoint}")
print(f"  Chunks retrieved:   k={k}")
print("-" * 55)
print(f"  ROUGE-1 F1:         {scores['rouge1'].fmeasure:.4f}")
print(f"  ROUGE-2 F1:         {scores['rouge2'].fmeasure:.4f}")
print(f"  ROUGE-L F1:         {scores['rougeL'].fmeasure:.4f}")
print("-" * 55)
print(f"  Generated Summary:")
print(f"  {generated_summary[:200]}...")
print("=" * 55)
print("  Logged to MLflow:   /legal-rag-evaluation")
print("  Saved to Delta:     workspace.legal.evaluation_results")
print("=" * 55)
