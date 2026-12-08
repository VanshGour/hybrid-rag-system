# Production-Grade Hybrid RAG System

A modular, evaluation-driven **Hybrid Retrieval-Augmented Generation (RAG)** service combining **Okapi BM25 sparse search**, **Qdrant dense vector search**, **Reciprocal Rank Fusion (RRF)**, **second-stage reranking**, **citation & grounding guardrails**, and an **automated ablation evaluation harness**.

## Architecture

```mermaid
flowchart LR
    Docs["Docs (.md, .txt, .pdf, .json)"] --> Loader["Loader + SHA-256 Dedup"]
    Loader --> Chunker["Structure-Aware Chunker"]
    Chunker --> BM25["BM25 Sparse Index"]
    Chunker --> Dense["Qdrant Dense Vector Index"]

    Q["User Query"] --> BM25
    Q --> Dense
    BM25 --> RRF["Reciprocal Rank Fusion (RRF)"]
    Dense --> RRF
    RRF --> Rerank["Second-Stage Reranker"]
    Rerank --> Gate{"Retrieval Confidence Gate"}
    Gate -- "Below Threshold" --> Abstain["Safe Abstention"]
    Gate -- "Pass" --> LLM["Grounded LLM Synthesizer"]
    LLM --> Verify["Citation & Grounding Verifier"]
    Verify --> Resp["Answer + Verified Citations + Stage Timings"]
```

## Key Engineering Features
- **Hybrid Retrieval + RRF:** Runs lexical BM25 (exact IDs, error codes, SKUs) and dense cosine search (semantic paraphrasing) in parallel, merging ranked lists via `weight / (rrf_k + rank)`.
- **Idempotent Ingestion & Provenance:** SHA-256 content hashing skips unchanged documents, updates modified documents atomically, and tracks `source`, `section`, `page`, and character offsets per chunk.
- **Citation & Grounding Guardrails:** Enforces inline `[n]` citations, validates citation indices against retrieved chunks, scores lexical/semantic grounding, and triggers safe abstention on out-of-domain queries.
- **Pluggable Providers:** Works zero-config offline (`local_hash` embeddings + `qdrant_memory` + `extractive` grounded synthesizer) or scales to production (`sentence_transformers` / `openai` embeddings, remote `qdrant`, `cross_encoder` reranker, and `openai` / `ollama` LLMs).
- **Automated Ablation Evals & Telemetry:** Compares `BM25 Only`, `Dense Only`, `Hybrid (RRF)`, and `Hybrid (RRF + Rerank)` across `Recall@5`, `Precision@5`, `MRR`, `NDCG@5`, `Citation Precision`, and `Abstention Accuracy`, with per-stage millisecond timings and `X-Request-ID` tracing.

## Quickstart (Local)

```bash
# 1. Create & activate virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2. Install package + dev tools
pip install -e ".[dev]"

# Optional: install HuggingFace embeddings & cross-encoder reranker
# pip install -e ".[dev,ml]"

# 3. Copy environment config
cp .env.example .env

# 4. Run tests & lint
pytest -v
ruff check src tests

# 5. Run automated ablation evaluation
hybrid-rag-eval --docs-dir data/sample_docs --eval-file data/eval/golden_qa.jsonl

# 6. Start FastAPI server + interactive Workbench UI
uvicorn hybrid_rag.api.app:app --reload
```

Open `http://localhost:8000` for the interactive **Hybrid RAG Workbench** or `http://localhost:8000/docs` for Swagger API docs.

## Docker Compose (API + Qdrant)

```bash
docker compose up --build
```

## API Endpoints
- `GET /` — Interactive Hybrid RAG Workbench UI
- `GET /health` — Provider & index status
- `POST /ingest` — Batch JSON document ingestion
- `POST /ingest/files` — Multipart upload (`.md`, `.txt`, `.pdf`, `.json`, `.jsonl`)
- `POST /ingest/sample` — Load bundled technical sample corpus
- `GET /documents` / `DELETE /documents/{doc_id}` — List or delete indexed documents
- `POST /query` — Run `hybrid`, `dense`, or `sparse` RAG query with verified citations & stage timings
- `POST /evaluate` — Run 4-way ablation benchmark
- `GET /metrics` — Latency percentiles (`p50`, `p95`) and abstention/grounding telemetry
