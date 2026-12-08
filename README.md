# VeriRAG — Hybrid Retrieval & Citation-Verified RAG Engine

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-dc244c.svg)](https://qdrant.tech/)
[![CI](https://github.com/VanshGour/hybrid-rag-system/actions/workflows/ci.yml/badge.svg)](https://github.com/VanshGour/hybrid-rag-system/actions/workflows/ci.yml)
[![Code style: Ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)

**VeriRAG** is an evaluation-driven, production-oriented **Hybrid Retrieval-Augmented Generation (RAG)** service. Instead of relying on naive vector similarity alone, it combines **Okapi BM25 lexical search** and **Qdrant dense vector retrieval** through **Reciprocal Rank Fusion (RRF)**, refines top candidates with a **second-stage reranker**, enforces **citation & faithfulness guardrails**, and ships with an **automated 4-way ablation benchmark** and an interactive **Developer Console UI**.

---

## Why VeriRAG?

| Failure Mode in Naive RAG | How VeriRAG Solves It |
|---|---|
| Vector search misses exact error codes (`ERR_REDIS_OOM_503`), SKUs, or API paths | Parallel **Okapi BM25** retriever with identifier-preserving tokenization |
| Raw BM25 & cosine scores live on incompatible scales | **Weighted Reciprocal Rank Fusion (`1 / (60 + rank)`)** merges ranks without brittle calibration |
| Re-ingesting updated docs creates duplicate/stale chunks | **SHA-256 content hashing** skips unchanged files and atomically replaces modified documents |
| LLMs hallucinate unsupported claims or fake `[9]` citations | **Confidence Gate + Citation Verifier** checks `[n]` bounds, scores sentence grounding, and triggers **safe abstention** |
| Hard to prove retrieval changes actually improve quality | Built-in **4-way ablation runner** (`Sparse` vs `Dense` vs `Hybrid` vs `Hybrid + Rerank`) measuring IR + grounding metrics |

---

## System Architecture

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
    Verify --> Resp["Verified Answer + Citations + Stage Timings"]
```

---

## Ablation Benchmark (`hybrid-rag-eval`)

Evaluated on the bundled technical corpus ([`data/sample_docs`](data/sample_docs)) and golden dataset ([`data/eval/golden_qa.jsonl`](data/eval/golden_qa.jsonl)) using the zero-API offline stack:

| Pipeline | Recall@5 | Precision@5 | MRR | NDCG@5 | Cite Prec | KW Hit | Abstain Acc | Mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25 Sparse Only | 1.000 | 0.550 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 1.0 |
| Dense Only | 1.000 | 0.467 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 2.2 |
| Hybrid (RRF) | 1.000 | 0.467 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 2.7 |
| Hybrid (RRF + Rerank) | 1.000 | 0.467 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 3.5 |

---

## Quickstart

### 1. Local Setup (Runs Offline Out-of-the-Box)

```bash
git clone https://github.com/VanshGour/hybrid-rag-system.git
cd hybrid-rag-system

python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e ".[dev]"
# Optional: HuggingFace SentenceTransformers + CrossEncoder reranker
# pip install -e ".[dev,ml]"

cp .env.example .env
```

### 2. Run Tests, Lint & Evaluation

```bash
ruff check src tests
pytest -v
hybrid-rag-eval --docs-dir data/sample_docs --eval-file data/eval/golden_qa.jsonl
```

### 3. Launch API & Developer Console UI

```bash
uvicorn hybrid_rag.api.app:app --reload
```

- **Developer Console UI:** `http://127.0.0.1:8000` (live KPI cards, sample query chips, latency waterfall bar, BM25/Dense/RRF/Rerank score inspector, and one-click ablation benchmark)
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### 4. Docker Compose (FastAPI + Qdrant)

```bash
docker compose up --build
```

---

## API Walkthrough (`curl`)

```bash
# 1. Load bundled technical corpus
curl -X POST http://127.0.0.1:8000/ingest/sample

# 2. Query with Hybrid Retrieval + Reranking
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What should I do when ERR_REDIS_OOM_503 occurs in production?",
    "mode": "hybrid",
    "use_reranker": true,
    "top_k": 5
  }'

# 3. Inspect latency percentiles & grounding telemetry
curl http://127.0.0.1:8000/metrics
```

---

## Pluggable Production Backends (`.env`)

| Component | Offline Default | Production Options |
|---|---|---|
| Embeddings (`EMBEDDING_PROVIDER`) | `local_hash` | `sentence_transformers`, `openai` |
| Vector DB (`VECTOR_STORE_BACKEND`) | `qdrant_memory` | `qdrant_remote`, `numpy` |
| Reranker (`RERANKER_PROVIDER`) | `lexical` | `cross_encoder`, `none` |
| LLM (`LLM_PROVIDER`) | `extractive` | `openai` (any OpenAI-compatible API), `ollama` |

---

## Project Structure

```text
hybrid-rag-system/
├── src/hybrid_rag/
│   ├── api/            # FastAPI endpoints + VeriRAG Console UI
│   ├── evaluation/     # IR/grounding metrics + 4-way ablation runner
│   ├── generation/     # Grounded prompts, LLM adapters & citation verifier
│   ├── ingestion/      # Multi-format loader + structure-aware chunker
│   ├── observability/  # Structured JSON logger + latency/grounding metrics
│   ├── retrieval/      # BM25, Qdrant dense, RRF fusion & rerankers
│   ├── config.py       # Pydantic Settings
│   ├── models.py       # Typed schemas
│   └── pipeline.py     # Thread-safe RAG orchestrator
├── data/
│   ├── sample_docs/    # Sample engineering runbooks & specs
│   └── eval/           # Golden Q&A benchmark cases
├── tests/              # Unit, guardrail, eval & FastAPI integration tests
├── Dockerfile
└── docker-compose.yml
```
