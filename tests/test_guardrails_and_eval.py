"""Tests for citation verification guardrails, IR metrics, and ablation evaluation."""

from pathlib import Path

from hybrid_rag.config import Settings
from hybrid_rag.evaluation.metrics import (
    citation_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from hybrid_rag.evaluation.runner import evaluate_pipeline, load_eval_cases
from hybrid_rag.generation.prompts import ABSTENTION_TEXT
from hybrid_rag.generation.verifier import verify_answer
from hybrid_rag.ingestion.loader import load_file
from hybrid_rag.models import Chunk, RetrievedChunk
from hybrid_rag.pipeline import HybridRAGPipeline


def _sample_retrieved() -> list[RetrievedChunk]:
    c1 = Chunk(
        chunk_id="d1::c0",
        doc_id="d1",
        source="redis.md",
        text="Set maxmemory-policy to allkeys-lru to resolve ERR_REDIS_OOM_503.",
        section="Memory",
        chunk_index=0,
        char_start=0,
        char_end=64,
        content_hash="abc",
    )
    return [RetrievedChunk(chunk=c1, score=0.9)]


def test_verifier_accepts_grounded_answer_and_flags_bad_citations() -> None:
    chunks = _sample_retrieved()
    good = verify_answer(
        "Set maxmemory-policy to allkeys-lru to fix ERR_REDIS_OOM_503 [1].",
        chunks,
    )
    assert good.is_grounded is True
    assert good.valid_citations == [1]
    assert good.invalid_citations == []

    bad_cite = verify_answer("Set maxmemory-policy to allkeys-lru [9].", chunks)
    assert bad_cite.is_grounded is False
    assert bad_cite.invalid_citations == [9]

    abstained = verify_answer(ABSTENTION_TEXT, chunks)
    assert abstained.abstained is True


def test_ir_metrics_calculations() -> None:
    retrieved = ["a.md", "b.md", "c.md"]
    relevant = {"b.md", "d.md"}
    assert recall_at_k(retrieved, relevant, k=3) == 0.5
    assert round(precision_at_k(retrieved, relevant, k=2), 2) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) < 1.0
    assert citation_precision(["b.md", "a.md"], relevant) == 0.5


async def test_end_to_end_ablation_on_sample_corpus(tmp_path: Path) -> None:
    docs_dir = Path("data/sample_docs")
    eval_file = Path("data/eval/golden_qa.jsonl")
    settings = Settings(data_dir=tmp_path / "eval_store", vector_store_backend="qdrant_memory")
    pipeline = HybridRAGPipeline(settings=settings)

    docs = [load_file(p, base_dir=docs_dir) for p in sorted(docs_dir.rglob("*")) if p.is_file()]
    pipeline.ingest_documents(docs)
    cases = load_eval_cases(eval_file)

    reports = await evaluate_pipeline(pipeline=pipeline, cases=cases, top_k=5)
    assert len(reports) == 4
    hybrid_rerank = reports[-1]
    assert hybrid_rerank.label == "Hybrid (RRF + Rerank)"
    assert hybrid_rerank.recall_at_5 >= 0.85
    assert hybrid_rerank.abstention_accuracy >= 0.90
