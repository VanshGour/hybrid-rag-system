"""Tests for BM25 sparse search, Qdrant dense search, RRF fusion, and reranking."""

from pathlib import Path

from hybrid_rag.config import Settings
from hybrid_rag.models import DocumentInput, RetrievalMode
from hybrid_rag.pipeline import HybridRAGPipeline
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion


def _build_seeded_pipeline(tmp_path: Path) -> HybridRAGPipeline:
    settings = Settings(data_dir=tmp_path / "store", vector_store_backend="qdrant_memory")
    pipeline = HybridRAGPipeline(settings=settings)
    pipeline.ingest_documents(
        [
            DocumentInput(
                source="runbook.md",
                content=(
                    "# Redis Runbook\n\nError ERR_REDIS_OOM_503 means "
                    "set maxmemory-policy to allkeys-lru."
                ),
                metadata={"team": "infra"},
            ),
            DocumentInput(
                source="auth.md",
                content=(
                    "# Auth Policy\n\nDeveloper rate limit is 60 requests "
                    "per minute with 429 Retry-After."
                ),
                metadata={"team": "security"},
            ),
            DocumentInput(
                source="rag.md",
                content=(
                    "# Retrieval\n\nReciprocal Rank Fusion combines "
                    "dense vectors and BM25 lexical scores."
                ),
                metadata={"team": "ai"},
            ),
        ]
    )
    return pipeline


def test_sparse_bm25_matches_exact_error_code(tmp_path: Path) -> None:
    pipeline = _build_seeded_pipeline(tmp_path)
    hits = pipeline.sparse.search("ERR_REDIS_OOM_503", top_k=3)
    assert hits
    assert hits[0].chunk.source == "runbook.md"


def test_dense_search_and_metadata_filtering(tmp_path: Path) -> None:
    pipeline = _build_seeded_pipeline(tmp_path)
    hits = pipeline.dense.search("rate limit requests", top_k=3, filters={"team": "security"})
    assert len(hits) == 1
    assert hits[0].chunk.source == "auth.md"


def test_rrf_fusion_boosts_dual_ranked_candidates(tmp_path: Path) -> None:
    pipeline = _build_seeded_pipeline(tmp_path)
    dense_hits = pipeline.dense.search("Reciprocal Rank Fusion BM25", top_k=3)
    sparse_hits = pipeline.sparse.search("Reciprocal Rank Fusion BM25", top_k=3)
    fused = reciprocal_rank_fusion(dense_hits, sparse_hits, rrf_k=60)
    assert fused
    assert fused[0].chunk.source == "rag.md"
    assert fused[0].dense_rank is not None
    assert fused[0].sparse_rank is not None


def test_hybrid_retrieve_with_reranker(tmp_path: Path) -> None:
    pipeline = _build_seeded_pipeline(tmp_path)
    results, timings = pipeline.retrieve(
        query="ERR_REDIS_OOM_503 maxmemory-policy",
        top_k=2,
        mode=RetrievalMode.HYBRID,
        use_reranker=True,
    )
    assert results
    assert results[0].chunk.source == "runbook.md"
    assert results[0].rerank_score is not None
    assert timings.fusion_ms >= 0.0
    assert timings.rerank_ms >= 0.0
