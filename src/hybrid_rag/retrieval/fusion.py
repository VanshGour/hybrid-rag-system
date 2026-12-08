"""Weighted Reciprocal Rank Fusion (RRF) for merging dense and sparse retrieval lists."""

from hybrid_rag.models import RetrievedChunk


def reciprocal_rank_fusion(
    dense_results: list[RetrievedChunk],
    sparse_results: list[RetrievedChunk],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse dense and sparse result lists using weighted Reciprocal Rank Fusion.

    RRF score: `sum_m weight_m / (rrf_k + rank_m)` (1-indexed ranks).
    """
    fused: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = item.chunk.chunk_id
        contrib = dense_weight / (rrf_k + rank)
        fused[cid] = RetrievedChunk(
            chunk=item.chunk,
            score=contrib,
            dense_score=item.dense_score,
            dense_rank=rank,
            rrf_score=contrib,
        )

    for rank, item in enumerate(sparse_results, start=1):
        cid = item.chunk.chunk_id
        contrib = sparse_weight / (rrf_k + rank)
        if cid in fused:
            existing = fused[cid]
            new_rrf = (existing.rrf_score or 0.0) + contrib
            existing.rrf_score = new_rrf
            existing.score = new_rrf
            existing.sparse_score = item.sparse_score
            existing.sparse_rank = rank
        else:
            fused[cid] = RetrievedChunk(
                chunk=item.chunk,
                score=contrib,
                sparse_score=item.sparse_score,
                sparse_rank=rank,
                rrf_score=contrib,
            )

    ranked = sorted(fused.values(), key=lambda x: x.score, reverse=True)
    return ranked[:top_k] if top_k is not None else ranked
