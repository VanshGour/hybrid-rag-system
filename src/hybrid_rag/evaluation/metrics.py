"""IR and RAG metrics: Recall@K, Precision@K, MRR, NDCG@K, and Citation Precision."""

import math


def recall_at_k(retrieved_sources: list[str], relevant_sources: set[str], k: int) -> float:
    """Fraction of relevant sources found within the top-k retrieved items."""
    if not relevant_sources:
        return 1.0
    top = set(retrieved_sources[:k])
    return len(top & relevant_sources) / len(relevant_sources)


def precision_at_k(retrieved_sources: list[str], relevant_sources: set[str], k: int) -> float:
    """Fraction of unique top-k retrieved items that belong to `relevant_sources`."""
    top = retrieved_sources[:k]
    if not top:
        return 0.0
    hits = sum(1 for src in top if src in relevant_sources)
    return hits / len(top)


def reciprocal_rank(retrieved_sources: list[str], relevant_sources: set[str]) -> float:
    """Reciprocal of the 1-based rank of the first relevant source."""
    for rank, src in enumerate(retrieved_sources, start=1):
        if src in relevant_sources:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_sources: list[str], relevant_sources: set[str], k: int) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at rank `k`."""
    if not relevant_sources:
        return 1.0
    top = retrieved_sources[:k]
    dcg = 0.0
    seen: set[str] = set()
    for rank, src in enumerate(top, start=1):
        if src in relevant_sources and src not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(src)
    ideal_hits = min(len(relevant_sources), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def citation_precision(cited_sources: list[str], relevant_sources: set[str]) -> float:
    """Fraction of cited sources that match ground-truth relevant sources."""
    if not cited_sources:
        return 0.0
    hits = sum(1 for src in cited_sources if src in relevant_sources)
    return hits / len(cited_sources)
