"""Rerankers for second-stage precision refinement over fused candidate chunks."""

from abc import ABC, abstractmethod

from hybrid_rag.config import Settings
from hybrid_rag.models import RetrievedChunk
from hybrid_rag.retrieval.sparse import tokenize_for_bm25


class BaseReranker(ABC):
    """Abstract interface for second-stage chunk rerankers."""

    @abstractmethod
    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        """Rescore and return the top-k candidate chunks."""


class NoOpReranker(BaseReranker):
    """Pass-through reranker used when reranking is disabled."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        return candidates[:top_k]


class LexicalSemanticReranker(BaseReranker):
    """Fast cross-term reranker combining query coverage, bigram hits, and RRF prior."""

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        q_tokens = tokenize_for_bm25(query)
        q_set = set(q_tokens)
        q_bigrams = {(q_tokens[i], q_tokens[i + 1]) for i in range(len(q_tokens) - 1)}
        q_lower = query.strip().lower()

        max_prior = max((c.score for c in candidates), default=1.0) or 1.0
        rescored: list[RetrievedChunk] = []

        for cand in candidates:
            doc_tokens = tokenize_for_bm25(f"{cand.chunk.section} {cand.chunk.text}")
            doc_set = set(doc_tokens)
            doc_bigrams = {
                (doc_tokens[i], doc_tokens[i + 1]) for i in range(len(doc_tokens) - 1)
            }

            unigram_cov = len(q_set & doc_set) / len(q_set) if q_set else 0.0
            bigram_cov = len(q_bigrams & doc_bigrams) / len(q_bigrams) if q_bigrams else 0.0
            exact_phrase_bonus = 0.25 if q_lower and q_lower in cand.chunk.text.lower() else 0.0
            sec_tokens = set(tokenize_for_bm25(cand.chunk.section))
            section_bonus = 0.15 if q_set and cand.chunk.section and (q_set & sec_tokens) else 0.0
            prior_norm = cand.score / max_prior

            final_score = round(
                0.45 * unigram_cov
                + 0.20 * bigram_cov
                + 0.20 * prior_norm
                + exact_phrase_bonus
                + section_bonus,
                6,
            )
            updated = cand.model_copy(
                update={"rerank_score": final_score, "score": final_score}
            )
            rescored.append(updated)

        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:top_k]


class CrossEncoderReranker(BaseReranker):
    """Cross-encoder neural reranker powered by `sentence-transformers`."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install with `pip install -e .[ml]`."
            ) from exc
        self._model = CrossEncoder(model_name)

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        pairs = [(query, f"{c.chunk.section}\n{c.chunk.text}".strip()) for c in candidates]
        scores = self._model.predict(pairs)
        rescored = [
            cand.model_copy(update={"rerank_score": float(sc), "score": float(sc)})
            for cand, sc in zip(candidates, scores, strict=True)
        ]
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored[:top_k]


def build_reranker(settings: Settings) -> BaseReranker:
    """Instantiate the configured reranker."""
    if settings.reranker_provider == "cross_encoder":
        return CrossEncoderReranker(settings.reranker_model)
    if settings.reranker_provider == "none":
        return NoOpReranker()
    return LexicalSemanticReranker()
