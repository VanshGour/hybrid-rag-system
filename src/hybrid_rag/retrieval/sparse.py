"""Sparse lexical retriever powered by Okapi BM25 with metadata filtering."""

import re
from typing import Any

from rank_bm25 import BM25Okapi

from hybrid_rag.models import Chunk, RetrievedChunk

_BM25_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-/]*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving technical identifiers (e.g., `err_404`, `v1.2`)."""
    return _BM25_TOKEN_RE.findall(text.lower())


def matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    """Evaluate exact-match metadata filters against a chunk's top-level & nested metadata."""
    if not filters:
        return True
    for key, expected in filters.items():
        if key == "source" and chunk.source != expected:
            return False
        elif key == "doc_id" and chunk.doc_id != expected:
            return False
        elif key == "section" and chunk.section != expected:
            return False
        elif key not in {"source", "doc_id", "section"}:
            if chunk.metadata.get(key) != expected:
                return False
    return True


class BM25Retriever:
    """In-memory Okapi BM25 index synchronized with the document store."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    @property
    def size(self) -> int:
        return len(self._chunks)

    def rebuild(self, chunks: list[Chunk]) -> None:
        """Rebuild the BM25 index from the current active chunk collection."""
        self._chunks = list(chunks)
        self._tokenized_corpus = [
            tokenize_for_bm25(f"{c.section} {c.source} {c.text}") for c in self._chunks
        ]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

    def search(
        self,
        query: str,
        top_k: int = 15,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k BM25 hits matching optional metadata filters."""
        if not self._bm25 or not self._chunks:
            return []
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk = self._chunks[idx]
            if not matches_filters(chunk, filters):
                continue
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    sparse_score=score,
                    sparse_rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results
