"""Dense vector retriever supporting Qdrant (in-memory or remote) and NumPy fallback."""

import uuid
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from hybrid_rag.config import Settings
from hybrid_rag.models import Chunk, RetrievedChunk
from hybrid_rag.retrieval.embeddings import BaseEmbedder
from hybrid_rag.retrieval.sparse import matches_filters


def _chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class DenseRetriever:
    """Vector index supporting Qdrant and NumPy cosine similarity."""

    def __init__(self, settings: Settings, embedder: BaseEmbedder) -> None:
        self.settings = settings
        self.embedder = embedder
        self.backend = settings.vector_store_backend
        self.collection = settings.qdrant_collection

        self._client: QdrantClient | None = None
        self._numpy_vectors: np.ndarray | None = None
        self._numpy_chunks: list[Chunk] = []

        if self.backend == "qdrant_memory":
            self._client = QdrantClient(":memory:")
            self._ensure_qdrant_collection()
        elif self.backend == "qdrant_remote":
            self._client = QdrantClient(url=settings.qdrant_url)
            self._ensure_qdrant_collection()

    def _ensure_qdrant_collection(self) -> None:
        assert self._client is not None
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection not in existing:
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config=qmodels.VectorParams(
                    size=self.embedder.dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        """Embed and upsert chunks into the configured vector backend."""
        if not chunks:
            return
        vectors = self.embedder.embed_texts([f"{c.section}\n{c.text}" for c in chunks])

        if self._client is not None:
            points = [
                qmodels.PointStruct(
                    id=_chunk_uuid(chunk.chunk_id),
                    vector=vectors[idx].tolist(),
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "doc_id": chunk.doc_id,
                        "source": chunk.source,
                        "section": chunk.section,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "content_hash": chunk.content_hash,
                        "text": chunk.text,
                        "metadata": chunk.metadata,
                    },
                )
                for idx, chunk in enumerate(chunks)
            ]
            self._client.upsert(collection_name=self.collection, points=points)
            return

        # NumPy fallback
        chunk_map = {c.chunk_id: i for i, c in enumerate(self._numpy_chunks)}
        for idx, chunk in enumerate(chunks):
            vec = vectors[idx : idx + 1]
            if chunk.chunk_id in chunk_map:
                pos = chunk_map[chunk.chunk_id]
                self._numpy_chunks[pos] = chunk
                assert self._numpy_vectors is not None
                self._numpy_vectors[pos] = vec[0]
            else:
                self._numpy_chunks.append(chunk)
                self._numpy_vectors = (
                    vec
                    if self._numpy_vectors is None
                    else np.vstack([self._numpy_vectors, vec])
                )

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all vectors belonging to a document ID."""
        if self._client is not None:
            self._client.delete(
                collection_name=self.collection,
                points_selector=qmodels.FilterSelector(
                    filter=qmodels.Filter(
                        must=[
                            qmodels.FieldCondition(
                                key="doc_id",
                                match=qmodels.MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
            )
            return

        if not self._numpy_chunks:
            return
        keep_indices = [i for i, c in enumerate(self._numpy_chunks) if c.doc_id != doc_id]
        self._numpy_chunks = [self._numpy_chunks[i] for i in keep_indices]
        if keep_indices and self._numpy_vectors is not None:
            self._numpy_vectors = self._numpy_vectors[keep_indices]
        else:
            self._numpy_vectors = None

    def search(
        self,
        query: str,
        top_k: int = 15,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run dense cosine similarity search with optional metadata filtering."""
        q_vec = self.embedder.embed_query(query)

        if self._client is not None:
            q_filter = self._build_qdrant_filter(filters)
            response = self._client.query_points(
                collection_name=self.collection,
                query=q_vec.tolist(),
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
            results: list[RetrievedChunk] = []
            for rank, hit in enumerate(response.points, start=1):
                payload = hit.payload or {}
                chunk = Chunk(
                    chunk_id=payload["chunk_id"],
                    doc_id=payload["doc_id"],
                    source=payload["source"],
                    text=payload["text"],
                    section=payload.get("section", ""),
                    page=payload.get("page"),
                    chunk_index=payload.get("chunk_index", 0),
                    char_start=payload.get("char_start", 0),
                    char_end=payload.get("char_end", 0),
                    content_hash=payload.get("content_hash", ""),
                    metadata=payload.get("metadata", {}),
                )
                score = float(hit.score)
                results.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=score,
                        dense_score=score,
                        dense_rank=rank,
                    )
                )
            return results

        if self._numpy_vectors is None or not self._numpy_chunks:
            return []

        sims = self._numpy_vectors @ q_vec
        ranked = np.argsort(-sims)
        results = []
        for idx in ranked:
            chunk = self._numpy_chunks[int(idx)]
            if not matches_filters(chunk, filters):
                continue
            score = float(sims[int(idx)])
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    dense_score=score,
                    dense_rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results

    @staticmethod
    def _build_qdrant_filter(filters: dict[str, Any] | None) -> qmodels.Filter | None:
        if not filters:
            return None
        conditions = []
        for key, value in filters.items():
            field_key = key if key in {"source", "doc_id", "section"} else f"metadata.{key}"
            conditions.append(
                qmodels.FieldCondition(
                    key=field_key,
                    match=qmodels.MatchValue(value=value),
                )
            )
        return qmodels.Filter(must=conditions)
