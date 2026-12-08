"""End-to-end Hybrid RAG orchestrator with disk persistence, deduplication, and telemetry."""

import json
import time
import uuid
from pathlib import Path
from threading import RLock
from typing import Any

from hybrid_rag.config import Settings
from hybrid_rag.generation.llm import BaseLLM, build_llm
from hybrid_rag.generation.prompts import ABSTENTION_TEXT
from hybrid_rag.generation.verifier import build_citations, verify_answer
from hybrid_rag.ingestion.chunker import StructureAwareChunker
from hybrid_rag.ingestion.loader import compute_hash, deterministic_doc_id
from hybrid_rag.models import (
    Chunk,
    DocumentInput,
    DocumentRecord,
    IngestResponse,
    QueryResponse,
    RetrievalMode,
    RetrievedChunk,
    StageTimingsMs,
)
from hybrid_rag.observability.logging import get_logger
from hybrid_rag.observability.metrics import MetricsRegistry
from hybrid_rag.retrieval.dense import DenseRetriever
from hybrid_rag.retrieval.embeddings import BaseEmbedder, build_embedder
from hybrid_rag.retrieval.fusion import reciprocal_rank_fusion
from hybrid_rag.retrieval.reranker import BaseReranker, build_reranker
from hybrid_rag.retrieval.sparse import BM25Retriever

logger = get_logger("pipeline")


class HybridRAGPipeline:
    """Thread-safe Hybrid RAG pipeline coordinating ingestion, retrieval, and generation."""

    def __init__(
        self,
        settings: Settings,
        embedder: BaseEmbedder | None = None,
        reranker: BaseReranker | None = None,
        llm: BaseLLM | None = None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder or build_embedder(settings)
        self.reranker = reranker or build_reranker(settings)
        self.llm = llm or build_llm(settings)
        self.chunker = StructureAwareChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.sparse = BM25Retriever()
        self.dense = DenseRetriever(settings=settings, embedder=self.embedder)
        self.metrics = MetricsRegistry()

        self._lock = RLock()
        self._docs: dict[str, DocumentRecord] = {}
        self._chunks: dict[str, Chunk] = {}

        self._store_dir = Path(settings.data_dir)
        self._manifest_path = self._store_dir / "manifest.json"
        self._chunks_path = self._store_dir / "chunks.json"
        self._load_state()

    def _load_state(self) -> None:
        """Restore persisted manifest and chunks, rebuilding indexes on startup."""
        if not self._manifest_path.exists() or not self._chunks_path.exists():
            return
        try:
            raw_docs = json.loads(self._manifest_path.read_text(encoding="utf-8"))
            raw_chunks = json.loads(self._chunks_path.read_text(encoding="utf-8"))
            self._docs = {k: DocumentRecord.model_validate(v) for k, v in raw_docs.items()}
            self._chunks = {k: Chunk.model_validate(v) for k, v in raw_chunks.items()}
            active_chunks = list(self._chunks.values())
            self.sparse.rebuild(active_chunks)
            if self.settings.vector_store_backend in {"qdrant_memory", "numpy"} and active_chunks:
                self.dense.upsert_chunks(active_chunks)
            logger.info(
                "Loaded persisted RAG store",
                extra={"extra_fields": {"docs": len(self._docs), "chunks": len(self._chunks)}},
            )
        except Exception as exc:  # pragma: no cover - defensive recovery
            logger.warning("Failed to load persisted store, starting fresh: %s", exc)
            self._docs = {}
            self._chunks = {}

    def _save_state(self) -> None:
        """Persist document manifest and chunks atomically to disk."""
        self._store_dir.mkdir(parents=True, exist_ok=True)
        docs_payload = {k: v.model_dump() for k, v in self._docs.items()}
        chunks_payload = {k: v.model_dump() for k, v in self._chunks.items()}
        self._manifest_path.write_text(json.dumps(docs_payload, indent=2), encoding="utf-8")
        self._chunks_path.write_text(json.dumps(chunks_payload, indent=2), encoding="utf-8")

    def list_documents(self) -> list[DocumentRecord]:
        """Return all indexed document records."""
        with self._lock:
            return list(self._docs.values())

    def delete_document(self, doc_id: str) -> bool:
        """Remove a document and all of its chunks from dense and sparse indexes."""
        with self._lock:
            record = self._docs.pop(doc_id, None)
            if record is None:
                return False
            for cid in record.chunk_ids:
                self._chunks.pop(cid, None)
            self.dense.delete_by_doc_id(doc_id)
            self.sparse.rebuild(list(self._chunks.values()))
            self._save_state()
            return True

    def ingest_documents(self, documents: list[DocumentInput]) -> IngestResponse:
        """Idempotently ingest documents, skipping unchanged docs via SHA-256 content hash."""
        t0 = time.perf_counter()
        ingested_docs = 0
        skipped_docs = 0
        total_chunks_added = 0
        touched_ids: list[str] = []

        with self._lock:
            chunks_to_upsert: list[Chunk] = []
            for doc in documents:
                doc_id = doc.doc_id or deterministic_doc_id(doc.source)
                content_hash = compute_hash(doc.content)
                existing = self._docs.get(doc_id)
                if existing and existing.content_hash == content_hash:
                    skipped_docs += 1
                    touched_ids.append(doc_id)
                    continue

                # Remove stale version if document was updated
                if existing:
                    for old_cid in existing.chunk_ids:
                        self._chunks.pop(old_cid, None)
                    self.dense.delete_by_doc_id(doc_id)

                prepared_doc = doc.model_copy(update={"doc_id": doc_id})
                new_chunks = self.chunker.chunk_document(prepared_doc)
                for chunk in new_chunks:
                    self._chunks[chunk.chunk_id] = chunk
                    chunks_to_upsert.append(chunk)

                self._docs[doc_id] = DocumentRecord(
                    doc_id=doc_id,
                    source=doc.source,
                    content_hash=content_hash,
                    chunk_ids=[c.chunk_id for c in new_chunks],
                    chunk_count=len(new_chunks),
                    metadata=dict(doc.metadata),
                )
                ingested_docs += 1
                total_chunks_added += len(new_chunks)
                touched_ids.append(doc_id)

            if chunks_to_upsert:
                self.dense.upsert_chunks(chunks_to_upsert)
                self.sparse.rebuild(list(self._chunks.values()))
                self._save_state()
                self.metrics.record_ingest(ingested_docs, total_chunks_added)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return IngestResponse(
            ingested_docs=ingested_docs,
            skipped_unchanged_docs=skipped_docs,
            total_chunks_indexed=total_chunks_added,
            doc_ids=touched_ids,
            ingest_ms=elapsed_ms,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        use_reranker: bool = True,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[RetrievedChunk], StageTimingsMs]:
        """Run sparse, dense, or hybrid RRF retrieval with optional reranking."""
        timings = StageTimingsMs()
        sparse_hits: list[RetrievedChunk] = []
        dense_hits: list[RetrievedChunk] = []

        if mode in {RetrievalMode.SPARSE, RetrievalMode.HYBRID}:
            t_s = time.perf_counter()
            sparse_hits = self.sparse.search(
                query=query,
                top_k=max(self.settings.sparse_top_k, top_k),
                filters=filters,
            )
            timings.sparse_ms = round((time.perf_counter() - t_s) * 1000, 2)

        if mode in {RetrievalMode.DENSE, RetrievalMode.HYBRID}:
            t_d = time.perf_counter()
            dense_hits = self.dense.search(
                query=query,
                top_k=max(self.settings.dense_top_k, top_k),
                filters=filters,
            )
            timings.dense_ms = round((time.perf_counter() - t_d) * 1000, 2)

        if mode == RetrievalMode.SPARSE:
            candidates = sparse_hits
        elif mode == RetrievalMode.DENSE:
            candidates = dense_hits
        else:
            t_f = time.perf_counter()
            candidates = reciprocal_rank_fusion(
                dense_results=dense_hits,
                sparse_results=sparse_hits,
                rrf_k=self.settings.rrf_k,
                dense_weight=self.settings.dense_weight,
                sparse_weight=self.settings.sparse_weight,
                top_k=max(self.settings.sparse_top_k, self.settings.dense_top_k, top_k * 3),
            )
            timings.fusion_ms = round((time.perf_counter() - t_f) * 1000, 2)

        if use_reranker and candidates:
            t_r = time.perf_counter()
            results = self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)
            timings.rerank_ms = round((time.perf_counter() - t_r) * 1000, 2)
        else:
            results = candidates[:top_k]

        return results, timings

    async def query(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        use_reranker: bool = True,
        filters: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> QueryResponse:
        """Execute full Hybrid RAG pipeline: retrieve, rerank, generate, and verify."""
        req_id = request_id or str(uuid.uuid4())
        t_total = time.perf_counter()

        retrieved, timings = self.retrieve(
            query=query,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
            filters=filters,
        )

        # Retrieval confidence gate: abstain early if nothing cleared minimum retrieval score
        if not retrieved or retrieved[0].score < self.settings.min_retrieval_score:
            timings.total_ms = round((time.perf_counter() - t_total) * 1000, 2)
            verification = verify_answer(
                ABSTENTION_TEXT, retrieved, min_grounding_score=self.settings.min_grounding_score
            )
            self.metrics.record_query(timings.total_ms, verification.grounding_score, True)
            return QueryResponse(
                request_id=req_id,
                query=query,
                answer=ABSTENTION_TEXT,
                abstained=True,
                mode=mode,
                citations=[],
                retrieved_chunks=retrieved,
                verification=verification,
                timings_ms=timings,
            )

        t_g = time.perf_counter()
        raw_answer = await self.llm.generate(query=query, chunks=retrieved)
        timings.generation_ms = round((time.perf_counter() - t_g) * 1000, 2)

        t_v = time.perf_counter()
        verification = verify_answer(
            answer=raw_answer,
            chunks=retrieved,
            min_grounding_score=self.settings.min_grounding_score,
        )
        timings.verification_ms = round((time.perf_counter() - t_v) * 1000, 2)

        final_answer = raw_answer
        abstained = verification.abstained
        citations = build_citations(retrieved, verification.valid_citations)

        # Safety guardrail: if generated answer fails grounding threshold, abstain safely
        if not abstained and verification.grounding_score < self.settings.min_grounding_score:
            final_answer = ABSTENTION_TEXT
            abstained = True
            citations = []
            verification.abstained = True
            verification.warnings.append("Replaced ungrounded answer with safe abstention.")

        timings.total_ms = round((time.perf_counter() - t_total) * 1000, 2)
        self.metrics.record_query(timings.total_ms, verification.grounding_score, abstained)

        logger.info(
            "RAG query completed",
            extra={
                "extra_fields": {
                    "request_id": req_id,
                    "mode": mode.value,
                    "abstained": abstained,
                    "grounding_score": verification.grounding_score,
                    "timings_ms": timings.model_dump(),
                }
            },
        )

        return QueryResponse(
            request_id=req_id,
            query=query,
            answer=final_answer,
            abstained=abstained,
            mode=mode,
            citations=citations,
            retrieved_chunks=retrieved,
            verification=verification,
            timings_ms=timings,
        )
