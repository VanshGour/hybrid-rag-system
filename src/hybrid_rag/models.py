"""Core Pydantic schemas shared across ingestion, retrieval, generation, and API layers."""

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(UTC).isoformat()


class RetrievalMode(StrEnum):
    """Supported retrieval strategies for querying and ablation benchmarks."""

    HYBRID = "hybrid"
    DENSE = "dense"
    SPARSE = "sparse"


class DocumentInput(BaseModel):
    """Raw document submitted for ingestion."""

    source: str = Field(..., min_length=1, description="Logical source path or identifier")
    content: str = Field(..., min_length=1, description="Full plain/markdown text content")
    doc_id: str | None = Field(default=None, description="Optional deterministic document ID")
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """Indexed document chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    section: str = ""
    page: int | None = None
    chunk_index: int
    char_start: int
    char_end: int
    content_hash: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Stored document manifest entry for idempotent deduplication and deletion."""

    doc_id: str
    source: str
    content_hash: str
    chunk_ids: list[str]
    chunk_count: int
    ingested_at: str = Field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Chunk annotated with retrieval/fusion/rerank scores."""

    chunk: Chunk
    score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    dense_rank: int | None = None
    sparse_rank: int | None = None


class Citation(BaseModel):
    """Verified citation mapped to an indexed source chunk."""

    citation_index: int
    chunk_id: str
    doc_id: str
    source: str
    section: str = ""
    page: int | None = None
    score: float
    snippet: str


class StageTimingsMs(BaseModel):
    """Per-stage latency breakdown in milliseconds."""

    sparse_ms: float = 0.0
    dense_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0


class VerificationResult(BaseModel):
    """Output of the citation & faithfulness verification guardrail."""

    is_grounded: bool
    grounding_score: float
    valid_citations: list[int]
    invalid_citations: list[int]
    abstained: bool = False
    warnings: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    """API request payload for RAG queries."""

    query: str = Field(..., min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = RetrievalMode.HYBRID
    use_reranker: bool = True
    filters: dict[str, Any] | None = None


class QueryResponse(BaseModel):
    """API response payload with answer, verified citations, and observability telemetry."""

    request_id: str
    query: str
    answer: str
    abstained: bool
    mode: RetrievalMode
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    verification: VerificationResult
    timings_ms: StageTimingsMs


class IngestRequest(BaseModel):
    """Batch ingestion request for raw text/markdown documents."""

    documents: list[DocumentInput] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    """Summary of an ingestion operation."""

    ingested_docs: int
    skipped_unchanged_docs: int
    total_chunks_indexed: int
    doc_ids: list[str]
    ingest_ms: float
