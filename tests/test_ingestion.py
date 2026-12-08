"""Tests for document loading, structure-aware chunking, and idempotent ingestion."""

from pathlib import Path

from hybrid_rag.config import Settings
from hybrid_rag.ingestion.chunker import StructureAwareChunker
from hybrid_rag.ingestion.loader import load_bytes
from hybrid_rag.models import DocumentInput
from hybrid_rag.pipeline import HybridRAGPipeline


def test_structure_aware_chunker_preserves_sections_and_offsets() -> None:
    content = (
        "# Intro\n\n"
        "First paragraph about hybrid search and BM25.\n\n"
        "## Details\n\n"
        "Second paragraph explaining Reciprocal Rank Fusion with k=60."
    )
    chunker = StructureAwareChunker(chunk_size=120, chunk_overlap=20)
    chunks = chunker.chunk_document(DocumentInput(source="arch.md", content=content))

    assert len(chunks) >= 2
    assert chunks[0].section == "Intro"
    assert any(c.section == "Details" for c in chunks)
    assert all(c.char_end > c.char_start for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_load_bytes_json_and_unsupported_extension() -> None:
    doc = load_bytes("config.json", b'{"timeout_ms": 500, "retries": 3}')
    assert "timeout_ms" in doc.content
    assert doc.metadata["format"] == "json"

    try:
        load_bytes("malware.exe", b"binary")
        raise AssertionError("Expected ValueError for unsupported extension")
    except ValueError as exc:
        assert "Unsupported file extension" in str(exc)


def test_pipeline_deduplication_update_and_delete(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "store", vector_store_backend="qdrant_memory")
    pipeline = HybridRAGPipeline(settings=settings)

    doc = DocumentInput(source="guide.md", content="# Guide\n\nUse RRF k=60 for fusion.")
    first = pipeline.ingest_documents([doc])
    assert first.ingested_docs == 1
    assert first.skipped_unchanged_docs == 0
    assert first.total_chunks_indexed >= 1

    # Re-ingesting identical content must be skipped
    second = pipeline.ingest_documents([doc])
    assert second.ingested_docs == 0
    assert second.skipped_unchanged_docs == 1

    # Updating content replaces stale chunks cleanly
    updated = DocumentInput(source="guide.md", content="# Guide\n\nUse RRF k=45 for fusion.")
    third = pipeline.ingest_documents([updated])
    assert third.ingested_docs == 1
    assert len(pipeline.list_documents()) == 1

    doc_id = third.doc_ids[0]
    assert pipeline.delete_document(doc_id) is True
    assert pipeline.delete_document(doc_id) is False
    assert pipeline.list_documents() == []
    assert pipeline.sparse.size == 0
