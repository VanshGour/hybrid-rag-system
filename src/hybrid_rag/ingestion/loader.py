"""Multi-format document loader with deterministic IDs and content hashing."""

import hashlib
import io
import json
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from hybrid_rag.models import DocumentInput

SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".json", ".jsonl"}


def compute_hash(text: str) -> str:
    """Compute a stable SHA-256 hex digest for deduplication."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").splitlines()]
    normalized = "\n".join(lines).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def deterministic_doc_id(source: str) -> str:
    """Derive a stable document ID from the logical source name."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _extract_pdf_text(raw_bytes: bytes) -> tuple[str, dict[str, Any]]:
    """Extract text from PDF bytes with explicit page markers for provenance."""
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"[PAGE {idx}]\n{extracted}")
    return "\n\n".join(pages), {"page_count": len(reader.pages), "format": "pdf"}


def _extract_json_text(text: str, ext: str) -> tuple[str, dict[str, Any]]:
    """Flatten JSON or JSONL payloads into readable structured text."""
    if ext == ".jsonl":
        lines = [json.loads(line) for line in text.splitlines() if line.strip()]
        formatted = "\n\n".join(json.dumps(item, ensure_ascii=False, indent=2) for item in lines)
        return formatted, {"format": "jsonl", "record_count": len(lines)}
    parsed = json.loads(text)
    return json.dumps(parsed, ensure_ascii=False, indent=2), {"format": "json"}


def load_bytes(
    filename: str,
    raw_bytes: bytes,
    metadata: dict[str, Any] | None = None,
) -> DocumentInput:
    """Parse uploaded file bytes into a normalized `DocumentInput`."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    extra_meta: dict[str, Any] = dict(metadata or {})
    if ext == ".pdf":
        content, pdf_meta = _extract_pdf_text(raw_bytes)
        extra_meta.update(pdf_meta)
    else:
        decoded = raw_bytes.decode("utf-8", errors="replace")
        if ext in {".json", ".jsonl"}:
            content, json_meta = _extract_json_text(decoded, ext)
            extra_meta.update(json_meta)
        else:
            content = decoded
            extra_meta.setdefault("format", ext.lstrip("."))

    if not content.strip():
        raise ValueError(f"Document '{filename}' contains no extractable text.")

    return DocumentInput(
        source=filename,
        content=content,
        doc_id=deterministic_doc_id(filename),
        metadata=extra_meta,
    )


def load_file(path: Path, base_dir: Path | None = None) -> DocumentInput:
    """Load a document from disk into a `DocumentInput`."""
    resolved = path.resolve()
    source = str(resolved.relative_to(base_dir.resolve())) if base_dir else resolved.name
    doc = load_bytes(source, resolved.read_bytes(), metadata={"path": str(resolved)})
    doc.doc_id = deterministic_doc_id(source)
    return doc
