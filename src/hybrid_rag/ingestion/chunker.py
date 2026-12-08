"""Structure-aware recursive text chunker preserving headings, page markers, and offsets."""

import re

from hybrid_rag.ingestion.loader import compute_hash, deterministic_doc_id
from hybrid_rag.models import Chunk, DocumentInput

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_PAGE_MARKER_RE = re.compile(r"^\[PAGE\s+(\d+)\]$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class StructureAwareChunker:
    """Splits documents by markdown sections and paragraphs while preserving overlap."""

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: DocumentInput) -> list[Chunk]:
        """Split a `DocumentInput` into provenance-rich `Chunk` objects."""
        doc_id = doc.doc_id or deterministic_doc_id(doc.source)
        segments = self._split_into_sections(doc.content)

        chunks: list[Chunk] = []
        chunk_index = 0
        for section_title, page_num, seg_text, base_offset in segments:
            windows = self._split_segment(seg_text)
            for rel_start, rel_end, piece in windows:
                cleaned = piece.strip()
                if not cleaned:
                    continue
                chunk_hash = compute_hash(cleaned)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc_id}::c{chunk_index}",
                        doc_id=doc_id,
                        source=doc.source,
                        text=cleaned,
                        section=section_title,
                        page=page_num,
                        chunk_index=chunk_index,
                        char_start=base_offset + rel_start,
                        char_end=base_offset + rel_end,
                        content_hash=chunk_hash,
                        metadata=dict(doc.metadata),
                    )
                )
                chunk_index += 1
        return chunks

    def _split_into_sections(self, text: str) -> list[tuple[str, int | None, str, int]]:
        """Group text by markdown headings and `[PAGE N]` markers."""
        lines = text.splitlines(keepends=True)
        sections: list[tuple[str, int | None, str, int]] = []

        current_section = ""
        current_page: int | None = None
        buf: list[str] = []
        buf_start = 0
        cursor = 0

        for line in lines:
            stripped = line.strip()
            page_match = _PAGE_MARKER_RE.match(stripped)
            heading_match = _HEADING_RE.match(stripped)

            if page_match:
                if buf:
                    sections.append((current_section, current_page, "".join(buf), buf_start))
                    buf = []
                current_page = int(page_match.group(1))
                buf_start = cursor + len(line)
            elif heading_match:
                if buf:
                    sections.append((current_section, current_page, "".join(buf), buf_start))
                    buf = []
                current_section = heading_match.group(2).strip()
                buf_start = cursor
                buf.append(line)
            else:
                if not buf:
                    buf_start = cursor
                buf.append(line)
            cursor += len(line)

        if buf:
            sections.append((current_section, current_page, "".join(buf), buf_start))
        return sections

    def _split_segment(self, text: str) -> list[tuple[int, int, str]]:
        """Split a section into overlapping chunks respecting paragraph/sentence boundaries."""
        if len(text) <= self.chunk_size:
            return [(0, len(text), text)]

        paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if len(para) <= self.chunk_size:
                units.append(para)
            else:
                units.extend(self._split_long_paragraph(para))

        windows: list[tuple[int, int, str]] = []
        current_parts: list[str] = []
        current_len = 0
        cursor = 0

        for unit in units:
            sep = 2 if current_parts else 0
            if current_parts and current_len + sep + len(unit) > self.chunk_size:
                joined = "\n\n".join(current_parts)
                start = max(0, text.find(current_parts[0], max(0, cursor - len(joined) - 50)))
                end = start + len(joined)
                windows.append((start, end, joined))

                # Build overlap tail from trailing units
                overlap_parts: list[str] = []
                overlap_len = 0
                for prev in reversed(current_parts):
                    if overlap_len + len(prev) <= self.chunk_overlap or not overlap_parts:
                        if overlap_len + len(prev) > self.chunk_size - len(unit):
                            break
                        overlap_parts.insert(0, prev)
                        overlap_len += len(prev) + 2
                    else:
                        break
                current_parts = overlap_parts
                sep_total = max(0, (len(current_parts) - 1) * 2)
                current_len = sum(len(p) for p in current_parts) + sep_total

            current_parts.append(unit)
            current_len += (2 if len(current_parts) > 1 else 0) + len(unit)
            cursor += len(unit)

        if current_parts:
            joined = "\n\n".join(current_parts)
            start = max(0, text.find(current_parts[0], max(0, cursor - len(joined) - 100)))
            windows.append((start, start + len(joined), joined))

        return windows

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        """Break oversized paragraphs into sentence-bounded or fixed-width pieces."""
        sentences = _SENTENCE_SPLIT_RE.split(paragraph)
        pieces: list[str] = []
        for sent in sentences:
            if len(sent) <= self.chunk_size:
                pieces.append(sent)
            else:
                step = max(1, self.chunk_size - self.chunk_overlap)
                for idx in range(0, len(sent), step):
                    pieces.append(sent[idx : idx + self.chunk_size])
        return pieces
