"""Citation integrity and answer faithfulness verification guardrails."""

import re

from hybrid_rag.generation.prompts import ABSTENTION_TEXT
from hybrid_rag.models import Citation, RetrievedChunk, VerificationResult
from hybrid_rag.retrieval.sparse import tokenize_for_bm25

_CITATION_RE = re.compile(r"\[(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ABSTENTION_MARKERS = (
    "don't have enough information",
    "do not have enough information",
    "not enough information in the provided",
    "cannot answer based on the provided",
    "insufficient information",
)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "with", "was",
    "were", "will", "can", "also", "using", "used",
}


def is_abstention(answer: str) -> bool:
    """Detect whether the model explicitly abstained due to insufficient context."""
    lowered = answer.strip().lower()
    if not lowered:
        return True
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def verify_answer(
    answer: str,
    chunks: list[RetrievedChunk],
    min_grounding_score: float = 0.20,
) -> VerificationResult:
    """Verify inline `[n]` citation indices and sentence-level lexical support."""
    if is_abstention(answer) or answer.strip() == ABSTENTION_TEXT:
        return VerificationResult(
            is_grounded=True,
            grounding_score=1.0,
            valid_citations=[],
            invalid_citations=[],
            abstained=True,
            warnings=[],
        )

    raw_indices = [int(m.group(1)) for m in _CITATION_RE.finditer(answer)]
    max_idx = len(chunks)
    valid_citations = sorted({i for i in raw_indices if 1 <= i <= max_idx})
    invalid_citations = sorted({i for i in raw_indices if i < 1 or i > max_idx})

    warnings: list[str] = []
    if invalid_citations:
        warnings.append(f"Removed or flagged out-of-range citations: {invalid_citations}")
    if not valid_citations:
        warnings.append("Answer contains no valid inline citations.")

    # Measure sentence-level support against cited (or all retrieved) chunks
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer.strip()) if s.strip()]
    if not sentences:
        return VerificationResult(
            is_grounded=False,
            grounding_score=0.0,
            valid_citations=valid_citations,
            invalid_citations=invalid_citations,
            abstained=False,
            warnings=warnings + ["Empty answer produced."],
        )

    all_chunk_tokens = [set(tokenize_for_bm25(c.chunk.text)) for c in chunks]
    sentence_scores: list[float] = []

    for sent in sentences:
        sent_cites = [
            int(m.group(1))
            for m in _CITATION_RE.finditer(sent)
            if 1 <= int(m.group(1)) <= max_idx
        ]
        target_sets = (
            [all_chunk_tokens[i - 1] for i in sent_cites] if sent_cites else all_chunk_tokens
        )
        content_tokens = [
            t for t in tokenize_for_bm25(_CITATION_RE.sub("", sent)) if t not in _STOPWORDS
        ]
        if not content_tokens:
            sentence_scores.append(1.0)
            continue
        best_support = max(
            (len(set(content_tokens) & c_set) / len(set(content_tokens)) for c_set in target_sets),
            default=0.0,
        )
        sentence_scores.append(best_support)

    grounding_score = round(sum(sentence_scores) / len(sentence_scores), 4)
    is_grounded = (
        grounding_score >= min_grounding_score
        and not invalid_citations
        and len(valid_citations) > 0
    )
    if grounding_score < min_grounding_score:
        warnings.append(
            f"Grounding score {grounding_score:.2f} below threshold {min_grounding_score:.2f}."
        )

    return VerificationResult(
        is_grounded=is_grounded,
        grounding_score=grounding_score,
        valid_citations=valid_citations,
        invalid_citations=invalid_citations,
        abstained=False,
        warnings=warnings,
    )


def build_citations(
    chunks: list[RetrievedChunk], valid_indices: list[int]
) -> list[Citation]:
    """Build structured `Citation` objects for each valid citation index in the answer."""
    citations: list[Citation] = []
    for idx in valid_indices:
        if 1 <= idx <= len(chunks):
            item = chunks[idx - 1]
            c = item.chunk
            snippet = c.text[:240] + ("..." if len(c.text) > 240 else "")
            citations.append(
                Citation(
                    citation_index=idx,
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    source=c.source,
                    section=c.section,
                    page=c.page,
                    score=round(item.score, 4),
                    snippet=snippet,
                )
            )
    return citations
