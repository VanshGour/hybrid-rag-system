"""Grounded RAG prompt templates enforcing inline citations and safe abstention."""

from hybrid_rag.models import RetrievedChunk

ABSTENTION_TEXT = (
    "I don't have enough information in the provided documents to answer that reliably."
)

SYSTEM_PROMPT = """You are a precise technical assistant in a strict RAG pipeline.

Rules you MUST follow:
1. Answer ONLY using facts explicitly stated in the numbered context passages below.
2. Cite supporting passages inline like [1] or [1][2] right after the claim they support.
3. Never invent citations, numbers, APIs, or facts not present in the context.
4. If the context does not contain sufficient information to answer the question, respond ONLY with:
"I don't have enough information in the provided documents to answer that reliably."
5. Keep the answer concise, direct, and technically accurate."""


def format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered provenance blocks for the LLM."""
    blocks: list[str] = []
    for idx, item in enumerate(chunks, start=1):
        c = item.chunk
        loc = f"source={c.source}"
        if c.section:
            loc += f" | section={c.section}"
        if c.page is not None:
            loc += f" | page={c.page}"
        blocks.append(f"[{idx}] ({loc})\n{c.text}")
    return "\n\n---\n\n".join(blocks)


def build_grounded_messages(query: str, chunks: list[RetrievedChunk]) -> list[dict[str, str]]:
    """Construct chat messages for grounded answer generation."""
    context_text = format_context_blocks(chunks)
    user_prompt = (
        f"Context Passages:\n{context_text}\n\n"
        f"Question: {query}\n\n"
        "Answer (with inline [n] citations):"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
