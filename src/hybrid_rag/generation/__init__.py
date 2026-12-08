"""Grounded generation, LLM provider adapters, and citation verification guardrails."""

from hybrid_rag.generation.llm import BaseLLM, ExtractiveGroundedLLM, build_llm
from hybrid_rag.generation.prompts import ABSTENTION_TEXT, build_grounded_messages
from hybrid_rag.generation.verifier import build_citations, verify_answer

__all__ = [
    "ABSTENTION_TEXT",
    "BaseLLM",
    "ExtractiveGroundedLLM",
    "build_citations",
    "build_grounded_messages",
    "build_llm",
    "verify_answer",
]
