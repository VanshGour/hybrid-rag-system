"""Async LLM adapters: OpenAI-compatible API, Ollama, and deterministic extractive fallback."""

import re
from abc import ABC, abstractmethod

import httpx

from hybrid_rag.config import Settings
from hybrid_rag.generation.prompts import ABSTENTION_TEXT, build_grounded_messages
from hybrid_rag.models import RetrievedChunk
from hybrid_rag.retrieval.sparse import tokenize_for_bm25

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOPWORDS = {
    "a", "about", "an", "and", "are", "as", "at", "be", "been", "by", "can",
    "could", "do", "does", "for", "from", "had", "has", "have", "how", "i",
    "if", "in", "into", "is", "it", "me", "must", "my", "of", "on", "or",
    "should", "that", "the", "then", "there", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "why", "will",
    "with", "would", "you", "your",
}


class BaseLLM(ABC):
    """Abstract interface for RAG answer synthesis."""

    @abstractmethod
    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """Generate a grounded answer from retrieved chunks."""


class ExtractiveGroundedLLM(BaseLLM):
    """Deterministic zero-API synthesizer that selects and cites top relevant sentences."""

    def __init__(self, min_query_overlap: float = 0.20, max_sentences: int = 3) -> None:
        self.min_query_overlap = min_query_overlap
        self.max_sentences = max_sentences

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ABSTENTION_TEXT

        q_tokens = [t for t in tokenize_for_bm25(query) if t not in _STOPWORDS]
        q_set = set(q_tokens) or set(tokenize_for_bm25(query))
        if not q_set:
            return ABSTENTION_TEXT

        scored_sentences: list[tuple[float, int, str]] = []
        seen_norm: set[str] = set()

        for idx, item in enumerate(chunks, start=1):
            raw_sentences = _SENTENCE_RE.split(item.chunk.text)
            for sent in raw_sentences:
                cleaned = sent.strip().lstrip("-*# ").strip()
                if len(cleaned) < 20:
                    continue
                norm = cleaned.lower()
                if norm in seen_norm:
                    continue
                seen_norm.add(norm)

                s_tokens = set(tokenize_for_bm25(cleaned))
                overlap = len(q_set & s_tokens) / len(q_set)
                # Slightly favor higher-ranked chunks when overlap ties
                rank_bonus = 0.05 / idx
                if overlap >= self.min_query_overlap:
                    scored_sentences.append((overlap + rank_bonus, idx, cleaned))

        if not scored_sentences:
            return ABSTENTION_TEXT

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        chosen = scored_sentences[: self.max_sentences]
        parts = []
        for _, cite_idx, sent in chosen:
            if not sent.endswith((".", "!", "?")):
                parts.append(f"{sent.rstrip('.')} [{cite_idx}].")
            else:
                parts.append(f"{sent[:-1]} [{cite_idx}]{sent[-1]}")
        return " ".join(parts)


class OpenAICompatibleLLM(BaseLLM):
    """Async client for OpenAI or OpenAI-compatible `/chat/completions` APIs."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.1,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when llm_provider='openai'")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ABSTENTION_TEXT
        messages = build_grounded_messages(query, chunks)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"].strip()


class OllamaLLM(BaseLLM):
    """Async client for local Ollama `/api/chat` inference."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    async def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ABSTENTION_TEXT
        messages = build_grounded_messages(query, chunks)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["message"]["content"].strip()


def build_llm(settings: Settings) -> BaseLLM:
    """Instantiate the configured LLM generation backend."""
    if settings.llm_provider == "openai":
        return OpenAICompatibleLLM(
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            base_url=settings.openai_base_url,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    if settings.llm_provider == "ollama":
        return OllamaLLM(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )
    return ExtractiveGroundedLLM()
