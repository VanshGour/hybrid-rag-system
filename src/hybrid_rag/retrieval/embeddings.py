"""Pluggable embedding backends: local deterministic hash, SentenceTransformers, and OpenAI."""

import hashlib
import re
from abc import ABC, abstractmethod

import httpx
import numpy as np

from hybrid_rag.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9_.\-/]+")


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


class BaseEmbedder(ABC):
    """Abstract interface for text embedding providers."""

    dim: int

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return an `(N, dim)` L2-normalized float32 matrix."""

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into a `(dim,)` float32 vector."""
        return self.embed_texts([query])[0]


class LocalHashEmbedder(BaseEmbedder):
    """Fast, offline deterministic feature-hashing embedder (unigrams + char trigrams)."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text.lower())
            features: list[tuple[str, float]] = [(tok, 1.0) for tok in tokens]
            # Add word bigrams and character trigrams to capture subword similarity
            for i in range(len(tokens) - 1):
                features.append((f"{tokens[i]}|{tokens[i + 1]}", 1.25))
            for tok in tokens:
                if len(tok) >= 4:
                    for j in range(len(tok) - 2):
                        features.append((f"#{tok[j:j + 3]}", 0.35))

            for feat, weight in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self.dim
                sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
                mat[row_idx, bucket] += sign * weight
        return _l2_normalize(mat)


class SentenceTransformerEmbedder(BaseEmbedder):
    """Dense embedding backend powered by `sentence-transformers`."""

    def __init__(self, model_name: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. Install with `pip install -e .[ml]`."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)


class OpenAIEmbedder(BaseEmbedder):
    """Remote embedding backend using an OpenAI-compatible `/embeddings` endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        dim: int = 1536,
        timeout: float = 30.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when embedding_provider='openai'")
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.dim = dim
        self.timeout = timeout

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {"model": self.model, "input": texts}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        arr = np.asarray([item["embedding"] for item in ordered], dtype=np.float32)
        self.dim = int(arr.shape[1])
        return _l2_normalize(arr)


def build_embedder(settings: Settings) -> BaseEmbedder:
    """Instantiate the configured embedding provider."""
    if settings.embedding_provider == "sentence_transformers":
        return SentenceTransformerEmbedder(settings.embedding_model)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(
            api_key=settings.openai_api_key,
            model=settings.embedding_model,
            base_url=settings.openai_base_url,
            dim=settings.embedding_dim,
        )
    return LocalHashEmbedder(dim=settings.embedding_dim)
