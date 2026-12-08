"""Thread-safe in-memory metrics registry for latency percentiles and query counters."""

from collections import deque
from threading import Lock
from typing import Any

import numpy as np


class MetricsRegistry:
    """Tracks query counts, abstention rates, grounding scores, and latency percentiles."""

    def __init__(self, max_samples: int = 1000) -> None:
        self._lock = Lock()
        self._latencies_ms: deque[float] = deque(maxlen=max_samples)
        self._grounding_scores: deque[float] = deque(maxlen=max_samples)
        self.total_queries = 0
        self.abstained_queries = 0
        self.total_ingested_docs = 0
        self.total_ingested_chunks = 0
        self.errors = 0

    def record_query(self, total_ms: float, grounding_score: float, abstained: bool) -> None:
        """Record telemetry from a completed RAG query."""
        with self._lock:
            self.total_queries += 1
            if abstained:
                self.abstained_queries += 1
            self._latencies_ms.append(total_ms)
            self._grounding_scores.append(grounding_score)

    def record_ingest(self, docs: int, chunks: int) -> None:
        """Record ingestion throughput counters."""
        with self._lock:
            self.total_ingested_docs += docs
            self.total_ingested_chunks += chunks

    def record_error(self) -> None:
        """Increment error counter."""
        with self._lock:
            self.errors += 1

    def snapshot(self) -> dict[str, Any]:
        """Return aggregated metrics including p50/p95 query latencies."""
        with self._lock:
            lat = list(self._latencies_ms)
            gs = list(self._grounding_scores)
            return {
                "total_queries": self.total_queries,
                "abstained_queries": self.abstained_queries,
                "abstention_rate": round(
                    self.abstained_queries / self.total_queries, 4
                )
                if self.total_queries
                else 0.0,
                "total_ingested_docs": self.total_ingested_docs,
                "total_ingested_chunks": self.total_ingested_chunks,
                "errors": self.errors,
                "latency_ms": {
                    "p50": round(float(np.percentile(lat, 50)), 2) if lat else 0.0,
                    "p95": round(float(np.percentile(lat, 95)), 2) if lat else 0.0,
                    "mean": round(float(np.mean(lat)), 2) if lat else 0.0,
                },
                "mean_grounding_score": round(float(np.mean(gs)), 4) if gs else 0.0,
            }
