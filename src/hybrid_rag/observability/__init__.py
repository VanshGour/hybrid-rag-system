"""Observability utilities: structured JSON logging and in-process telemetry counters."""

from hybrid_rag.observability.logging import configure_logging, get_logger
from hybrid_rag.observability.metrics import MetricsRegistry

__all__ = ["configure_logging", "get_logger", "MetricsRegistry"]
