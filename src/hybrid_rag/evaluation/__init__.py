"""Automated retrieval and grounding evaluation suite."""

from hybrid_rag.evaluation.metrics import (
    citation_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from hybrid_rag.evaluation.runner import EvalCase, ModeReport, evaluate_pipeline

__all__ = [
    "EvalCase",
    "ModeReport",
    "citation_precision",
    "evaluate_pipeline",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
