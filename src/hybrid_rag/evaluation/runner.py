"""Ablation evaluation runner comparing Sparse, Dense, Hybrid, and Hybrid+Rerank."""

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hybrid_rag.config import Settings
from hybrid_rag.evaluation.metrics import (
    citation_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from hybrid_rag.ingestion.loader import load_file
from hybrid_rag.models import RetrievalMode
from hybrid_rag.pipeline import HybridRAGPipeline


class EvalCase(BaseModel):
    """Single golden test case for RAG retrieval & grounding evaluation."""

    id: str
    query: str
    relevant_sources: list[str] = Field(default_factory=list)
    expected_keywords: list[str] = Field(default_factory=list)
    should_abstain: bool = False


class ModeReport(BaseModel):
    """Aggregated benchmark metrics for a single retrieval configuration."""

    label: str
    mode: RetrievalMode
    use_reranker: bool
    num_cases: int
    recall_at_5: float
    precision_at_5: float
    mrr: float
    ndcg_at_5: float
    citation_precision: float
    keyword_hit_rate: float
    abstention_accuracy: float
    mean_grounding_score: float
    mean_latency_ms: float


def load_eval_cases(path: Path) -> list[EvalCase]:
    """Load golden evaluation cases from a JSONL file."""
    cases: list[EvalCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(EvalCase.model_validate_json(line))
    return cases


async def evaluate_configuration(
    pipeline: HybridRAGPipeline,
    cases: list[EvalCase],
    label: str,
    mode: RetrievalMode,
    use_reranker: bool,
    top_k: int = 5,
) -> ModeReport:
    """Run all evaluation cases under a specific retrieval/reranking configuration."""
    recalls, precisions, rrs, ndcgs = [], [], [], []
    cite_precs, kw_hits, abstain_ok, groundings, latencies = [], [], [], [], []

    for case in cases:
        resp = await pipeline.query(
            query=case.query,
            top_k=top_k,
            mode=mode,
            use_reranker=use_reranker,
        )
        latencies.append(resp.timings_ms.total_ms)
        groundings.append(resp.verification.grounding_score)
        abstain_ok.append(1.0 if resp.abstained == case.should_abstain else 0.0)

        if not case.should_abstain:
            rel_set = set(case.relevant_sources)
            retrieved_sources = [rc.chunk.source for rc in resp.retrieved_chunks]
            recalls.append(recall_at_k(retrieved_sources, rel_set, top_k))
            precisions.append(precision_at_k(retrieved_sources, rel_set, top_k))
            rrs.append(reciprocal_rank(retrieved_sources, rel_set))
            ndcgs.append(ndcg_at_k(retrieved_sources, rel_set, top_k))

            cited_sources = [c.source for c in resp.citations]
            cite_precs.append(
                citation_precision(cited_sources, rel_set) if cited_sources else 0.0
            )

            if case.expected_keywords:
                ans_lower = resp.answer.lower()
                matched = sum(1 for kw in case.expected_keywords if kw.lower() in ans_lower)
                kw_hits.append(matched / len(case.expected_keywords))

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return ModeReport(
        label=label,
        mode=mode,
        use_reranker=use_reranker,
        num_cases=len(cases),
        recall_at_5=_avg(recalls),
        precision_at_5=_avg(precisions),
        mrr=_avg(rrs),
        ndcg_at_5=_avg(ndcgs),
        citation_precision=_avg(cite_precs),
        keyword_hit_rate=_avg(kw_hits),
        abstention_accuracy=_avg(abstain_ok),
        mean_grounding_score=_avg(groundings),
        mean_latency_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    )


async def evaluate_pipeline(
    pipeline: HybridRAGPipeline,
    cases: list[EvalCase],
    top_k: int = 5,
) -> list[ModeReport]:
    """Run standard ablation suite across Sparse, Dense, Hybrid, and Hybrid+Rerank."""
    configs: list[tuple[str, RetrievalMode, bool]] = [
        ("BM25 Sparse Only", RetrievalMode.SPARSE, False),
        ("Dense Only", RetrievalMode.DENSE, False),
        ("Hybrid (RRF)", RetrievalMode.HYBRID, False),
        ("Hybrid (RRF + Rerank)", RetrievalMode.HYBRID, True),
    ]
    reports: list[ModeReport] = []
    for label, mode, use_reranker in configs:
        reports.append(
            await evaluate_configuration(
                pipeline=pipeline,
                cases=cases,
                label=label,
                mode=mode,
                use_reranker=use_reranker,
                top_k=top_k,
            )
        )
    return reports


def format_markdown_table(reports: list[ModeReport]) -> str:
    """Format ablation benchmark reports as a GitHub-flavored markdown table."""
    lines = [
        "| Pipeline | Recall@5 | Precision@5 | MRR | NDCG@5 | Cite Prec "
        "| KW Hit | Abstain Acc | Mean ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(
            f"| {r.label} | {r.recall_at_5:.3f} | {r.precision_at_5:.3f} | {r.mrr:.3f} | "
            f"{r.ndcg_at_5:.3f} | {r.citation_precision:.3f} | {r.keyword_hit_rate:.3f} | "
            f"{r.abstention_accuracy:.3f} | {r.mean_latency_ms:.1f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for running the Hybrid RAG ablation benchmark."""
    parser = argparse.ArgumentParser(description="Run Hybrid RAG ablation benchmark.")
    parser.add_argument("--docs-dir", type=Path, default=Path("data/sample_docs"))
    parser.add_argument("--eval-file", type=Path, default=Path("data/eval/golden_qa.jsonl"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    settings = Settings(data_dir=Path("data/eval_store"))
    pipeline = HybridRAGPipeline(settings=settings)

    docs = [
        load_file(p, base_dir=args.docs_dir)
        for p in sorted(args.docs_dir.rglob("*"))
        if p.is_file()
    ]
    pipeline.ingest_documents(docs)
    cases = load_eval_cases(args.eval_file)

    reports = asyncio.run(evaluate_pipeline(pipeline, cases))
    print("\n=== Hybrid RAG Ablation Benchmark ===")
    print(format_markdown_table(reports))

    if args.output_json:
        payload: dict[str, Any] = {"reports": [r.model_dump() for r in reports]}
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
