# Production Deployment Checklist

## Pre-Release Verification
Before promoting a release to production, verify that all `pytest` unit tests pass, the automated RAG evaluation suite reports `Recall@5 >= 0.85`, and `Abstention Accuracy >= 0.80`.

## Rollback Procedure
If p95 query latency regresses above 1,200ms or error rate exceeds 1% over 5 minutes, trigger an immediate Helm rollback with `helm rollback hybrid-rag --wait`.

## Observability Requirements
Every API request must propagate `X-Request-ID` across retrieval, reranking, and LLM calls, and emit structured JSON logs containing per-stage timings.
