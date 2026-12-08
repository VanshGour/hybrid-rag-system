"""FastAPI application exposing Hybrid RAG ingestion, query, evaluation, and telemetry endpoints."""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse

from hybrid_rag.config import Settings, get_settings
from hybrid_rag.evaluation.runner import EvalCase, evaluate_pipeline, load_eval_cases
from hybrid_rag.ingestion.loader import load_bytes, load_file
from hybrid_rag.models import (
    DocumentRecord,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from hybrid_rag.observability.logging import configure_logging
from hybrid_rag.pipeline import HybridRAGPipeline

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        pipeline = HybridRAGPipeline(settings=cfg)
        application.state.pipeline = pipeline
        yield

    application = FastAPI(
        title="Production Hybrid RAG System",
        version="0.1.0",
        description=(
            "Hybrid BM25 + Dense Qdrant Retrieval, RRF Fusion, "
            "Reranking, Citation Verification & Evals"
        ),
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def request_id_middleware(request: Request, call_next: Any) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = req_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response

    def _get_pipeline(request: Request) -> HybridRAGPipeline:
        pipeline = getattr(request.app.state, "pipeline", None)
        if pipeline is None:
            pipeline = HybridRAGPipeline(settings=cfg)
            request.app.state.pipeline = pipeline
        return pipeline

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def ui() -> HTMLResponse:
        if STATIC_INDEX.exists():
            return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>VeriRAG API</h1><p>Visit <a href='/docs'>/docs</a>.</p>")

    @application.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
            '<rect width="32" height="32" rx="8" fill="#2563eb"/>'
            '<path d="M9 10l7 13 7-13" fill="none" stroke="#fff" stroke-width="3" '
            'stroke-linecap="round" stroke-linejoin="round"/></svg>'
        )
        return Response(content=svg, media_type="image/svg+xml")

    @application.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        pipeline = _get_pipeline(request)
        return {
            "status": "ok",
            "embedding_provider": cfg.embedding_provider,
            "vector_store": cfg.vector_store_backend,
            "llm_provider": cfg.llm_provider,
            "reranker_provider": cfg.reranker_provider,
            "indexed_documents": len(pipeline.list_documents()),
            "indexed_chunks": pipeline.sparse.size,
        }

    @application.post("/ingest", response_model=IngestResponse)
    async def ingest_json(payload: IngestRequest, request: Request) -> IngestResponse:
        pipeline = _get_pipeline(request)
        return pipeline.ingest_documents(payload.documents)

    @application.post("/ingest/files", response_model=IngestResponse)
    async def ingest_files(
        request: Request,
        files: Annotated[list[UploadFile], File(...)],
    ) -> IngestResponse:
        pipeline = _get_pipeline(request)
        docs = []
        for f in files:
            raw = await f.read()
            try:
                docs.append(load_bytes(f.filename or "uploaded.txt", raw))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return pipeline.ingest_documents(docs)

    @application.post("/ingest/sample", response_model=IngestResponse)
    async def ingest_sample_corpus(request: Request) -> IngestResponse:
        """Load the bundled technical sample corpus into the active index."""
        pipeline = _get_pipeline(request)
        sample_dir = Path("data/sample_docs")
        if not sample_dir.exists():
            raise HTTPException(status_code=404, detail="Sample corpus directory not found.")
        docs = [
            load_file(p, base_dir=sample_dir)
            for p in sorted(sample_dir.rglob("*"))
            if p.is_file()
        ]
        return pipeline.ingest_documents(docs)

    @application.get("/documents", response_model=list[DocumentRecord])
    async def list_documents(request: Request) -> list[DocumentRecord]:
        return _get_pipeline(request).list_documents()

    @application.delete("/documents/{doc_id}")
    async def delete_document(doc_id: str, request: Request) -> dict[str, Any]:
        deleted = _get_pipeline(request).delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        return {"deleted": True, "doc_id": doc_id}

    @application.post("/query", response_model=QueryResponse)
    async def query_rag(payload: QueryRequest, request: Request) -> QueryResponse:
        pipeline = _get_pipeline(request)
        return await pipeline.query(
            query=payload.query,
            top_k=payload.top_k,
            mode=payload.mode,
            use_reranker=payload.use_reranker,
            filters=payload.filters,
            request_id=getattr(request.state, "request_id", None),
        )

    @application.post("/evaluate")
    async def run_evaluation(
        request: Request,
        cases: list[EvalCase] | None = None,
    ) -> dict[str, Any]:
        pipeline = _get_pipeline(request)
        eval_cases = cases
        if eval_cases is None:
            eval_path = Path("data/eval/golden_qa.jsonl")
            if not eval_path.exists():
                raise HTTPException(
                    status_code=404, detail="No eval cases provided or found on disk."
                )
            eval_cases = load_eval_cases(eval_path)
        reports = await evaluate_pipeline(pipeline=pipeline, cases=eval_cases)
        return {"reports": [r.model_dump() for r in reports]}

    @application.get("/metrics")
    async def get_metrics(request: Request) -> dict[str, Any]:
        return _get_pipeline(request).metrics.snapshot()

    return application


app = create_app()
