"""FastAPI integration tests covering ingestion, querying, guardrails, and metrics."""

from pathlib import Path

from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.config import Settings


def test_api_end_to_end_lifecycle(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "api_store", vector_store_backend="qdrant_memory")
    app = create_app(settings)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert "X-Request-ID" in health.headers

        ui = client.get("/")
        assert ui.status_code == 200
        assert "VeriRAG" in ui.text

        fav = client.get("/favicon.ico")
        assert fav.status_code == 200

        ingest = client.post(
            "/ingest",
            json={
                "documents": [
                    {
                        "source": "policy.md",
                        "content": (
                            "# Key Policy\n\nRotate production API keys every 90 days "
                            "via POST /admin/tokens/revoke."
                        ),
                    }
                ]
            },
        )
        assert ingest.status_code == 200
        assert ingest.json()["ingested_docs"] == 1
        doc_id = ingest.json()["doc_ids"][0]

        query_ok = client.post(
            "/query",
            json={"query": "How often should production API keys be rotated?", "mode": "hybrid"},
        )
        assert query_ok.status_code == 200
        q_data = query_ok.json()
        assert q_data["abstained"] is False
        assert "90" in q_data["answer"]
        assert len(q_data["citations"]) >= 1
        assert q_data["verification"]["is_grounded"] is True

        query_abstain = client.post(
            "/query",
            json={"query": "What is the recipe for chocolate lava cake?", "mode": "hybrid"},
        )
        assert query_abstain.status_code == 200
        assert query_abstain.json()["abstained"] is True

        # File upload endpoint
        upload = client.post(
            "/ingest/files",
            files={
                "files": (
                    "notes.txt",
                    b"Helm rollback uses helm rollback hybrid-rag --wait.",
                    "text/plain",
                )
            },
        )
        assert upload.status_code == 200
        assert upload.json()["ingested_docs"] == 1

        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert metrics.json()["total_queries"] == 2

        deleted = client.delete(f"/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
