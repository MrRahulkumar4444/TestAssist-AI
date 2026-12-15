"""End-to-end tests for RAG pipeline, abstention, fallback, evaluation, and FastAPI API."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.core.generation import GeminiLLMProvider, GroundedFallbackProvider
from app.core.pipeline import RAGPipeline
from app.evaluation.retrieval_metrics import (
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from app.main import create_app
from app.schemas import ChatRequest


def test_rag_pipeline_citations_and_out_of_context_abstention(
    test_settings: Settings, sample_pdf_bytes: bytes
) -> None:
    pipeline = RAGPipeline(test_settings)
    pipeline.ingestion_service.ingest_bytes("debug_guide.pdf", sample_pdf_bytes)
    pipeline.ingestion_service.ingest_bytes(
        "decorators.md",
        b"# Decorators\nUse `@functools.wraps(func)` inside Python decorators to preserve `__name__`.\n",
    )

    # In-domain query returns grounded response with citations
    in_resp = pipeline.answer_query(
        ChatRequest(
            query="How do I use breakpoint and pdb in Python?",
            session_id="s1",
            similarity_threshold=0.20,
        )
    )
    assert in_resp.abstained is False
    assert in_resp.metrics.llm_mode == "fallback_extractive"
    assert len(in_resp.sources) >= 1
    assert in_resp.sources[0].doc_name == "debug_guide.pdf"
    assert in_resp.sources[0].page_number == 1
    assert "debug_guide.pdf" in in_resp.answer

    # Out-of-context query triggers explicit abstention
    out_resp = pipeline.answer_query(
        ChatRequest(
            query="What is the boiling point of liquid nitrogen on Mars?",
            session_id="s1",
            similarity_threshold=0.50,
        )
    )
    assert out_resp.abstained is True
    assert out_resp.metrics.llm_mode == "abstained"
    assert out_resp.sources == []
    assert "does not contain sufficient" in out_resp.answer.lower()
    pipeline.observability.close()


def test_gemini_error_triggers_safe_fallback_without_leaking_key(
    test_settings: Settings, sample_pdf_bytes: bytes
) -> None:
    fake_secret = "AIzaFakeSecretKey1234567890"
    provider = GeminiLLMProvider(
        api_key=fake_secret,
        model_name="gemini-2.5-flash",
        fallback_provider=GroundedFallbackProvider(),
    )
    # Force _get_client to raise an error containing the secret key
    def _broken_client():
        raise RuntimeError(f"Auth failed with key {fake_secret}")

    provider._get_client = _broken_client  # type: ignore[method-assign]

    pipeline = RAGPipeline(test_settings)
    pipeline.ingestion_service.ingest_bytes("debug_guide.pdf", sample_pdf_bytes)
    pipeline.llm_provider = provider

    resp = pipeline.answer_query(
        ChatRequest(
            query="How do I use breakpoint() and pdb commands?",
            similarity_threshold=0.15,
        )
    )
    assert resp.abstained is False
    assert resp.metrics.llm_mode == "fallback_extractive"
    assert fake_secret not in resp.answer
    summary = pipeline.observability.get_summary()
    assert fake_secret not in str(summary)
    pipeline.observability.close()


def test_fastapi_endpoints_end_to_end(
    test_settings: Settings, sample_docx_bytes: bytes
) -> None:
    app = create_app(custom_settings=test_settings)
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        upload = client.post(
            "/api/documents/upload",
            files=[
                (
                    "files",
                    (
                        "fastapi_guide.docx",
                        sample_docx_bytes,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                )
            ],
        )
        assert upload.status_code == 200
        assert upload.json()[0]["status"] == "ingested"

        docs = client.get("/api/documents")
        assert docs.status_code == 200
        assert docs.json()["total_documents"] == 1

        chat = client.post(
            "/api/chat",
            json={
                "query": "How do I start FastAPI with uvicorn and configure CORSMiddleware?",
                "similarity_threshold": 0.20,
            },
        )
        assert chat.status_code == 200
        body = chat.json()
        assert body["abstained"] is False
        assert body["sources"][0]["doc_name"] == "fastapi_guide.docx"

        fb = client.post(
            "/api/analytics/feedback",
            json={"query_id": body["query_id"], "rating": "helpful"},
        )
        assert fb.status_code == 200

        analytics = client.get("/api/analytics")
        assert analytics.status_code == 200
        assert analytics.json()["total_queries"] == 1
        assert analytics.json()["helpful_count"] == 1


def test_retrieval_metric_functions() -> None:
    retrieved = ["a.md", "b.md", "c.md", "b.md"]
    relevant = ["b.md", "d.md"]
    assert compute_precision_at_k(retrieved, relevant, k=3) == round(1 / 3, 4)
    assert compute_recall_at_k(retrieved, relevant, k=3) == 0.5
    assert compute_reciprocal_rank(retrieved, relevant) == 0.5
