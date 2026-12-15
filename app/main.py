"""FastAPI application entrypoint for TechAssist AI."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.analytics import router as analytics_router
from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.config import Settings, get_settings
from app.core.pipeline import RAGPipeline
from app.schemas import HealthResponse
from app.utils.logger import get_logger

logger = get_logger(__name__)


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting %s v%s", settings.app_name, __version__)
        pipeline = RAGPipeline(settings)
        app.state.pipeline = pipeline
        # Auto-ingest any unindexed documents present in data/documents on startup
        ingest_results = pipeline.ingestion_service.ingest_directory()
        new_count = sum(1 for r in ingest_results if r.status == "ingested")
        if new_count:
            logger.info("Startup indexed %d new document(s).", new_count)
        yield
        pipeline.observability.close()
        logger.info("Shutting down %s.", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        description="Domain-Specific RAG Assistant for Technical Support",
        version=__version__,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(chat_router)
    app.include_router(documents_router)
    app.include_router(analytics_router)

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        pipeline: RAGPipeline = app.state.pipeline
        stats = pipeline.vector_store.get_stats()
        return HealthResponse(
            status="ok",
            app_name=settings.app_name,
            version=__version__,
            timestamp=datetime.now(timezone.utc),
            vector_db_status=stats["vector_db_status"],
            total_documents=stats["total_documents"],
            total_chunks=stats["total_chunks"],
            llm_provider=settings.llm_provider,
            gemini_configured=settings.has_gemini_key(),
        )

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "app.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=False,
    )
