"""Pydantic schemas for TechAssist AI API requests, responses, and internal DTOs."""

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, Field


class SourceReference(BaseModel):
    """Citation metadata and excerpt for a retrieved document chunk."""

    chunk_id: str
    doc_id: str
    doc_name: str
    file_type: str
    page_number: int | None = None
    section: str | None = None
    snippet: str
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Semantic/hybrid relevance score (not a guarantee of answer accuracy).",
    )
    semantic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    keyword_score: float = Field(default=0.0, ge=0.0, le=1.0)
    rerank_score: float | None = Field(default=None, ge=0.0, le=1.0)


class ChatTurn(BaseModel):
    """Single message in conversation history."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Request payload for the RAG chat endpoint."""

    query: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default="default", min_length=1, max_length=100)
    history: list[ChatTurn] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    use_hybrid: bool = True
    use_reranking: bool | None = None
    use_query_rewriting: bool | None = None


class ChatMetrics(BaseModel):
    """Timing and observability metrics for a single query."""

    query_id: str
    processing_time_ms: float
    retrieval_time_ms: float
    generation_time_ms: float
    cache_hit: bool = False
    rewritten_query: str
    retrieved_count: int
    top_relevance_score: float
    llm_mode: Literal["gemini", "fallback_extractive", "abstained"]


class ChatResponse(BaseModel):
    """Structured response returned by the RAG pipeline."""

    query_id: str
    query: str
    answer: str
    abstained: bool = False
    abstention_reason: str | None = None
    sources: list[SourceReference] = Field(default_factory=list)
    metrics: ChatMetrics
    confidence_note: str = (
        "Relevance scores measure semantic/keyword similarity to indexed documentation, "
        "not guaranteed answer accuracy."
    )


class DocumentInfo(BaseModel):
    """Metadata describing an indexed document in the knowledge base."""

    doc_id: str
    doc_name: str
    file_type: str
    chunk_count: int
    file_hash: str
    ingested_at: str


class IngestResponse(BaseModel):
    """Result of ingesting a document."""

    status: Literal["ingested", "skipped_duplicate", "error"]
    doc_id: str | None = None
    doc_name: str
    file_type: str | None = None
    chunk_count: int = 0
    message: str


class DocumentListResponse(BaseModel):
    """Knowledge base inventory and vector store status."""

    total_documents: int
    total_chunks: int
    vector_db_status: str
    collection_name: str
    embedding_model: str
    documents: list[DocumentInfo]


class DeleteDocumentResponse(BaseModel):
    """Result of deleting a document from the knowledge base."""

    deleted: bool
    doc_identifier: str
    chunks_removed: int
    message: str


class FeedbackRequest(BaseModel):
    """User feedback on a generated response."""

    query_id: str = Field(..., min_length=1)
    rating: Literal["helpful", "not_helpful"]
    comment: str | None = Field(default=None, max_length=500)


class FeedbackResponse(BaseModel):
    """Confirmation of stored feedback."""

    status: str
    query_id: str
    rating: str


class IngestionActivityItem(BaseModel):
    """Recorded ingestion/deletion event."""

    timestamp: str
    filename: str
    file_type: str
    status: str
    chunk_count: int
    message: str


class QueryLogItem(BaseModel):
    """Recorded query observability log."""

    query_id: str
    timestamp: str
    query_preview: str
    rewritten_query: str
    processing_time_ms: float
    retrieval_time_ms: float
    generation_time_ms: float
    retrieved_doc_ids: list[str]
    top_score: float
    abstained: bool
    llm_mode: str
    cache_hit: bool
    error: str | None = None


class AnalyticsSummary(BaseModel):
    """Aggregated telemetry, feedback, and cache statistics."""

    total_queries: int
    abstained_queries: int
    avg_processing_time_ms: float
    avg_retrieval_time_ms: float
    avg_generation_time_ms: float
    cache_hit_rate: float
    helpful_count: int
    not_helpful_count: int
    recent_queries: list[QueryLogItem]
    recent_ingestion_activity: list[IngestionActivityItem]
    embedding_cache_stats: dict[str, Any]
    retrieval_cache_stats: dict[str, Any]


class RuntimeSettingsUpdate(BaseModel):
    """Configurable runtime retrieval/generation settings."""

    top_k: int | None = Field(default=None, ge=1, le=20)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    hybrid_search_alpha: float | None = Field(default=None, ge=0.0, le=1.0)
    enable_reranking: bool | None = None
    enable_query_rewriting: bool | None = None
    enable_cache: bool | None = None
    llm_provider: Literal["gemini", "fallback"] | None = None
    llm_temperature: float | None = Field(default=None, ge=0.0, le=1.0)


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    app_name: str
    version: str
    timestamp: datetime
    vector_db_status: str
    total_documents: int
    total_chunks: int
    llm_provider: str
    gemini_configured: bool
