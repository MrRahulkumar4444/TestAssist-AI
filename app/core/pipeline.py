"""End-to-end RAG pipeline orchestrating rewriting, retrieval, abstention, generation, and telemetry."""

import threading
import time
import uuid

from app.config import Settings
from app.core.chunking import RecursiveTextSplitter
from app.core.embeddings import EmbeddingService
from app.core.generation import BaseLLMProvider, create_llm_provider
from app.core.ingestion import DocumentIngestionService
from app.core.prompt_templates import build_rag_prompt
from app.core.query_rewriting import QueryRewriter
from app.core.reranking import RankedChunk, RelevanceReranker
from app.core.retrieval import HybridRetriever
from app.core.vector_store import ChromaVectorStore
from app.schemas import (
    ChatMetrics,
    ChatRequest,
    ChatResponse,
    ChatTurn,
    RuntimeSettingsUpdate,
    SourceReference,
)
from app.utils.logger import ObservabilityStore, get_logger

logger = get_logger(__name__)


class RAGPipeline:
    """Coordinates document ingestion, hybrid retrieval, grounded generation, and memory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

        self.observability = ObservabilityStore(settings.analytics_db_path)
        self.splitter = RecursiveTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.embedding_service = EmbeddingService(
            model_name=settings.embedding_model,
            use_local_hash=settings.use_local_hash_embeddings,
            enable_cache=settings.enable_cache,
            cache_max_size=settings.cache_max_size,
        )
        self.vector_store = ChromaVectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
        )
        self.reranker = RelevanceReranker()
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
            reranker=self.reranker,
            alpha=settings.hybrid_search_alpha,
            enable_cache=settings.enable_cache,
            cache_max_size=settings.cache_max_size,
        )
        self.ingestion_service = DocumentIngestionService(
            vector_store=self.vector_store,
            embedding_service=self.embedding_service,
            splitter=self.splitter,
            documents_dir=settings.documents_dir,
            observability=self.observability,
        )
        self.query_rewriter = QueryRewriter()
        self.llm_provider: BaseLLMProvider = self._build_llm_provider()

        self._sessions_lock = threading.Lock()
        self._sessions: dict[str, list[ChatTurn]] = {}

    def _build_llm_provider(self) -> BaseLLMProvider:
        api_key = (
            self.settings.gemini_api_key.get_secret_value()
            if self.settings.has_gemini_key() and self.settings.gemini_api_key is not None
            else None
        )
        return create_llm_provider(
            provider_name=self.settings.llm_provider,
            gemini_api_key=api_key,
            gemini_model=self.settings.gemini_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )

    def update_runtime_settings(self, update: RuntimeSettingsUpdate) -> dict:
        """Apply runtime configuration updates safely without restarting."""
        if update.top_k is not None:
            self.settings.top_k = update.top_k
        if update.similarity_threshold is not None:
            self.settings.similarity_threshold = update.similarity_threshold
        if update.hybrid_search_alpha is not None:
            self.settings.hybrid_search_alpha = update.hybrid_search_alpha
            self.retriever.alpha = update.hybrid_search_alpha
        if update.enable_reranking is not None:
            self.settings.enable_reranking = update.enable_reranking
        if update.enable_query_rewriting is not None:
            self.settings.enable_query_rewriting = update.enable_query_rewriting
        if update.enable_cache is not None:
            self.settings.enable_cache = update.enable_cache
            self.embedding_service.enable_cache = update.enable_cache
            self.retriever.enable_cache = update.enable_cache
        if update.llm_provider is not None:
            self.settings.llm_provider = update.llm_provider
            self.llm_provider = self._build_llm_provider()
        if update.llm_temperature is not None:
            self.settings.llm_temperature = update.llm_temperature
            self.llm_provider = self._build_llm_provider()

        return self.settings.safe_dict()

    def clear_session(self, session_id: str) -> None:
        with self._sessions_lock:
            self._sessions.pop(session_id, None)

    def _get_session_history(self, session_id: str) -> list[ChatTurn]:
        with self._sessions_lock:
            return list(self._sessions.get(session_id, []))

    def _append_session_turns(
        self, session_id: str, user_text: str, assistant_text: str
    ) -> None:
        with self._sessions_lock:
            turns = self._sessions.setdefault(session_id, [])
            turns.append(ChatTurn(role="user", content=user_text))
            turns.append(ChatTurn(role="assistant", content=assistant_text))
            # Keep bounded window
            if len(turns) > 20:
                self._sessions[session_id] = turns[-20:]

    @staticmethod
    def _to_source_references(ranked_chunks: list[RankedChunk]) -> list[SourceReference]:
        refs: list[SourceReference] = []
        for item in ranked_chunks:
            c = item.chunk
            snippet = c.text if len(c.text) <= 450 else c.text[:447].rstrip() + "..."
            refs.append(
                SourceReference(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    doc_name=c.doc_name,
                    file_type=c.file_type,
                    page_number=c.page_number,
                    section=c.section,
                    snippet=snippet,
                    similarity_score=item.final_score,
                    semantic_score=item.semantic_score,
                    keyword_score=item.keyword_score,
                    rerank_score=item.rerank_score,
                )
            )
        return refs

    def answer_query(self, request: ChatRequest) -> ChatResponse:
        """Execute full RAG pipeline for a user query."""
        total_start = time.perf_counter()
        query_id = f"q_{uuid.uuid4().hex[:12]}"

        effective_history = (
            request.history
            if request.history
            else self._get_session_history(request.session_id)
        )
        top_k = request.top_k if request.top_k is not None else self.settings.top_k
        threshold = (
            request.similarity_threshold
            if request.similarity_threshold is not None
            else self.settings.similarity_threshold
        )
        use_reranking = (
            request.use_reranking
            if request.use_reranking is not None
            else self.settings.enable_reranking
        )
        use_rewriting = (
            request.use_query_rewriting
            if request.use_query_rewriting is not None
            else self.settings.enable_query_rewriting
        )

        rewritten_query = (
            self.query_rewriter.rewrite(request.query, effective_history)
            if use_rewriting
            else " ".join(request.query.strip().split())
        )

        retrieval_res = self.retriever.retrieve(
            rewritten_query,
            top_k=top_k,
            similarity_threshold=threshold,
            use_hybrid=request.use_hybrid,
            use_reranking=use_reranking,
        )

        ranked_chunks = retrieval_res.chunks
        sources = self._to_source_references(ranked_chunks)
        top_score = ranked_chunks[0].final_score if ranked_chunks else retrieval_res.top_raw_score

        # Hallucination control: explicit abstention if no retrieved chunks pass threshold
        if not ranked_chunks:
            kb_stats = self.vector_store.get_stats()
            if kb_stats["total_chunks"] == 0:
                abstention_reason = "The knowledge base is currently empty. Please upload technical documents first."
            else:
                abstention_reason = (
                    f"No indexed documentation met the relevance threshold ({threshold:.2f}; "
                    f"highest match was {retrieval_res.top_raw_score:.2f})."
                )

            answer = (
                "I cannot answer this question because the current knowledge base does not contain "
                "sufficient relevant documentation.\n\n"
                f"**Reason:** {abstention_reason}\n\n"
                "**Suggestions:**\n"
                "- Rephrase your question with specific Python error names, library names, or commands.\n"
                "- Upload relevant technical documentation (PDF, Markdown, TXT, or DOCX) in the **Knowledge Base** tab."
            )
            total_ms = (time.perf_counter() - total_start) * 1000.0
            self.observability.record_query(
                query_id=query_id,
                query_preview=request.query,
                rewritten_query=rewritten_query,
                processing_time_ms=total_ms,
                retrieval_time_ms=retrieval_res.retrieval_time_ms,
                generation_time_ms=0.0,
                retrieved_doc_ids=[],
                top_score=retrieval_res.top_raw_score,
                abstained=True,
                llm_mode="abstained",
                cache_hit=retrieval_res.cache_hit,
            )
            self._append_session_turns(request.session_id, request.query, answer)
            return ChatResponse(
                query_id=query_id,
                query=request.query,
                answer=answer,
                abstained=True,
                abstention_reason=abstention_reason,
                sources=[],
                metrics=ChatMetrics(
                    query_id=query_id,
                    processing_time_ms=round(total_ms, 2),
                    retrieval_time_ms=retrieval_res.retrieval_time_ms,
                    generation_time_ms=0.0,
                    cache_hit=retrieval_res.cache_hit,
                    rewritten_query=rewritten_query,
                    retrieved_count=0,
                    top_relevance_score=retrieval_res.top_raw_score,
                    llm_mode="abstained",
                ),
            )

        gen_start = time.perf_counter()
        system_instruction, user_prompt = build_rag_prompt(
            user_query=request.query,
            ranked_chunks=ranked_chunks,
            history=effective_history,
        )
        gen_res = self.llm_provider.generate(
            system_instruction=system_instruction,
            user_prompt=user_prompt,
            query=request.query,
            ranked_chunks=ranked_chunks,
        )
        gen_ms = (time.perf_counter() - gen_start) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        doc_ids = list(dict.fromkeys(c.chunk.doc_id for c in ranked_chunks))
        self.observability.record_query(
            query_id=query_id,
            query_preview=request.query,
            rewritten_query=rewritten_query,
            processing_time_ms=total_ms,
            retrieval_time_ms=retrieval_res.retrieval_time_ms,
            generation_time_ms=gen_ms,
            retrieved_doc_ids=doc_ids,
            top_score=top_score,
            abstained=False,
            llm_mode=gen_res.mode,
            cache_hit=retrieval_res.cache_hit,
            error=gen_res.error,
        )
        self._append_session_turns(request.session_id, request.query, gen_res.answer)

        return ChatResponse(
            query_id=query_id,
            query=request.query,
            answer=gen_res.answer,
            abstained=False,
            sources=sources,
            metrics=ChatMetrics(
                query_id=query_id,
                processing_time_ms=round(total_ms, 2),
                retrieval_time_ms=retrieval_res.retrieval_time_ms,
                generation_time_ms=round(gen_ms, 2),
                cache_hit=retrieval_res.cache_hit,
                rewritten_query=rewritten_query,
                retrieved_count=len(sources),
                top_relevance_score=top_score,
                llm_mode=gen_res.mode,
            ),
        )
