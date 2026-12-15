"""Tests for semantic/hybrid retrieval, reranking, threshold filtering, and caching."""

from app.config import Settings
from app.core.chunking import RecursiveTextSplitter
from app.core.embeddings import EmbeddingService
from app.core.ingestion import DocumentIngestionService
from app.core.query_rewriting import QueryRewriter
from app.core.reranking import RelevanceReranker
from app.core.retrieval import HybridRetriever
from app.core.vector_store import ChromaVectorStore
from app.schemas import ChatTurn


def test_hybrid_retrieval_ranking_threshold_and_cache(test_settings: Settings) -> None:
    splitter = RecursiveTextSplitter(chunk_size=300, chunk_overlap=50)
    embedder = EmbeddingService(use_local_hash=True, enable_cache=True)
    store = ChromaVectorStore(
        persist_dir=test_settings.chroma_persist_dir,
        collection_name=test_settings.chroma_collection_name,
    )
    ingestion = DocumentIngestionService(
        vector_store=store,
        embedding_service=embedder,
        splitter=splitter,
        documents_dir=test_settings.documents_dir,
    )

    ingestion.ingest_bytes(
        "pip_guide.md",
        b"# Installing Packages\nUse `python -m pip install requests` to install packages from PyPI.\n",
    )
    ingestion.ingest_bytes(
        "errors_guide.md",
        b"# ModuleNotFoundError\nModuleNotFoundError happens when a package is missing from sys.path or venv.\n",
    )

    retriever = HybridRetriever(
        vector_store=store,
        embedding_service=embedder,
        reranker=RelevanceReranker(),
        alpha=0.7,
        enable_cache=True,
    )

    res1 = retriever.retrieve(
        "How do I fix ModuleNotFoundError?",
        top_k=3,
        similarity_threshold=0.20,
        use_hybrid=True,
        use_reranking=True,
    )
    assert len(res1.chunks) >= 1
    assert res1.chunks[0].chunk.doc_name == "errors_guide.md"
    assert res1.cache_hit is False

    # Repeat query hits retrieval cache
    res2 = retriever.retrieve(
        "How do I fix ModuleNotFoundError?",
        top_k=3,
        similarity_threshold=0.20,
        use_hybrid=True,
        use_reranking=True,
    )
    assert res2.cache_hit is True
    assert retriever.cache_stats()["hits"] == 1

    # Different top_k misses retrieval cache but hits embedding cache
    res3 = retriever.retrieve(
        "How do I fix ModuleNotFoundError?",
        top_k=2,
        similarity_threshold=0.20,
        use_hybrid=True,
        use_reranking=True,
    )
    assert res3.cache_hit is False
    assert embedder.cache_stats()["hits"] >= 1

    # Out-of-domain query with high threshold filters everything out
    out_res = retriever.retrieve(
        "Recipe for chocolate brownies with walnuts",
        top_k=3,
        similarity_threshold=0.65,
        use_hybrid=True,
        use_reranking=True,
    )
    assert out_res.chunks == []


def test_query_rewriter_expands_abbreviations_and_followups() -> None:
    rewriter = QueryRewriter()
    rewritten = rewriter.rewrite("Hey can you help me fix my venv pip issue?")
    assert "virtual environment" in rewritten.lower()
    assert "package installer" in rewritten.lower()

    history = [
        ChatTurn(role="user", content="Why am I getting ModuleNotFoundError in pytest?"),
        ChatTurn(role="assistant", content="Check your active virtual environment."),
    ]
    followup = rewriter.rewrite("How do I fix that?", history=history)
    assert "ModuleNotFoundError" in followup
