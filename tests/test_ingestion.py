"""Tests for multi-format document parsing, chunking, deduplication, and persistence."""

from pathlib import Path

from app.config import Settings
from app.core.chunking import RecursiveTextSplitter
from app.core.embeddings import EmbeddingService
from app.core.ingestion import DocumentIngestionService
from app.core.vector_store import ChromaVectorStore
from app.utils.document_parser import parse_document_bytes
from app.utils.logger import ObservabilityStore


def test_parse_all_supported_formats(
    sample_pdf_bytes: bytes, sample_docx_bytes: bytes
) -> None:
    md_doc = parse_document_bytes(
        "guide.md",
        b"# Pip Installation\nRun `python -m pip install pytest`.\n\n## Upgrades\nUse `--upgrade`.",
    )
    assert md_doc.file_type == "md"
    assert any(seg.section == "Pip Installation" for seg in md_doc.segments)

    txt_doc = parse_document_bytes("notes.txt", b"Activate venv with .venv\\Scripts\\Activate.ps1")
    assert txt_doc.file_type == "txt"
    assert len(txt_doc.segments) == 1

    pdf_doc = parse_document_bytes("debug.pdf", sample_pdf_bytes)
    assert pdf_doc.file_type == "pdf"
    assert len(pdf_doc.segments) == 2
    assert pdf_doc.segments[0].page_number == 1
    assert pdf_doc.segments[1].page_number == 2

    docx_doc = parse_document_bytes("fastapi.docx", sample_docx_bytes)
    assert docx_doc.file_type == "docx"
    assert any("FastAPI" in seg.text for seg in docx_doc.segments)


def test_ingestion_deduplication_persistence_and_deletion(
    test_settings: Settings, sample_pdf_bytes: bytes
) -> None:
    splitter = RecursiveTextSplitter(chunk_size=250, chunk_overlap=40)
    embedder = EmbeddingService(use_local_hash=True, enable_cache=True)
    store = ChromaVectorStore(
        persist_dir=test_settings.chroma_persist_dir,
        collection_name=test_settings.chroma_collection_name,
    )
    obs = ObservabilityStore(test_settings.analytics_db_path)
    ingestion = DocumentIngestionService(
        vector_store=store,
        embedding_service=embedder,
        splitter=splitter,
        documents_dir=test_settings.documents_dir,
        observability=obs,
    )

    res1 = ingestion.ingest_bytes("debug.pdf", sample_pdf_bytes)
    assert res1.status == "ingested"
    assert res1.chunk_count >= 2

    # Duplicate content must be skipped cleanly
    res_dup = ingestion.ingest_bytes("debug_copy.pdf", sample_pdf_bytes)
    assert res_dup.status == "skipped_duplicate"
    assert res_dup.chunk_count == 0

    # Persistence across restart: open a fresh ChromaVectorStore instance on same directory
    restarted_store = ChromaVectorStore(
        persist_dir=test_settings.chroma_persist_dir,
        collection_name=test_settings.chroma_collection_name,
    )
    stats = restarted_store.get_stats()
    assert stats["total_documents"] == 1
    assert stats["total_chunks"] == res1.chunk_count

    # Deletion works cleanly
    deleted, removed_chunks, _ = ingestion.remove_document(res1.doc_id)
    assert deleted is True
    assert removed_chunks == res1.chunk_count
    assert store.get_stats()["total_chunks"] == 0
    obs.close()


def test_invalid_or_empty_document_returns_error(test_settings: Settings) -> None:
    splitter = RecursiveTextSplitter(chunk_size=250, chunk_overlap=40)
    embedder = EmbeddingService(use_local_hash=True)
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

    bad_ext = ingestion.ingest_bytes("script.exe", b"binary")
    assert bad_ext.status == "error"

    empty_txt = ingestion.ingest_bytes("empty.txt", b"   ")
    assert empty_txt.status == "error"
