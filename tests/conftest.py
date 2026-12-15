"""Shared pytest fixtures for TechAssist AI tests."""

from pathlib import Path

import docx
import pymupdf
import pytest

from app.config import Settings


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Isolated Settings pointing to temporary directories and local hash embeddings."""
    settings = Settings(
        app_env="test",
        llm_provider="fallback",
        gemini_api_key=None,
        use_local_hash_embeddings=True,
        chroma_persist_dir=tmp_path / "chroma_db",
        chroma_collection_name="test_collection",
        documents_dir=tmp_path / "documents",
        analytics_db_path=tmp_path / "analytics.db",
        log_dir=tmp_path / "logs",
        chunk_size=350,
        chunk_overlap=60,
        top_k=4,
        similarity_threshold=0.22,
        enable_cache=True,
    )
    settings.ensure_directories()
    return settings


@pytest.fixture()
def sample_pdf_bytes() -> bytes:
    """Generate a valid multi-page technical PDF in memory using PyMuPDF."""
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "Python Debugging Cheatsheet\n\n"
        "Use breakpoint() in Python 3.7+ to enter the built-in pdb debugger.\n"
        "Common pdb commands: n (next line), s (step into), c (continue), p expr (print).",
    )
    page2 = pdf.new_page()
    page2.insert_text(
        (72, 72),
        "Reading Python Tracebacks\n\n"
        "Always read Python tracebacks from bottom to top. The last line shows the exception type "
        "such as ModuleNotFoundError or IndexError, and the preceding frames show file and line numbers.",
    )
    data = pdf.tobytes()
    pdf.close()
    return data


@pytest.fixture()
def sample_docx_bytes() -> bytes:
    """Generate a valid technical DOCX in memory using python-docx."""
    import io

    document = docx.Document()
    document.add_heading("FastAPI Troubleshooting Guide", level=1)
    document.add_paragraph(
        "Start a FastAPI server during development with: uvicorn app.main:app --reload."
    )
    document.add_heading("CORS Middleware", level=2)
    document.add_paragraph(
        "Configure CORSMiddleware in FastAPI when a frontend on another port calls your API."
    )
    buf = io.BytesIO()
    document.save(buf)
    return buf.getvalue()
