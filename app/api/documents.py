"""Knowledge base document ingestion and management endpoints."""

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from app.core.pipeline import RAGPipeline
from app.schemas import (
    DeleteDocumentResponse,
    DocumentInfo,
    DocumentListResponse,
    IngestResponse,
)

router = APIRouter(prefix="/api/documents", tags=["Documents"])


def _get_pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@router.get("", response_model=DocumentListResponse)
async def list_documents(request: Request) -> DocumentListResponse:
    """Return vector database status and all indexed documents."""
    pipeline = _get_pipeline(request)
    stats = pipeline.vector_store.get_stats()
    docs = [DocumentInfo(**d) for d in pipeline.vector_store.list_documents()]
    return DocumentListResponse(
        total_documents=stats["total_documents"],
        total_chunks=stats["total_chunks"],
        vector_db_status=stats["vector_db_status"],
        collection_name=stats["collection_name"],
        embedding_model=pipeline.settings.embedding_model,
        documents=docs,
    )


@router.post("/upload", response_model=list[IngestResponse])
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
) -> list[IngestResponse]:
    """Upload and index one or more technical documents (PDF, TXT, MD, DOCX)."""
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")
    pipeline = _get_pipeline(request)
    results: list[IngestResponse] = []
    for upload in files:
        raw = await upload.read()
        filename = upload.filename or "untitled.txt"
        results.append(pipeline.ingestion_service.ingest_bytes(filename, raw, save_copy=True))
    return results


@router.post("/reindex", response_model=list[IngestResponse])
async def reindex_directory(request: Request) -> list[IngestResponse]:
    """Scan the documents directory and ingest any unindexed files."""
    pipeline = _get_pipeline(request)
    return pipeline.ingestion_service.ingest_directory()


@router.delete("/{identifier}", response_model=DeleteDocumentResponse)
async def delete_document(
    identifier: str,
    request: Request,
    delete_file: bool = Query(default=False),
) -> DeleteDocumentResponse:
    """Delete a document from the vector store by doc_id or doc_name."""
    pipeline = _get_pipeline(request)
    deleted, removed_chunks, message = pipeline.ingestion_service.remove_document(
        identifier, delete_source_file=delete_file
    )
    if not deleted:
        raise HTTPException(status_code=404, detail=message)
    return DeleteDocumentResponse(
        deleted=deleted,
        doc_identifier=identifier,
        chunks_removed=removed_chunks,
        message=message,
    )
