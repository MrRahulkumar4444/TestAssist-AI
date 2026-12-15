"""Document ingestion service connecting parsing, chunking, deduplication, and indexing."""

from pathlib import Path

from app.core.chunking import RecursiveTextSplitter
from app.core.embeddings import EmbeddingService
from app.core.vector_store import ChromaVectorStore
from app.schemas import IngestResponse
from app.utils.document_parser import (
    SUPPORTED_EXTENSIONS,
    parse_document_bytes,
)
from app.utils.logger import ObservabilityStore, get_logger

logger = get_logger(__name__)


class DocumentIngestionService:
    """Handles document ingestion, duplicate prevention, and deletion."""

    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_service: EmbeddingService,
        splitter: RecursiveTextSplitter,
        documents_dir: Path | str,
        observability: ObservabilityStore | None = None,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service = embedding_service
        self.splitter = splitter
        self.documents_dir = Path(documents_dir)
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.observability = observability

    def _log_activity(
        self,
        *,
        filename: str,
        file_type: str,
        status: str,
        chunk_count: int,
        message: str,
    ) -> None:
        if self.observability is not None:
            self.observability.record_ingestion(
                filename=filename,
                file_type=file_type,
                status=status,
                chunk_count=chunk_count,
                message=message,
            )

    def ingest_bytes(
        self,
        filename: str,
        data: bytes,
        *,
        save_copy: bool = True,
    ) -> IngestResponse:
        """Parse, chunk, embed, and store uploaded document bytes."""
        ext = Path(filename).suffix.lower().lstrip(".") or "unknown"
        try:
            parsed = parse_document_bytes(filename, data)
        except Exception as exc:
            msg = f"Failed to parse '{filename}': {exc}"
            logger.warning(msg)
            self._log_activity(
                filename=filename,
                file_type=ext,
                status="error",
                chunk_count=0,
                message=msg,
            )
            return IngestResponse(
                status="error",
                doc_name=Path(filename).name,
                file_type=ext,
                chunk_count=0,
                message=msg,
            )

        if self.vector_store.has_file_hash(parsed.file_hash):
            existing_id = self.vector_store.get_doc_id_by_hash(parsed.file_hash)
            msg = (
                f"Skipped duplicate document '{parsed.doc_name}' "
                f"(identical content already indexed as {existing_id})."
            )
            logger.info(msg)
            self._log_activity(
                filename=parsed.doc_name,
                file_type=parsed.file_type,
                status="skipped_duplicate",
                chunk_count=0,
                message=msg,
            )
            return IngestResponse(
                status="skipped_duplicate",
                doc_id=existing_id,
                doc_name=parsed.doc_name,
                file_type=parsed.file_type,
                chunk_count=0,
                message=msg,
            )

        chunks = self.splitter.chunk_document(parsed)
        if not chunks:
            msg = f"No chunks produced for '{parsed.doc_name}'."
            self._log_activity(
                filename=parsed.doc_name,
                file_type=parsed.file_type,
                status="error",
                chunk_count=0,
                message=msg,
            )
            return IngestResponse(
                status="error",
                doc_name=parsed.doc_name,
                file_type=parsed.file_type,
                chunk_count=0,
                message=msg,
            )

        embeddings = self.embedding_service.embed_texts([c.text for c in chunks])
        indexed_count = self.vector_store.add_chunks(chunks, embeddings)

        if save_copy:
            target_path = self.documents_dir / parsed.doc_name
            if not target_path.exists():
                target_path.write_bytes(data)

        doc_id = chunks[0].doc_id
        msg = f"Successfully indexed '{parsed.doc_name}' ({indexed_count} chunks)."
        logger.info(msg)
        self._log_activity(
            filename=parsed.doc_name,
            file_type=parsed.file_type,
            status="ingested",
            chunk_count=indexed_count,
            message=msg,
        )
        return IngestResponse(
            status="ingested",
            doc_id=doc_id,
            doc_name=parsed.doc_name,
            file_type=parsed.file_type,
            chunk_count=indexed_count,
            message=msg,
        )

    def ingest_file(self, file_path: Path | str, *, save_copy: bool = False) -> IngestResponse:
        """Ingest a document directly from a filesystem path."""
        path = Path(file_path)
        if not path.exists() or not path.is_file():
            return IngestResponse(
                status="error",
                doc_name=path.name,
                file_type=path.suffix.lstrip(".") or "unknown",
                chunk_count=0,
                message=f"File not found: {path}",
            )
        return self.ingest_bytes(path.name, path.read_bytes(), save_copy=save_copy)

    def ingest_directory(self, directory: Path | str | None = None) -> list[IngestResponse]:
        """Ingest all supported documents in a directory (skipping duplicates)."""
        target_dir = Path(directory) if directory else self.documents_dir
        if not target_dir.exists():
            return []
        results: list[IngestResponse] = []
        for path in sorted(target_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(self.ingest_file(path, save_copy=False))
        return results

    def remove_document(
        self, identifier: str, *, delete_source_file: bool = False
    ) -> tuple[bool, int, str]:
        """Remove a document by doc_id or doc_name from ChromaDB (and optionally disk)."""
        docs = self.vector_store.list_documents()
        matched = next(
            (d for d in docs if d["doc_id"] == identifier or d["doc_name"] == identifier),
            None,
        )
        removed_chunks = self.vector_store.delete_document(identifier)
        if removed_chunks == 0:
            return False, 0, f"Document '{identifier}' was not found in the knowledge base."

        doc_name = matched["doc_name"] if matched else identifier
        file_type = matched["file_type"] if matched else "unknown"

        if delete_source_file and matched:
            disk_path = self.documents_dir / doc_name
            if disk_path.exists() and disk_path.is_file():
                disk_path.unlink()

        msg = f"Removed '{doc_name}' ({removed_chunks} chunks deleted)."
        self._log_activity(
            filename=doc_name,
            file_type=file_type,
            status="deleted",
            chunk_count=removed_chunks,
            message=msg,
        )
        return True, removed_chunks, msg
