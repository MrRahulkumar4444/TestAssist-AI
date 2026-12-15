"""Persistent ChromaDB vector store for document chunks and cosine similarity search."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import chromadb

from app.core.chunking import TextChunk
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class StoredChunk:
    """Chunk retrieved from ChromaDB along with metadata and cosine similarity score."""

    chunk_id: str
    doc_id: str
    doc_name: str
    file_type: str
    file_hash: str
    page_number: int | None
    section: str | None
    chunk_index: int
    text: str
    semantic_score: float


class ChromaVectorStore:
    """Wrapper around ChromaDB PersistentClient using cosine distance space."""

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str = "techassist_docs",
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._version = 0

    @property
    def version(self) -> int:
        """Monotonic counter incremented whenever the collection changes."""
        return self._version

    def has_file_hash(self, file_hash: str) -> bool:
        """Check whether a document with the same SHA-256 hash is already indexed."""
        res = self._collection.get(where={"file_hash": file_hash}, limit=1, include=[])
        return len(res.get("ids", [])) > 0

    def get_doc_id_by_hash(self, file_hash: str) -> str | None:
        res = self._collection.get(
            where={"file_hash": file_hash}, limit=1, include=["metadatas"]
        )
        metas = res.get("metadatas") or []
        if metas and isinstance(metas[0], dict):
            return str(metas[0].get("doc_id"))
        return None

    def add_chunks(
        self, chunks: list[TextChunk], embeddings: list[list[float]]
    ) -> int:
        """Persist document chunks and embeddings into ChromaDB."""
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have identical lengths")

        ingested_at = datetime.now(timezone.utc).isoformat()
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas: list[dict[str, Any]] = [
            {
                "doc_id": c.doc_id,
                "doc_name": c.doc_name,
                "file_type": c.file_type,
                "file_hash": c.file_hash,
                "page_number": c.page_number if c.page_number is not None else -1,
                "section": c.section or "",
                "chunk_index": c.chunk_index,
                "char_count": c.char_count,
                "ingested_at": ingested_at,
            }
            for c in chunks
        ]

        # Batch upserts in slices of 128 for large documents
        batch_size = 128
        for i in range(0, len(ids), batch_size):
            self._collection.upsert(
                ids=ids[i : i + batch_size],
                documents=documents[i : i + batch_size],
                embeddings=embeddings[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
            )

        self._version += 1
        logger.info("Indexed %d chunks into collection '%s'", len(chunks), self.collection_name)
        return len(chunks)

    def query_similar(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[StoredChunk]:
        """Run cosine similarity search and return scored chunks."""
        count = self._collection.count()
        if count == 0:
            return []

        n_results = min(max(1, top_k), count)
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        stored: list[StoredChunk] = []
        for cid, text, meta, dist in zip(ids, docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity -> similarity = 1 - dist
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            page_raw = meta.get("page_number", -1)
            page_num = int(page_raw) if isinstance(page_raw, int) and page_raw > 0 else None
            section = str(meta.get("section") or "").strip() or None
            stored.append(
                StoredChunk(
                    chunk_id=cid,
                    doc_id=str(meta.get("doc_id", "")),
                    doc_name=str(meta.get("doc_name", "unknown")),
                    file_type=str(meta.get("file_type", "txt")),
                    file_hash=str(meta.get("file_hash", "")),
                    page_number=page_num,
                    section=section,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=text,
                    semantic_score=round(sim, 4),
                )
            )
        return stored

    def get_all_chunks(self) -> list[StoredChunk]:
        """Return all stored chunks (used for BM25 lexical index construction)."""
        count = self._collection.count()
        if count == 0:
            return []

        res = self._collection.get(include=["documents", "metadatas"])
        ids = res.get("ids") or []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        chunks: list[StoredChunk] = []
        for cid, text, meta in zip(ids, docs, metas):
            page_raw = meta.get("page_number", -1)
            page_num = int(page_raw) if isinstance(page_raw, int) and page_raw > 0 else None
            section = str(meta.get("section") or "").strip() or None
            chunks.append(
                StoredChunk(
                    chunk_id=cid,
                    doc_id=str(meta.get("doc_id", "")),
                    doc_name=str(meta.get("doc_name", "unknown")),
                    file_type=str(meta.get("file_type", "txt")),
                    file_hash=str(meta.get("file_hash", "")),
                    page_number=page_num,
                    section=section,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=text,
                    semantic_score=0.0,
                )
            )
        return chunks

    def delete_document(self, identifier: str) -> int:
        """Delete all chunks matching doc_id or doc_name. Returns count removed."""
        res_by_id = self._collection.get(where={"doc_id": identifier}, include=[])
        ids = res_by_id.get("ids") or []
        if not ids:
            res_by_name = self._collection.get(
                where={"doc_name": identifier}, include=[]
            )
            ids = res_by_name.get("ids") or []

        if not ids:
            return 0

        self._collection.delete(ids=ids)
        self._version += 1
        logger.info("Deleted %d chunks for identifier '%s'", len(ids), identifier)
        return len(ids)

    def list_documents(self) -> list[dict[str, Any]]:
        """Aggregate unique documents currently stored in ChromaDB."""
        res = self._collection.get(include=["metadatas"])
        metas = res.get("metadatas") or []
        grouped: dict[str, dict[str, Any]] = {}
        for meta in metas:
            doc_id = str(meta.get("doc_id", ""))
            if not doc_id:
                continue
            if doc_id not in grouped:
                grouped[doc_id] = {
                    "doc_id": doc_id,
                    "doc_name": str(meta.get("doc_name", "unknown")),
                    "file_type": str(meta.get("file_type", "txt")),
                    "file_hash": str(meta.get("file_hash", "")),
                    "ingested_at": str(meta.get("ingested_at", "")),
                    "chunk_count": 0,
                }
            grouped[doc_id]["chunk_count"] += 1
        return sorted(grouped.values(), key=lambda d: d["doc_name"].lower())

    def get_stats(self) -> dict[str, Any]:
        """Return collection status, total documents, and total chunks."""
        total_chunks = self._collection.count()
        docs = self.list_documents()
        return {
            "vector_db_status": "healthy",
            "collection_name": self.collection_name,
            "persist_dir": str(self.persist_dir),
            "total_documents": len(docs),
            "total_chunks": total_chunks,
        }
