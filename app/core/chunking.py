"""Recursive character text splitter with metadata preservation."""

import hashlib
from dataclasses import dataclass

from app.utils.document_parser import ParsedDocument


@dataclass
class TextChunk:
    """Chunked unit of technical documentation ready for embedding and indexing."""

    chunk_id: str
    doc_id: str
    doc_name: str
    file_type: str
    file_hash: str
    page_number: int | None
    section: str | None
    chunk_index: int
    text: str
    char_count: int


class RecursiveTextSplitter:
    """Splits text recursively along semantic boundaries (headings, code blocks, paragraphs)."""

    DEFAULT_SEPARATORS = [
        "\n## ",
        "\n### ",
        "\n```",
        "\n\n",
        "\n",
        ". ",
        " ",
        "",
    ]

    def __init__(
        self,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or list(self.DEFAULT_SEPARATORS)

    def split_text(self, text: str) -> list[str]:
        """Recursively split raw text into overlapping chunks <= chunk_size."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]
        return self._split_recursive(cleaned, self.separators)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        sep = separators[-1]
        remaining_seps = separators[:-1]
        for idx, candidate in enumerate(separators):
            if candidate == "" or candidate in text:
                sep = candidate
                remaining_seps = separators[idx + 1 :]
                break

        if sep == "":
            # Character-level fallback with overlap
            chunks: list[str] = []
            step = max(1, self.chunk_size - self.chunk_overlap)
            for start in range(0, len(text), step):
                part = text[start : start + self.chunk_size].strip()
                if part:
                    chunks.append(part)
                if start + self.chunk_size >= len(text):
                    break
            return chunks

        splits = text.split(sep)
        # Re-attach structural prefix separators like "\n## "
        pieces: list[str] = []
        for i, split_part in enumerate(splits):
            if not split_part:
                continue
            if i > 0 and sep.startswith("\n"):
                piece = (sep.lstrip("\n") + split_part).strip()
            else:
                piece = split_part.strip()
            if piece:
                pieces.append(piece)

        merged: list[str] = []
        current = ""
        joiner = "\n" if "\n" in sep else (" " if sep == " " else sep)

        for piece in pieces:
            if len(piece) > self.chunk_size:
                if current:
                    merged.append(current)
                    current = ""
                if remaining_seps:
                    merged.extend(self._split_recursive(piece, remaining_seps))
                else:
                    merged.extend(self._split_recursive(piece, [""]))
                continue

            candidate = f"{current}{joiner}{piece}".strip() if current else piece
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    merged.append(current)
                overlap_tail = (
                    current[-self.chunk_overlap :].strip()
                    if self.chunk_overlap > 0 and current
                    else ""
                )
                if overlap_tail and len(overlap_tail) + len(piece) + 1 <= self.chunk_size:
                    current = f"{overlap_tail} {piece}".strip()
                else:
                    current = piece

        if current:
            merged.append(current)
        return merged

    def chunk_document(self, parsed_doc: ParsedDocument) -> list[TextChunk]:
        """Chunk all parsed segments of a document while preserving metadata."""
        doc_id = f"doc_{parsed_doc.file_hash[:12]}"
        chunks: list[TextChunk] = []
        seen_hashes: set[str] = set()
        chunk_idx = 0

        for segment in parsed_doc.segments:
            parts = self.split_text(segment.text)
            for part in parts:
                normalized_key = hashlib.sha256(
                    part.strip().lower().encode("utf-8")
                ).hexdigest()
                if normalized_key in seen_hashes:
                    continue
                seen_hashes.add(normalized_key)
                chunk_id = f"{doc_id}_c{chunk_idx:04d}"
                chunks.append(
                    TextChunk(
                        chunk_id=chunk_id,
                        doc_id=doc_id,
                        doc_name=parsed_doc.doc_name,
                        file_type=parsed_doc.file_type,
                        file_hash=parsed_doc.file_hash,
                        page_number=segment.page_number,
                        section=segment.section,
                        chunk_index=chunk_idx,
                        text=part,
                        char_count=len(part),
                    )
                )
                chunk_idx += 1

        return chunks
