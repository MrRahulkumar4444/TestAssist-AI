"""Multi-format document parser for PDF, TXT, Markdown, and DOCX technical files."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx"}


@dataclass
class ParsedSegment:
    """Extracted text segment preserving page number and/or section heading."""

    text: str
    page_number: int | None = None
    section: str | None = None


@dataclass
class ParsedDocument:
    """Complete parsed representation of an input technical document."""

    doc_name: str
    file_type: str
    file_hash: str
    segments: list[ParsedSegment]


def clean_text(raw: str) -> str:
    """Normalize line endings, strip control characters, and tidy excessive whitespace."""
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    # Remove non-printable control chars except newline and tab
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Replace common PDF ligatures
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\u00a0", " ")
    # Strip trailing whitespace on each line while preserving indentation
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Collapse 3+ consecutive blank lines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def compute_file_hash(data: bytes) -> str:
    """Compute SHA-256 hash for duplicate document detection."""
    return hashlib.sha256(data).hexdigest()


def _parse_pdf_bytes(data: bytes) -> list[ParsedSegment]:
    segments: list[ParsedSegment] = []
    with pymupdf.open(stream=data, filetype="pdf") as pdf_doc:
        for page_idx, page in enumerate(pdf_doc, start=1):
            page_text = clean_text(page.get_text("text"))
            if page_text:
                first_line = next(
                    (ln.strip() for ln in page_text.splitlines() if ln.strip()), None
                )
                section = first_line[:80] if first_line else None
                segments.append(
                    ParsedSegment(text=page_text, page_number=page_idx, section=section)
                )
    return segments


def _parse_markdown_text(text: str) -> list[ParsedSegment]:
    cleaned = clean_text(text)
    if not cleaned:
        return []

    heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)
    matches = list(heading_pattern.finditer(cleaned))
    if not matches:
        return [ParsedSegment(text=cleaned, page_number=None, section="Overview")]

    segments: list[ParsedSegment] = []
    if matches[0].start() > 0:
        preamble = cleaned[: matches[0].start()].strip()
        if preamble:
            segments.append(
                ParsedSegment(text=preamble, page_number=None, section="Overview")
            )

    for idx, match in enumerate(matches):
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        section_title = match.group(2).strip()[:100]
        section_body = cleaned[start:end].strip()
        if section_body:
            segments.append(
                ParsedSegment(text=section_body, page_number=None, section=section_title)
            )
    return segments


def _parse_txt_text(text: str) -> list[ParsedSegment]:
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return [ParsedSegment(text=cleaned, page_number=None, section="Document")]


def _parse_docx_bytes(data: bytes) -> list[ParsedSegment]:
    import io

    document = docx.Document(io.BytesIO(data))
    segments: list[ParsedSegment] = []
    current_section = "Overview"
    buffer: list[str] = []

    def flush_buffer() -> None:
        if buffer:
            joined = clean_text("\n".join(buffer))
            if joined:
                segments.append(
                    ParsedSegment(
                        text=joined, page_number=None, section=current_section
                    )
                )
            buffer.clear()

    for para in document.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = para.style.name if para.style else ""
        if style_name.startswith("Heading"):
            flush_buffer()
            current_section = text[:100]
            buffer.append(text)
        else:
            buffer.append(text)

    for table in document.tables:
        rows_text: list[str] = []
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                rows_text.append(" | ".join(cells))
        if rows_text:
            buffer.append("\n".join(rows_text))

    flush_buffer()
    return segments


def parse_document_bytes(filename: str, data: bytes) -> ParsedDocument:
    """Parse raw document bytes into structured segments preserving metadata."""
    path = Path(filename)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if not data:
        raise ValueError(f"Document '{filename}' is empty.")

    file_hash = compute_file_hash(data)
    file_type = ext.lstrip(".")

    if ext == ".pdf":
        segments = _parse_pdf_bytes(data)
    elif ext in {".md", ".markdown"}:
        decoded = data.decode("utf-8", errors="replace")
        segments = _parse_markdown_text(decoded)
    elif ext == ".txt":
        decoded = data.decode("utf-8", errors="replace")
        segments = _parse_txt_text(decoded)
    elif ext == ".docx":
        segments = _parse_docx_bytes(data)
    else:  # pragma: no cover - guarded above
        raise ValueError(f"Unsupported file type: {ext}")

    if not segments:
        raise ValueError(f"No extractable text found in '{filename}'.")

    return ParsedDocument(
        doc_name=path.name,
        file_type=file_type,
        file_hash=file_hash,
        segments=segments,
    )


def parse_document_file(file_path: Path | str) -> ParsedDocument:
    """Read a document from disk and parse its text segments."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")
    return parse_document_bytes(path.name, path.read_bytes())
