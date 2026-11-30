"""Multi-format document parser and structure-aware chunking strategies."""

from dataclasses import dataclass, field
import io
from pathlib import Path
import re
from typing import Any
from pypdf import PdfReader


CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java", ".cpp", ".c", ".h", ".sql"
}
MARKDOWN_EXTENSIONS = {".md", ".markdown", ".mdx"}
TEXT_EXTENSIONS = {".txt", ".log", ".csv", ".json", ".yaml", ".yml", ".toml", ".env"}

CODE_BOUNDARY_RE = re.compile(
    r"^(?:async\s+def|def|class|export\s+(?:default\s+)?(?:async\s+)?function|"
    r"function|const\s+\w+\s*=\s*(?:async\s*)?\(|func\s+|pub\s+(?:fn|struct|enum)|"
    r"CREATE\s+(?:TABLE|INDEX|OR\s+REPLACE))",
    re.MULTILINE,
)


@dataclass
class TextChunk:
    """A parsed and chunked segment of a document with grounding metadata."""

    chunk_index: int
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def extract_text(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Extract UTF-8 text and normalized file_type from uploaded bytes."""
    ext = Path(filename).suffix.lower() or ".txt"
    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            page_text = (page.extract_text() or "").strip()
            if page_text:
                pages.append(f"[Page {idx}]\n{page_text}")
        return "\n\n".join(pages), "pdf"

    text = raw_bytes.decode("utf-8", errors="replace")
    if ext in CODE_EXTENSIONS:
        return text, ext.lstrip(".")
    if ext in MARKDOWN_EXTENSIONS:
        return text, "markdown"
    return text, ext.lstrip(".") or "text"


def _sliding_window_chunks(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    base_meta: dict[str, Any],
) -> list[str]:
    """Split text into overlapping character windows respecting line/sentence boundaries."""
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks: list[str] = []
    start = 0
    step_floor = max(chunk_size // 3, 50)
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer breaking at newline or sentence boundary
            newline_pos = text.rfind("\n", start + step_floor, end)
            period_pos = text.rfind(". ", start + step_floor, end)
            split_pos = max(newline_pos, period_pos + 1 if period_pos != -1 else -1)
            if split_pos > start + step_floor:
                end = split_pos
        segment = text[start:end].strip()
        if segment:
            chunks.append(segment)
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + step_floor)
    return chunks


def _chunk_markdown(text: str, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    """Split Markdown by headings first, then apply overlapping window if a section is large."""
    sections: list[tuple[str, str]] = []
    current_heading = "Introduction"
    buffer: list[str] = []

    for line in text.splitlines():
        if re.match(r"^#{1,4}\s+", line):
            if buffer:
                sections.append((current_heading, "\n".join(buffer).strip()))
                buffer = []
            current_heading = line.lstrip("#").strip()
        buffer.append(line)
    if buffer:
        sections.append((current_heading, "\n".join(buffer).strip()))

    results: list[TextChunk] = []
    idx = 0
    for heading, body in sections:
        if not body:
            continue
        for sub in _sliding_window_chunks(body, chunk_size, chunk_overlap, {"section": heading}):
            results.append(
                TextChunk(
                    chunk_index=idx,
                    content=sub,
                    metadata={"strategy": "markdown_section", "section": heading},
                )
            )
            idx += 1
    return results


def _chunk_code(text: str, file_type: str, chunk_size: int, chunk_overlap: int) -> list[TextChunk]:
    """Split source code along function/class/DDL boundaries with line range metadata."""
    lines = text.splitlines()
    boundaries = [0]
    for i, line in enumerate(lines):
        if i > 0 and CODE_BOUNDARY_RE.match(line):
            boundaries.append(i)
    boundaries.append(len(lines))

    blocks: list[tuple[int, int, str]] = []
    for start_line, end_line in zip(boundaries, boundaries[1:]):
        block_text = "\n".join(lines[start_line:end_line]).strip()
        if block_text:
            blocks.append((start_line + 1, end_line, block_text))

    results: list[TextChunk] = []
    idx = 0
    for start_ln, end_ln, block_text in blocks:
        for sub in _sliding_window_chunks(block_text, chunk_size, chunk_overlap, {}):
            first_line = sub.splitlines()[0][:80] if sub else ""
            results.append(
                TextChunk(
                    chunk_index=idx,
                    content=sub,
                    metadata={
                        "strategy": "code_ast_boundary",
                        "language": file_type,
                        "line_start": start_ln,
                        "line_end": end_ln,
                        "symbol_hint": first_line,
                    },
                )
            )
            idx += 1
    return results


def chunk_document(
    filename: str,
    raw_bytes: bytes,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> tuple[str, list[TextChunk]]:
    """Parse a document and return (file_type, list[TextChunk])."""
    text, file_type = extract_text(filename, raw_bytes)
    ext = Path(filename).suffix.lower()

    if ext in MARKDOWN_EXTENSIONS:
        chunks = _chunk_markdown(text, chunk_size, chunk_overlap)
    elif ext in CODE_EXTENSIONS:
        chunks = _chunk_code(text, file_type, chunk_size, chunk_overlap)
    else:
        raw_chunks = _sliding_window_chunks(text, chunk_size, chunk_overlap, {})
        chunks = [
            TextChunk(
                chunk_index=i,
                content=c,
                metadata={"strategy": "sliding_window", "file_type": file_type},
            )
            for i, c in enumerate(raw_chunks)
        ]
    return file_type, chunks
