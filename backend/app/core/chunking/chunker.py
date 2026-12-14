"""Heading-aware Markdown chunking with table-header preservation."""

from __future__ import annotations

import hashlib
import re

from backend.app.core.ingestion.parser import ParsedDocument
from backend.app.domains.health.schemas import PolicyChunk, PolicyMetadata

PAGE_MARKER = re.compile(r"<!--\s*source_page:\s*(\d+)\s*-->")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _split_table(table: list[str], limit: int) -> list[str]:
    """Split oversized Markdown tables by rows, repeating the header."""
    if len(table) < 2:
        return ["\n".join(table)]
    header = "\n".join(table[:2])
    chunks: list[str] = []
    rows: list[str] = []
    for row in table[2:]:
        candidate = "\n".join([header, *rows, row])
        if rows and len(candidate) > limit:
            chunks.append("\n".join([header, *rows]))
            rows = [row]
        else:
            rows.append(row)
    if rows:
        chunks.append("\n".join([header, *rows]))
    return chunks


def chunk_document(
    document: ParsedDocument,
    metadata: PolicyMetadata,
    *,
    max_chars: int = 1800,
    overlap_chars: int = 180,
) -> list[PolicyChunk]:
    if max_chars < 200:
        raise ValueError("max_chars must be at least 200")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be non-negative and smaller than max_chars")

    chunks: list[PolicyChunk] = []
    current_heading = ""
    current_page = 1
    segments: list[tuple[str, int, str]] = []

    for line in document.markdown.splitlines():
        marker = PAGE_MARKER.fullmatch(line.strip())
        if marker:
            current_page = int(marker.group(1))
            continue
        heading = HEADING.match(line)
        if heading:
            current_heading = heading.group(2).strip()
        if line.strip():
            segments.append((line.rstrip(), current_page, current_heading))

    groups: list[tuple[str, int, int, str]] = []
    buffer: list[str] = []
    start_page = end_page = 1
    heading = ""

    def flush() -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip()
        if text:
            groups.append((text, start_page, end_page, heading))
        buffer = []

    index = 0
    while index < len(segments):
        line, page, line_heading = segments[index]
        if buffer and HEADING.match(line) and line_heading != heading:
            flush()
        # Keep contiguous Markdown tables together; oversize tables repeat the
        # two-line header whenever rows need to be split.
        if line.lstrip().startswith("|"):
            flush()
            table_lines: list[str] = []
            table_page = page
            table_end_page = page
            while index < len(segments) and segments[index][0].lstrip().startswith("|"):
                table_end_page = segments[index][1]
                table_lines.append(segments[index][0])
                index += 1
            for table_part in _split_table(table_lines, max_chars):
                groups.append((table_part, table_page, table_end_page, line_heading))
            continue
        if buffer and (len("\n".join(buffer)) + len(line) + 1 > max_chars or page != end_page):
            previous = buffer[-min(len(buffer), max(1, overlap_chars // 100)):]
            flush()
            buffer = previous if page == end_page else []
            start_page = page
        if not buffer:
            start_page = page
            heading = line_heading
        end_page = page
        buffer.append(line)
        # Oversized single lines cannot be safely split without damaging cells.
        if len("\n".join(buffer)) >= max_chars:
            flush()
        index += 1
    flush()

    for text, page_start, page_end, chunk_heading in groups:
        chunk_id = hashlib.sha256(
            f"{metadata.document_id}\0{page_start}\0{page_end}\0{chunk_heading}\0{text}".encode("utf-8")
        ).hexdigest()
        chunks.append(PolicyChunk(
            chunk_id=chunk_id,
            document_id=metadata.document_id,
            text=text,
            heading=chunk_heading,
            page_start=page_start,
            page_end=page_end,
            metadata=metadata,
        ))
    return chunks
