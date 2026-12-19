
import re
import hashlib
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.app.domains.health.schemas import PolicyChunk, PolicyMetadata
from backend.app.core.ingestion.parser import ParsedDocument


def chunk_document(
    document: ParsedDocument,
    metadata: PolicyMetadata,
    max_chars: int = 1800,
    overlap_chars: int = 250,
) -> list[PolicyChunk]:
    """Chunk parsed policy Markdown while retaining headings and page provenance."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be non-negative and smaller than max_chars")

    lines = document.markdown.splitlines()
    blocks: list[tuple[str, str, int, int]] = []
    current: list[str] = []
    heading = ""
    page_start = page_end = 1
    table = False

    def flush() -> None:
        nonlocal current
        text = "\n".join(current).strip()
        if text:
            blocks.append((text, heading, page_start, page_end))
        current = []

    for line in lines:
        marker = re.match(r"^\s*<!--\s*source_page:\s*(\d+)\s*-->\s*$", line)
        if marker:
            page = int(marker.group(1))
            if current:
                page_end = page
            else:
                page_start = page_end = page
            continue
        match = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if match:
            flush()
            heading = match.group(1)
            current.append(line.strip())
            table = False
            continue
        is_table = "|" in line and line.strip().startswith("|")
        if current and not line.strip():
            # Keep table rows together; blank lines delimit ordinary blocks.
            if not table:
                flush()
            continue
        if current and table != is_table and is_table:
            flush()
        table = is_table or table
        current.append(line)
    flush()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap_chars,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    result: list[PolicyChunk] = []
    for text, block_heading, start, end in blocks:
        if "|" in text and text.lstrip().startswith("|"):
            table_lines = text.splitlines()
            if len(table_lines) > 2:
                header = table_lines[:2]
                parts, rows = [], []
                for row in table_lines[2:]:
                    candidate = "\n".join(header + rows + [row])
                    if len(candidate) > max_chars and rows:
                        parts.append("\n".join(header + rows))
                        rows = []
                    rows.append(row)
                if rows:
                    parts.append("\n".join(header + rows))
            else:
                parts = [text]
        else:
            parts = [d.page_content for d in splitter.split_documents([Document(page_content=text)])]
        for part in parts:
            if not part.strip():
                continue
            index = len(result)
            chunk_id = hashlib.sha256(f"{metadata.document_id}:{index}:{part}".encode()).hexdigest()
            result.append(PolicyChunk(
                chunk_id=chunk_id, document_id=metadata.document_id, text=part,
                heading=block_heading, page_start=max(1, start), page_end=max(max(1, start), end),
                metadata=metadata,
            ))
    return result


class InsuranceChunker:
    def __init__(
        self,
        chunk_size: int = 1800,
        chunk_overlap: int = 250,
        table_chunk_size: int = 3000,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.table_chunk_size = table_chunk_size

        # Split ordinary text, not Markdown tables.
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=[
                "\n\n",
                "\n",
                ". ",
                "; ",
                ", ",
                " ",
                "",
            ],
        )

    @staticmethod
    def _is_heading(line: str) -> bool:
        return bool(re.match(r"^#{1,6}\s+", line.strip()))

    @staticmethod
    def _is_table_line(line: str) -> bool:
        stripped = line.strip()
        return "|" in stripped and stripped.startswith("|")

    @staticmethod
    def _is_table_separator(line: str) -> bool:
        stripped = line.strip()
        return (
            "|" in stripped
            and bool(re.search(r":?-{3,}:?", stripped))
            and bool(re.fullmatch(r"[\s|:\-]+", stripped))
        )

    def _extract_blocks(self, content: str):
        """
        Convert Markdown into heading-aware text and table blocks.
        Each block retains its heading hierarchy.
        """

        lines = content.splitlines()

        heading_stack = {}
        blocks = []
        current_text = []

        def current_heading_path():
            return [
                heading_stack[level]
                for level in sorted(heading_stack)
            ]

        def flush_text():
            nonlocal current_text

            text = "\n".join(current_text).strip()

            if text:
                blocks.append({
                    "content": text,
                    "type": "text",
                    "heading_path": current_heading_path(),
                })

            current_text = []

        i = 0

        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            # Update heading hierarchy.
            if self._is_heading(line):
                flush_text()

                level = len(line) - len(line.lstrip("#"))
                heading = re.sub(r"^#{1,6}\s+", "", stripped)

                # Remove headings at the same or deeper levels.
                heading_stack = {
                    key: value
                    for key, value in heading_stack.items()
                    if key < level
                }

                heading_stack[level] = heading
                i += 1
                continue

            # Detect a Markdown table.
            if (
                self._is_table_line(line)
                and i + 1 < len(lines)
                and self._is_table_separator(lines[i + 1])
            ):
                flush_text()

                table_lines = [line, lines[i + 1]]
                i += 2

                while (
                    i < len(lines)
                    and self._is_table_line(lines[i])
                ):
                    table_lines.append(lines[i])
                    i += 1

                blocks.append({
                    "content": "\n".join(table_lines),
                    "type": "table",
                    "heading_path": current_heading_path(),
                })

                continue

            # Blank lines separate ordinary text blocks.
            if not stripped:
                flush_text()
                i += 1
                continue

            current_text.append(line)
            i += 1

        flush_text()

        return blocks

    def _split_table(self, table_content: str):
        """
        Split large tables by rows while repeating the header.
        Never intentionally split an individual row.
        """

        lines = table_content.splitlines()

        if len(lines) <= 2:
            return [table_content]

        header = lines[0]
        separator = lines[1]
        rows = lines[2:]

        chunks = []
        current_rows = []

        for row in rows:
            candidate = "\n".join(
                [header, separator] + current_rows + [row]
            )

            if (
                len(candidate) > self.table_chunk_size
                and current_rows
            ):
                chunks.append(
                    "\n".join(
                        [header, separator] + current_rows
                    )
                )
                current_rows = [row]
            else:
                current_rows.append(row)

        if current_rows:
            chunks.append(
                "\n".join(
                    [header, separator] + current_rows
                )
            )

        return chunks

    def create_chunks(
        self,
        markdown_path: str,
        metadata: dict,
    ):
        path = Path(markdown_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Markdown file not found: {path}"
            )

        content = path.read_text(encoding="utf-8")

        blocks = self._extract_blocks(content)

        documents = []

        for block in blocks:
            block_content = block["content"]
            block_type = block["type"]
            heading_path = block["heading_path"]

            # Keep heading context inside the chunk itself.
            heading_context = "\n".join(
                heading_path
            )

            if block_type == "table":
                split_contents = self._split_table(
                    block_content
                )
            else:
                text_doc = Document(
                    page_content=block_content
                )

                split_docs = self.text_splitter.split_documents(
                    [text_doc]
                )

                split_contents = [
                    doc.page_content
                    for doc in split_docs
                ]

            for split_content in split_contents:
                if heading_context:
                    final_content = (
                        f"Section: {heading_context}\n\n"
                        f"{split_content}"
                    )
                else:
                    final_content = split_content

                chunk_metadata = metadata.copy()

                chunk_metadata.update({
                    "source": str(path),
                    "content_type": block_type,
                    "section_path": heading_path,
                    "section": (
                        heading_path[-1]
                        if heading_path
                        else "General"
                    ),
                    "chunk_id": len(documents),
                })

                documents.append(
                    Document(
                        page_content=final_content,
                        metadata=chunk_metadata,
                    )
                )

        return documents


if __name__ == "__main__":
    chunker = InsuranceChunker()

    sample_metadata = {
        "domain": "health",
        "document_type": "policy_wording",
    }

    chunks = chunker.create_chunks(
        "data/processed/policy.md",
        sample_metadata,
    )

    print(f"Total chunks created: {len(chunks)}")

    for chunk in chunks[:5]:
        print("\n" + "=" * 60)
        print("Metadata:", chunk.metadata)
        print("Content:\n", chunk.page_content[:500])
