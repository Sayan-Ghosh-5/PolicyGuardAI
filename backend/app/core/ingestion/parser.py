"""PDF ingestion with page-level provenance from Docling."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParsedPage:
    page_number: int
    markdown: str


@dataclass(frozen=True)
class ParsedDocument:
    source_path: str
    markdown: str
    pages: tuple[ParsedPage, ...]
    page_count: int


class InsurancePDFParser:
    """Convert PDFs with Docling and retain source page numbers."""

    def __init__(self, converter=None):
        # Keep import lazy so chunking/schema utilities work without the heavy
        # document-processing dependencies installed.
        self.converter = converter

    def parse_pdf(self, pdf_path: str | Path) -> ParsedDocument:
        path = Path(pdf_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PDF not found: {path}")
        if path.suffix.lower() != ".pdf":
            raise ValueError("Only PDF files are supported")

        if self.converter is None:
            try:
                from docling.document_converter import DocumentConverter
            except ImportError as exc:
                raise RuntimeError("Docling is required to parse PDFs; install requirements.txt") from exc
            self.converter = DocumentConverter()

        try:
            result = self.converter.convert(str(path))
            document = result.document
            page_numbers = sorted(int(n) for n in document.pages)
            pages = tuple(
                ParsedPage(
                    page_number=page_no,
                    markdown=document.export_to_markdown(page_no=page_no).strip(),
                )
                for page_no in page_numbers
            )
            # Page-scoped serialization preserves tables and headings while
            # making provenance explicit. Docling's page_no is 1-based.
            markdown = "\n\n".join(
                f"<!-- source_page: {page.page_number} -->\n\n{page.markdown}"
                for page in pages if page.markdown
            )
            if not markdown.strip():
                raise ValueError("Docling returned no text for the PDF")
            logger.info("Parsed %s (%d pages, %d characters)", path.name, len(pages), len(markdown))
            return ParsedDocument(str(path), markdown, pages, len(page_numbers))
        except Exception:
            logger.exception("Failed to parse PDF %s", path)
            raise
