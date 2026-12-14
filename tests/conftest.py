"""Shared pytest fixtures for the PolicyGuard test suite."""

import pytest

from backend.app.core.ingestion.parser import ParsedDocument, ParsedPage
from backend.app.domains.health.schemas import PolicyMetadata


@pytest.fixture
def metadata():
    """Valid policy metadata used by chunker and store tests."""
    return PolicyMetadata(
        insurer="Example Insurer",
        product_name="Example Health",
        source_path="policy.pdf",
        document_id="a" * 64,
    )


@pytest.fixture
def make_document():
    """Build a ParsedDocument from Markdown plus an optional page list."""

    def _make(markdown: str, pages: list[int] | None = None) -> ParsedDocument:
        page_numbers = pages or [1]
        return ParsedDocument(
            source_path="policy.pdf",
            markdown=markdown,
            pages=tuple(ParsedPage(number, "") for number in page_numbers),
            page_count=len(page_numbers),
        )

    return _make
