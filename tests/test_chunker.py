"""Fast unit checks for stable IDs, provenance, and table integrity."""

import unittest

from backend.app.core.chunking.chunker import chunk_document
from backend.app.core.ingestion.parser import ParsedDocument, ParsedPage
from backend.app.domains.health.schemas import PolicyMetadata


class ChunkerTests(unittest.TestCase):
    def setUp(self):
        self.metadata = PolicyMetadata(
            insurer="Example Insurer", product_name="Example Health",
            source_path="policy.pdf", document_id="a" * 64,
        )

    def test_heading_and_page_provenance_are_retained(self):
        markdown = "## Waiting Period\n\n30 days for illness.\n\n<!-- source_page: 4 -->\n\nSpecific disease waiting period applies."
        document = ParsedDocument("policy.pdf", markdown, (ParsedPage(3, ""), ParsedPage(4, "")), 2)
        chunks = chunk_document(document, self.metadata)
        self.assertEqual([c.page_start for c in chunks], [1, 4])
        self.assertEqual(chunks[0].heading, "Waiting Period")
        self.assertEqual(chunks[1].heading, "Waiting Period")

    def test_table_header_is_repeated_when_split(self):
        lines = [
            "| Benefit | Limit |", "|---|---|",
            f"| Room rent | {'x' * 100} |",
            f"| Ambulance | {'y' * 100} |",
        ]
        markdown = "\n".join(lines)
        document = ParsedDocument("policy.pdf", markdown, (ParsedPage(1, markdown),), 1)
        chunks = chunk_document(document, self.metadata, max_chars=200)
        self.assertEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertIn("| Benefit | Limit |", chunk.text)
            self.assertIn("|---|---|", chunk.text)
        self.assertIn("Room rent", chunks[0].text)
        self.assertIn("Ambulance", chunks[1].text)

    def test_chunk_ids_are_deterministic(self):
        document = ParsedDocument("policy.pdf", "## Cover\n\nCovered expenses.", (ParsedPage(1, ""),), 1)
        first = chunk_document(document, self.metadata)
        second = chunk_document(document, self.metadata)
        self.assertEqual([c.chunk_id for c in first], [c.chunk_id for c in second])


if __name__ == "__main__":
    unittest.main()
