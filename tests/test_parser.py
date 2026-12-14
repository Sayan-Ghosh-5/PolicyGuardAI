"""Parser tests use a fake Docling converter and do not require model assets."""

import tempfile
import unittest
from pathlib import Path

from backend.app.core.ingestion.parser import InsurancePDFParser


class FakeDocument:
    pages = {1: object(), 2: object()}

    def export_to_markdown(self, page_no=None):
        return {1: "## Benefits\n\n| Item | Limit |\n|---|---|\n| Ambulance | Rs 2,000 |", 2: "Waiting period: 30 days"}[page_no]


class FakeResult:
    document = FakeDocument()


class FakeConverter:
    def convert(self, path):
        return FakeResult()


class ParserTests(unittest.TestCase):
    def test_preserves_actual_page_numbers_and_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "policy.pdf"
            pdf.write_bytes(b"fake pdf")
            parsed = InsurancePDFParser(FakeConverter()).parse_pdf(pdf)
        self.assertEqual(parsed.page_count, 2)
        self.assertEqual([p.page_number for p in parsed.pages], [1, 2])
        self.assertIn("<!-- source_page: 2 -->", parsed.markdown)
        self.assertIn("| Ambulance | Rs 2,000 |", parsed.markdown)

    def test_rejects_non_pdf(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.txt"
            path.write_text("x")
            with self.assertRaises(ValueError):
                InsurancePDFParser(FakeConverter()).parse_pdf(path)


if __name__ == "__main__":
    unittest.main()
