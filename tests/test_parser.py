"""Parser tests use a fake Docling converter and do not require model assets."""

import pytest

from backend.app.core.ingestion.parser import InsurancePDFParser


class FakeDocument:
    pages = {1: object(), 2: object()}

    def export_to_markdown(self, page_no=None):
        return {
            1: "## Benefits\n\n| Item | Limit |\n|---|---|\n| Ambulance | Rs 2,000 |",
            2: "Waiting period: 30 days",
        }[page_no]


class FakeResult:
    document = FakeDocument()


class FakeConverter:
    def convert(self, path):
        return FakeResult()


def test_preserves_actual_page_numbers_and_tables(tmp_path):
    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(b"fake pdf")

    parsed = InsurancePDFParser(FakeConverter()).parse_pdf(pdf)

    assert parsed.page_count == 2
    assert [page.page_number for page in parsed.pages] == [1, 2]
    assert "<!-- source_page: 2 -->" in parsed.markdown
    assert "| Ambulance | Rs 2,000 |" in parsed.markdown
    assert parsed.source_path == str(pdf.resolve())


def test_accepts_upper_case_pdf_suffix(tmp_path):
    pdf = tmp_path / "policy.PDF"
    pdf.write_bytes(b"fake pdf")

    parsed = InsurancePDFParser(FakeConverter()).parse_pdf(pdf)

    assert parsed.page_count == 2


def test_rejects_non_pdf(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("x")

    with pytest.raises(ValueError, match="Only PDF files"):
        InsurancePDFParser(FakeConverter()).parse_pdf(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        InsurancePDFParser(FakeConverter()).parse_pdf(tmp_path / "missing.pdf")


def test_empty_document_text_raises(tmp_path):
    class EmptyDocument:
        pages = {}

        def export_to_markdown(self, page_no=None):
            return ""

    class EmptyConverter:
        def convert(self, path):
            class Result:
                document = EmptyDocument()

            return Result()

    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"fake pdf")

    with pytest.raises(ValueError, match="no text"):
        InsurancePDFParser(EmptyConverter()).parse_pdf(pdf)


def test_converter_failure_propagates(tmp_path):
    class BrokenConverter:
        def convert(self, path):
            raise RuntimeError("bad layout model")

    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(b"fake pdf")

    with pytest.raises(RuntimeError, match="bad layout model"):
        InsurancePDFParser(BrokenConverter()).parse_pdf(pdf)
