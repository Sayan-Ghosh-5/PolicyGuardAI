"""CLI wiring checks for the ingest and search scripts."""

import hashlib
from types import SimpleNamespace

import pytest

from backend.app.core.ingestion.parser import ParsedDocument, ParsedPage
from scripts import ingest_documents, search_policy


def test_ingest_parser_defaults():
    args = ingest_documents.build_parser().parse_args(
        ["policy.pdf", "--insurer", "Example Insurer", "--product", "Example Health"]
    )

    assert args.pdf == "policy.pdf"
    assert args.qdrant_path == "data/qdrant"
    assert args.collection == "health_policies"
    assert args.model == "BAAI/bge-small-en-v1.5"
    assert args.max_chars == 1800
    assert args.version is None
    assert args.effective_date is None


@pytest.mark.parametrize("flag", ["--insurer", "--product"])
def test_ingest_parser_requires_identity_flags(flag):
    argv = ["policy.pdf", "--insurer", "Example Insurer", "--product", "Example Health"]
    index = argv.index(flag)
    del argv[index:index + 2]

    with pytest.raises(SystemExit):
        ingest_documents.build_parser().parse_args(argv)


def test_ingest_main_wires_components(tmp_path, monkeypatch):
    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(b"fake pdf bytes")
    segments = []

    class FakeParser:
        def parse_pdf(self, path):
            return ParsedDocument(
                str(path),
                "## Cover\n\nCovered expenses.",
                (ParsedPage(1, "Covered expenses."),),
                1,
            )

    class FakeEmbedder:
        dimension = 3

        def __init__(self, model):
            self.model = model

        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

    class FakeStore:
        def __init__(self, path, collection, vector_size):
            segments.append(("open", str(path), collection, vector_size))
            self.closed = False

        def upsert(self, chunks, vectors):
            segments.append(("upsert", chunks, vectors))

        def close(self):
            self.closed = True

    monkeypatch.setattr(ingest_documents, "InsurancePDFParser", FakeParser)
    monkeypatch.setattr(ingest_documents, "LocalEmbedder", FakeEmbedder)
    monkeypatch.setattr(ingest_documents, "QdrantPolicyStore", FakeStore)
    monkeypatch.setattr(
        "sys.argv",
        ["ingest_documents.py", str(pdf), "--insurer", "Example", "--product", "Health"],
    )

    ingest_documents.main()

    chunks, vectors = segments[1][1], segments[1][2]
    assert len(chunks) == len(vectors) == 1
    assert chunks[0].metadata.document_id == hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert chunks[0].metadata.insurer == "Example"
    assert segments[0][2:] == ("health_policies", 3)


def test_ingest_main_fails_when_no_chunks(tmp_path, monkeypatch):
    pdf = tmp_path / "policy.pdf"
    pdf.write_bytes(b"fake pdf bytes")
    monkeypatch.setattr(
        ingest_documents,
        "InsurancePDFParser",
        lambda: SimpleNamespace(
            parse_pdf=lambda path: ParsedDocument(str(path), "", (), 0)
        ),
    )
    monkeypatch.setattr("sys.argv", ["ingest_documents.py", str(pdf), "--insurer", "A", "--product", "B"])

    with pytest.raises(RuntimeError, match="No indexable chunks"):
        ingest_documents.main()


def test_search_main_prints_hits_with_provenance(monkeypatch, capsys):
    calls = []

    class FakeEmbedder:
        dimension = 3

        def __init__(self, model):
            self.model = model

        def embed_query(self, text):
            calls.append(("query", text))
            return [1.0, 0.0, 0.0]

    class FakeStore:
        def __init__(self, path, collection, vector_size):
            pass

        def search(self, vector, limit, *, document_id):
            calls.append(("search", vector, limit, document_id))
            return [
                SimpleNamespace(
                    score=0.912,
                    payload={
                        "product_name": "Example Health",
                        "page_start": 3,
                        "page_end": 4,
                        "heading": "Waiting Period",
                        "text": "Specified disease waiting period is 24 months.",
                        "source_path": "policy.pdf",
                    },
                )
            ]

        def close(self):
            calls.append(("close",))

    monkeypatch.setattr(search_policy, "LocalEmbedder", FakeEmbedder)
    monkeypatch.setattr(search_policy, "QdrantPolicyStore", FakeStore)
    monkeypatch.setattr(
        "sys.argv",
        ["search_policy.py", "waiting period", "--document-id", "abc123"],
    )

    search_policy.main()

    out = capsys.readouterr().out
    assert "[0.912] Example Health | pages 3-4 | Waiting Period" in out
    assert "Specified disease waiting period is 24 months." in out
    assert "Source: policy.pdf" in out
    assert ("search", [1.0, 0.0, 0.0], 5, "abc123") in calls
    assert calls[-1] == ("close",)


def test_search_main_requires_document_id(monkeypatch):
    monkeypatch.setattr("sys.argv", ["search_policy.py", "waiting period"])

    with pytest.raises(SystemExit):
        search_policy.main()
