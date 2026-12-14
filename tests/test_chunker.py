"""Fast unit checks for stable IDs, provenance, and table integrity."""

import pytest

from backend.app.core.chunking.chunker import chunk_document


def test_heading_and_page_provenance_are_retained(metadata, make_document):
    markdown = (
        "## Waiting Period\n\n30 days for illness.\n\n"
        "<!-- source_page: 4 -->\n\nSpecific disease waiting period applies."
    )
    document = make_document(markdown, pages=[3, 4])

    chunks = chunk_document(document, metadata)

    assert [chunk.page_start for chunk in chunks] == [1, 4]
    assert [chunk.heading for chunk in chunks] == ["Waiting Period", "Waiting Period"]


def test_table_header_is_repeated_when_split(metadata, make_document):
    lines = [
        "| Benefit | Limit |",
        "|---|---|",
        f"| Room rent | {'x' * 100} |",
        f"| Ambulance | {'y' * 100} |",
    ]
    document = make_document("\n".join(lines))

    chunks = chunk_document(document, metadata, max_chars=200)

    assert len(chunks) == 2
    for chunk in chunks:
        assert "| Benefit | Limit |" in chunk.text
        assert "|---|---|" in chunk.text
    assert "Room rent" in chunks[0].text
    assert "Ambulance" in chunks[1].text


def test_chunk_ids_are_deterministic(metadata, make_document):
    document = make_document("## Cover\n\nCovered expenses.")

    first = chunk_document(document, metadata)
    second = chunk_document(document, metadata)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]


def test_chunk_ids_depend_on_document_id(metadata, make_document):
    document = make_document("## Cover\n\nCovered expenses.")
    other_metadata = metadata.model_copy(update={"document_id": "b" * 64})

    first = chunk_document(document, metadata)
    other = chunk_document(document, other_metadata)

    assert first[0].chunk_id != other[0].chunk_id


def test_heading_change_starts_a_new_chunk(metadata, make_document):
    document = make_document("## A\n\nAlpha text.\n\n## B\n\nBeta text.")

    chunks = chunk_document(document, metadata)

    assert [chunk.heading for chunk in chunks] == ["A", "B"]
    assert [chunk.text for chunk in chunks] == ["## A\nAlpha text.", "## B\nBeta text."]


def test_page_change_starts_a_new_chunk(metadata, make_document):
    markdown = "First page text.\n\n<!-- source_page: 2 -->\n\nSecond page text."
    document = make_document(markdown, pages=[1, 2])

    chunks = chunk_document(document, metadata)

    assert [chunk.page_start for chunk in chunks] == [1, 2]
    assert chunks[0].text == "First page text."
    assert chunks[1].text == "Second page text."


def test_page_marker_inside_table_keeps_page_provenance(metadata, make_document):
    markdown = "\n\n".join([
        "| Item | Limit |\n|---|---|\n| Room | Rs 1,000 |",
        "<!-- source_page: 2 -->",
        "| ICU | Rs 2,000 |",
    ])
    document = make_document(markdown, pages=[1, 2])

    chunks = chunk_document(document, metadata)

    assert [(chunk.page_start, chunk.page_end) for chunk in chunks] == [(1, 2)]
    assert "| Room | Rs 1,000 |" in chunks[0].text
    assert "| ICU | Rs 2,000 |" in chunks[0].text


def test_empty_document_produces_no_chunks(metadata, make_document):
    assert chunk_document(make_document(""), metadata) == []


@pytest.mark.parametrize("max_chars", [0, 199, -5])
def test_rejects_too_small_max_chars(metadata, make_document, max_chars):
    with pytest.raises(ValueError, match="max_chars"):
        chunk_document(make_document("text"), metadata, max_chars=max_chars)


@pytest.mark.parametrize("overlap, max_chars", [(-1, 1800), (1800, 1800), (500, 200)])
def test_rejects_invalid_overlap(metadata, make_document, overlap, max_chars):
    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_document(make_document("text"), metadata, max_chars=max_chars, overlap_chars=overlap)


def test_chunk_page_end_is_not_before_page_start(metadata, make_document):
    document = make_document("<!-- source_page: 5 -->\n\nSome clause.")

    for chunk in chunk_document(document, metadata):
        assert 1 <= chunk.page_start <= chunk.page_end
