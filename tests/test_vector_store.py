"""Local Qdrant persistence and document-scoped retrieval checks."""

import pytest

pytest.importorskip("qdrant_client")

from backend.app.database.vector_store import QdrantPolicyStore
from backend.app.domains.health.schemas import PolicyChunk, PolicyMetadata


def build_chunk(metadata, chunk_id="b" * 64, text="Specified diseases have a 24 month waiting period.", page=9):
    return PolicyChunk(
        chunk_id=chunk_id,
        document_id=metadata.document_id,
        text=text,
        heading="Waiting Period",
        page_start=page,
        page_end=page,
        metadata=metadata,
    )


def test_persisted_upsert_and_document_filter(tmp_path, metadata):
    chunk = build_chunk(metadata)
    store = QdrantPolicyStore(tmp_path, "test_policy", 3)
    store.upsert([chunk], [[1.0, 0.0, 0.0]])
    store.upsert([chunk], [[1.0, 0.0, 0.0]])
    revised = chunk.model_copy(update={
        "chunk_id": "c" * 64,
        "text": "Updated specified disease waiting period clause.",
    })
    store.upsert([revised], [[0.0, 1.0, 0.0]])
    store.close()

    reopened = QdrantPolicyStore(tmp_path, "test_policy", 3)
    try:
        results = reopened.search([0.0, 1.0, 0.0], document_id=metadata.document_id)
        assert len(results) == 1
        assert results[0].payload["page_start"] == 9
        assert results[0].payload["text"] == revised.text
        assert reopened.client.count("test_policy").count == 1
    finally:
        reopened.close()


def test_search_is_scoped_to_one_document(tmp_path, metadata):
    other_metadata = metadata.model_copy(update={"document_id": "d" * 64})
    first = build_chunk(metadata)
    second = build_chunk(other_metadata, chunk_id="e" * 64, text="Other policy clause.", page=2)

    store = QdrantPolicyStore(tmp_path, "scoped", 3)
    try:
        store.upsert([first], [[1.0, 0.0, 0.0]])
        store.upsert([second], [[1.0, 0.0, 0.0]])

        results = store.search([1.0, 0.0, 0.0], document_id=metadata.document_id)

        assert [point.payload["document_id"] for point in results] == [metadata.document_id]
    finally:
        store.close()


def test_empty_upsert_is_a_no_op(tmp_path):
    store = QdrantPolicyStore(tmp_path, "empty", 3)
    try:
        store.upsert([], [])
        assert store.client.count("empty").count == 0
    finally:
        store.close()


def test_upsert_rejects_mismatched_vectors(tmp_path, metadata):
    store = QdrantPolicyStore(tmp_path, "mismatch", 3)
    try:
        with pytest.raises(ValueError, match="exactly one vector"):
            store.upsert([build_chunk(metadata)], [])
    finally:
        store.close()


def test_upsert_rejects_mixed_documents(tmp_path, metadata):
    other_metadata = metadata.model_copy(update={"document_id": "d" * 64})
    store = QdrantPolicyStore(tmp_path, "mixed", 3)
    try:
        with pytest.raises(ValueError, match="one document_id"):
            store.upsert(
                [build_chunk(metadata), build_chunk(other_metadata, chunk_id="e" * 64)],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            )
    finally:
        store.close()


@pytest.mark.parametrize("document_id", ["", "   "])
def test_search_requires_document_id(tmp_path, document_id):
    store = QdrantPolicyStore(tmp_path, "no_scope", 3)
    try:
        with pytest.raises(ValueError, match="document_id"):
            store.search([1.0, 0.0, 0.0], document_id=document_id)
    finally:
        store.close()


def test_rejects_in_memory_path():
    with pytest.raises(ValueError, match="Persistent"):
        QdrantPolicyStore(":memory:", "memory", 3)
