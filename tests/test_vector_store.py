"""Local Qdrant persistence and document-scoped retrieval checks."""

import tempfile
import unittest

try:
    import qdrant_client  # noqa: F401
except ImportError:
    qdrant_client = None

from backend.app.database.vector_store import QdrantPolicyStore
from backend.app.domains.health.schemas import PolicyChunk, PolicyMetadata


@unittest.skipIf(qdrant_client is None, "qdrant-client is not installed")
class QdrantStoreTests(unittest.TestCase):
    def test_persisted_upsert_and_document_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = PolicyMetadata(
                insurer="Example Insurer", product_name="Example Health",
                source_path="policy.pdf", document_id="a" * 64,
            )
            chunk = PolicyChunk(
                chunk_id="b" * 64, document_id=metadata.document_id,
                text="Specified diseases have a 24 month waiting period.",
                heading="Waiting Period", page_start=9, page_end=9,
                metadata=metadata,
            )
            store = QdrantPolicyStore(directory, "test_policy", 3)
            store.upsert([chunk], [[1.0, 0.0, 0.0]])
            store.upsert([chunk], [[1.0, 0.0, 0.0]])
            revised_chunk = chunk.model_copy(update={
                "chunk_id": "c" * 64,
                "text": "Updated specified disease waiting period clause.",
            })
            store.upsert([revised_chunk], [[0.0, 1.0, 0.0]])
            store.close()

            reopened = QdrantPolicyStore(directory, "test_policy", 3)
            try:
                results = reopened.search([0.0, 1.0, 0.0], document_id=metadata.document_id)
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0].payload["page_start"], 9)
                self.assertEqual(results[0].payload["text"], revised_chunk.text)
                self.assertEqual(reopened.client.count("test_policy").count, 1)
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
