"""Persistent local Qdrant collection for health policy clauses."""

from __future__ import annotations

import logging
from pathlib import Path
from uuid import UUID

from backend.app.domains.health.schemas import PolicyChunk

logger = logging.getLogger(__name__)


class QdrantPolicyStore:
    def __init__(self, path: str | Path = "data/qdrant", collection: str = "health_policies", vector_size: int = 384):
        if str(path) == ":memory:":
            raise ValueError("Persistent Qdrant path is required")
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise RuntimeError("qdrant-client is required; install requirements.txt") from exc
        self._models = models
        self.path = Path(path).expanduser().resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.collection = collection
        self.client = QdrantClient(path=str(self.path))
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection_name=collection,
                vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
            )

    def upsert(self, chunks: list[PolicyChunk], vectors: list[list[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("Each chunk must have exactly one vector")
        if not chunks:
            return
        points = []
        for chunk, vector in zip(chunks, vectors):
            point_id = str(UUID(chunk.chunk_id[:32]))
            points.append(self._models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "text": chunk.text,
                    "heading": chunk.heading,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    **chunk.metadata.model_dump(mode="json"),
                },
            ))
        document_id = chunks[0].document_id
        if any(chunk.document_id != document_id for chunk in chunks):
            raise ValueError("A single upsert batch must contain one document_id")

        expected_ids = {str(point.id) for point in points}
        self.client.upsert(collection_name=self.collection, points=points, wait=True)

        # A changed parser/chunker may yield different stable IDs on a later
        # ingestion. Keep the document's index in sync and discard stale chunks.
        query_filter = self._models.Filter(must=[
            self._models.FieldCondition(key="document_id", match=self._models.MatchValue(value=document_id))
        ])
        stale_ids = []
        offset = None
        while True:
            existing, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale_ids.extend(str(point.id) for point in existing if str(point.id) not in expected_ids)
            if offset is None:
                break
        if stale_ids:
            self.client.delete(
                collection_name=self.collection,
                points_selector=self._models.PointIdsList(points=stale_ids),
                wait=True,
            )
            logger.info("Removed %d stale chunks for document %s", len(stale_ids), document_id)
        logger.info("Upserted %d chunks into %s", len(points), self.collection)

    def _build_filter(
        self,
        *,
        document_id: str,
        insurer: str | None = None,
        product_name: str | None = None,
        heading: str | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
    ):
        if not document_id.strip():
            raise ValueError("Search must be scoped to one policy document_id")
        conditions = [
            self._models.FieldCondition(key="document_id", match=self._models.MatchValue(value=document_id))
        ]
        for key, value in (("insurer", insurer), ("product_name", product_name), ("heading", heading)):
            if value is not None and value.strip():
                conditions.append(
                    self._models.FieldCondition(key=key, match=self._models.MatchValue(value=value.strip()))
                )
        if page_min is not None:
            conditions.append(
                self._models.FieldCondition(key="page_end", range=self._models.Range(gte=page_min))
            )
        if page_max is not None:
            conditions.append(
                self._models.FieldCondition(key="page_start", range=self._models.Range(lte=page_max))
            )
        return self._models.Filter(must=conditions)

    def fetch_chunks(
        self,
        *,
        document_id: str,
        insurer: str | None = None,
        product_name: str | None = None,
        heading: str | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
    ) -> list[dict]:
        query_filter = self._build_filter(
            document_id=document_id,
            insurer=insurer,
            product_name=product_name,
            heading=heading,
            page_min=page_min,
            page_max=page_max,
        )
        payloads: list[dict] = []
        offset = None
        while True:
            points, offset = self.client.scroll(
                collection_name=self.collection,
                scroll_filter=query_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            payloads.extend(point.payload for point in points if point.payload)
            if offset is None:
                break
        return payloads

    def search(
        self,
        vector: list[float],
        limit: int = 5,
        *,
        document_id: str,
        insurer: str | None = None,
        product_name: str | None = None,
        heading: str | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
    ):
        query_filter = self._build_filter(
            document_id=document_id,
            insurer=insurer,
            product_name=product_name,
            heading=heading,
            page_min=page_min,
            page_max=page_max,
        )
        response = self.client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return response.points

    def close(self) -> None:
        self.client.close()
