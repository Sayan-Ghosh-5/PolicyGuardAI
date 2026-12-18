"""Hybrid vector + BM25 retrieval with RRF, metadata filtering, and reranking."""

from __future__ import annotations

from backend.app.core.retrieval.bm25 import BM25Retriever, RankedHit
from backend.app.core.retrieval.fusion import RetrievedChunk, reciprocal_rank_fusion
from backend.app.core.retrieval.reranker import CrossEncoderReranker
from backend.app.database.vector_store import QdrantPolicyStore


class HybridRetriever:
    """Combine dense Qdrant search and BM25 lexical search with RRF and reranking."""

    def __init__(
        self,
        store: QdrantPolicyStore,
        embedder,
        reranker: CrossEncoderReranker | None = None,
        *,
        rrf_k: int = 60,
    ):
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        *,
        document_id: str,
        limit: int = 5,
        candidate_k: int = 20,
        insurer: str | None = None,
        product_name: str | None = None,
        heading: str | None = None,
        page_min: int | None = None,
        page_max: int | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if limit <= 0:
            return []

        filter_kwargs = {
            "document_id": document_id,
            "insurer": insurer,
            "product_name": product_name,
            "heading": heading,
            "page_min": page_min,
            "page_max": page_max,
        }
        fetch_k = max(candidate_k, limit)

        query_vector = self.embedder.embed_query(query)
        raw_vector_hits = self.store.search(query_vector, limit=fetch_k, **filter_kwargs)
        vector_hits = [
            RankedHit(
                chunk_id=str(point.payload["chunk_id"]),
                score=float(point.score),
                payload=point.payload,
            )
            for point in raw_vector_hits
            if point.payload
        ]

        filtered_payloads = self.store.fetch_chunks(**filter_kwargs)
        bm25_hits = BM25Retriever(filtered_payloads).search(query, limit=fetch_k)

        fused = reciprocal_rank_fusion(
            vector_hits=vector_hits,
            bm25_hits=bm25_hits,
            k=self.rrf_k,
            limit=fetch_k if (use_reranker and self.reranker is not None) else limit,
        )

        if use_reranker and self.reranker is not None:
            return self.reranker.rerank(query, fused, top_k=limit)
        return fused[:limit]
