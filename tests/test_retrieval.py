"""Unit tests for Phase 3 hybrid retrieval, BM25, RRF, reranking, and metadata filters."""

from __future__ import annotations

import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("rank_bm25")

from backend.app.core.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    HybridRetriever,
    RankedHit,
    reciprocal_rank_fusion,
)
from backend.app.database.vector_store import QdrantPolicyStore
from backend.app.domains.health.schemas import PolicyChunk, PolicyMetadata


class _FakeEmbedder:
    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        if "waiting" in lowered or "pre-existing" in lowered:
            return [1.0, 0.0, 0.0]
        if "maternity" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class _FakeCrossEncoder:
    def predict(self, pairs: list[tuple[str, str]], show_progress_bar: bool = False) -> list[float]:
        scores: list[float] = []
        for query, text in pairs:
            q_terms = set(query.lower().split())
            t_terms = set(text.lower().split())
            scores.append(float(len(q_terms & t_terms)))
        return scores


def _make_metadata(doc_id: str = "a" * 64, insurer: str = "HDFC ERGO", product: str = "Optima Plus") -> PolicyMetadata:
    return PolicyMetadata(
        insurer=insurer,
        product_name=product,
        source_path="data/raw/health/your_policy.pdf",
        document_id=doc_id,
    )


def _make_chunk(
    metadata: PolicyMetadata,
    *,
    chunk_id: str,
    text: str,
    heading: str,
    page: int,
) -> PolicyChunk:
    return PolicyChunk(
        chunk_id=chunk_id,
        document_id=metadata.document_id,
        text=text,
        heading=heading,
        page_start=page,
        page_end=page,
        metadata=metadata,
    )


def test_bm25_ranks_exact_policy_codes_and_terms():
    payloads = [
        {"chunk_id": "1", "heading": "Waiting Period", "text": "36 months waiting period for Excl01 pre-existing disease."},
        {"chunk_id": "2", "heading": "Maternity", "text": "Maternity expenses are covered after 24 months."},
        {"chunk_id": "3", "heading": "General", "text": "Grace period for renewal is 30 days."},
    ]
    hits = BM25Retriever(payloads).search("Excl01 pre-existing waiting period", limit=2)
    assert hits
    assert hits[0].chunk_id == "1"


def test_reciprocal_rank_fusion_combines_vector_and_bm25():
    p1 = {"chunk_id": "c1", "text": "alpha", "heading": "H1", "page_start": 1, "page_end": 1}
    p2 = {"chunk_id": "c2", "text": "beta", "heading": "H2", "page_start": 2, "page_end": 2}
    p3 = {"chunk_id": "c3", "text": "gamma", "heading": "H3", "page_start": 3, "page_end": 3}

    fused = reciprocal_rank_fusion(
        vector_hits=[RankedHit("c2", 0.9, p2), RankedHit("c1", 0.8, p1)],
        bm25_hits=[RankedHit("c1", 5.0, p1), RankedHit("c3", 3.0, p3)],
        k=60,
    )
    assert [item.chunk_id for item in fused] == ["c1", "c2", "c3"]
    assert fused[0].vector_score == 0.8
    assert fused[0].bm25_score == 5.0


def test_cross_encoder_reranker_reorders_candidates():
    p1 = {"chunk_id": "c1", "text": "grace period renewal", "heading": "General", "page_start": 1, "page_end": 1}
    p2 = {"chunk_id": "c2", "text": "pre-existing disease waiting period 36 months", "heading": "PED", "page_start": 10, "page_end": 10}
    fused = reciprocal_rank_fusion(
        vector_hits=[RankedHit("c1", 0.9, p1), RankedHit("c2", 0.8, p2)],
        bm25_hits=[],
    )
    reranked = CrossEncoderReranker(model=_FakeCrossEncoder()).rerank(
        "pre-existing disease waiting period",
        fused,
        top_k=2,
    )
    assert [item.chunk_id for item in reranked] == ["c2", "c1"]
    assert reranked[0].rerank_score > reranked[1].rerank_score


def test_hybrid_retriever_with_metadata_filtering(tmp_path):
    meta = _make_metadata()
    chunks = [
        _make_chunk(meta, chunk_id="1" * 64, text="Pre-existing diseases have 36 months waiting period.", heading="Waiting Period", page=10),
        _make_chunk(meta, chunk_id="2" * 64, text="Maternity expenses are excluded unless opted.", heading="Exclusions", page=12),
        _make_chunk(meta, chunk_id="3" * 64, text="Claim delay interest is 2% above bank rate.", heading="Claims", page=24),
    ]
    vectors = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    store = QdrantPolicyStore(tmp_path, "hybrid_test", 3)
    try:
        store.upsert(chunks, vectors)
        retriever = HybridRetriever(
            store=store,
            embedder=_FakeEmbedder(),
            reranker=CrossEncoderReranker(model=_FakeCrossEncoder()),
        )

        results = retriever.retrieve(
            "What is the waiting period for pre-existing diseases?",
            document_id=meta.document_id,
            heading="Waiting Period",
            page_min=9,
            page_max=11,
            limit=3,
        )
        assert len(results) == 1
        assert results[0].chunk_id == "1" * 64
        assert results[0].rerank_score is not None
    finally:
        store.close()
