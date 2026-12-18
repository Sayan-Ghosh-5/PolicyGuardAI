"""Reciprocal Rank Fusion (RRF) for combining ranked retrieval lists."""

from __future__ import annotations

from dataclasses import dataclass, replace

from backend.app.core.retrieval.bm25 import RankedHit


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    heading: str
    page_start: int
    page_end: int
    payload: dict
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None

    def with_rerank_score(self, score: float) -> RetrievedChunk:
        return replace(self, rerank_score=score)


def reciprocal_rank_fusion(
    *,
    vector_hits: list[RankedHit],
    bm25_hits: list[RankedHit],
    k: int = 60,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse vector and BM25 ranked lists using Reciprocal Rank Fusion."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive")

    fused_scores: dict[str, float] = {}
    payloads: dict[str, dict] = {}
    vector_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
        payloads.setdefault(hit.chunk_id, hit.payload)
        vector_scores[hit.chunk_id] = hit.score

    for rank, hit in enumerate(bm25_hits, start=1):
        fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + 1.0 / (k + rank)
        payloads.setdefault(hit.chunk_id, hit.payload)
        bm25_scores[hit.chunk_id] = hit.score

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    if limit is not None:
        ordered = ordered[:limit]

    results: list[RetrievedChunk] = []
    for chunk_id, rrf_score in ordered:
        payload = payloads[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=str(payload.get("text", "")),
                heading=str(payload.get("heading", "")),
                page_start=int(payload.get("page_start", 1)),
                page_end=int(payload.get("page_end", 1)),
                payload=payload,
                vector_score=vector_scores.get(chunk_id),
                bm25_score=bm25_scores.get(chunk_id),
                rrf_score=rrf_score,
            )
        )
    return results
