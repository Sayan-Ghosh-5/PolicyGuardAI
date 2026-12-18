"""Policy-scoped semantic + BM25 retrieval, RRF fusion and reranking."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from backend.app.core.chunking.chunker import chunk_document
from backend.app.core.embeddings.embedder import LocalEmbedder
from backend.app.core.ingestion.parser import ParsedDocument, ParsedPage
from backend.app.core.retrieval.bm25 import BM25Retriever as PayloadBM25Retriever
from backend.app.core.retrieval.bm25 import RankedHit
from backend.app.core.retrieval.fusion import reciprocal_rank_fusion as fuse_rrf
from backend.app.core.retrieval.hybrid_retriever import BM25Retriever, reciprocal_rank_fusion
from backend.app.core.retrieval.reranker import CrossEncoderReranker
from backend.app.domains.health.schemas import PolicyMetadata

logger = logging.getLogger(__name__)


class HybridRetrievalPipeline:
    def __init__(self, store, embedder, reranker, *, bm25: BM25Retriever | None = None,
                 semantic_k: int = 20, keyword_k: int = 20, final_k: int = 5):
        self.store, self.embedder, self.reranker, self.bm25 = store, embedder, reranker, bm25
        self.semantic_k, self.keyword_k, self.final_k = semantic_k, keyword_k, final_k

    @staticmethod
    def _matches(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
        return all(metadata.get(key) == value for key, value in filters.items())

    def retrieve(self, query: str, *, filters: dict[str, Any], final_k: int | None = None) -> dict[str, list[Document]]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not filters or not (filters.get("document_id") or filters.get("product_name")):
            raise ValueError("Select a policy using document_id or product_name to prevent cross-policy retrieval")
        semantic = self.store.search(self.embedder.embed_query(query), self.semantic_k,
                                     document_id=filters["document_id"])
        semantic_docs = []
        for hit in semantic:
            payload = hit.payload or {}
            metadata = {k: v for k, v in payload.items() if k != "text"}
            metadata["semantic_score"] = float(hit.score)
            if self._matches(metadata, filters):
                semantic_docs.append(Document(page_content=payload.get("text", ""), metadata=metadata))
        keyword = self.bm25.search(query, k=self.keyword_k, filters=filters) if self.bm25 else []
        fused = reciprocal_rank_fusion(semantic_docs, keyword)
        final = self.reranker.rerank(query, fused, k=final_k or self.final_k)
        return {"semantic": semantic_docs, "bm25": keyword, "rrf": fused, "final": final}


class InsuranceRetrievalPipeline:
    """Self-contained hybrid retrieval pipeline over a parsed policy Markdown file."""

    def __init__(
        self,
        markdown_path: str | Path,
        metadata: dict[str, Any] | None = None,
        *,
        embedder: LocalEmbedder | None = None,
        reranker: CrossEncoderReranker | None = None,
        max_chars: int = 1800,
        top_k: int = 5,
        candidate_k: int = 30,
    ):
        path = Path(markdown_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Markdown file not found: {path}")

        raw_text = path.read_text(encoding="utf-8")
        meta = metadata or {}
        document_id = meta.get("document_id") or hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
        policy_meta = PolicyMetadata(
            domain=meta.get("domain", "health"),
            insurer=meta.get("insurer") or meta.get("company_name") or "Unknown Insurer",
            product_name=meta.get("product_name") or meta.get("plan_name") or "Unknown Plan",
            policy_version=meta.get("policy_version") or meta.get("document_version"),
            source_path=str(path),
            document_id=document_id,
        )

        parsed = ParsedDocument(
            source_path=str(path),
            markdown=raw_text,
            pages=(ParsedPage(page_number=1, markdown=raw_text),),
            page_count=1,
        )
        self.chunks = chunk_document(parsed, policy_meta, max_chars=max_chars)
        self.payloads = [
            {
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "text": c.text,
                "heading": c.heading,
                "section": c.heading,
                "page_start": c.page_start,
                "page_end": c.page_end,
                **c.metadata.model_dump(mode="json"),
            }
            for c in self.chunks
        ]

        self.embedder = embedder or LocalEmbedder()
        self.reranker = reranker or CrossEncoderReranker()
        self.top_k = top_k
        self.candidate_k = candidate_k
        self._vectors = self.embedder.embed_documents([p["text"] for p in self.payloads])
        self._bm25 = PayloadBM25Retriever(self.payloads)

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def search(self, query: str, *, top_k: int | None = None) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        limit = top_k or self.top_k
        fetch_k = max(self.candidate_k, limit)

        q_vec = self.embedder.embed_query(query)
        scored_vec = sorted(
            (
                RankedHit(
                    chunk_id=p["chunk_id"],
                    score=self._dot(q_vec, vec),
                    payload=p,
                )
                for p, vec in zip(self.payloads, self._vectors)
            ),
            key=lambda h: h.score,
            reverse=True,
        )[:fetch_k]

        bm25_hits = self._bm25.search(query, limit=fetch_k)
        fused = fuse_rrf(vector_hits=scored_vec, bm25_hits=bm25_hits, limit=fetch_k)

        try:
            ranked = self.reranker.rerank(query, fused, top_k=limit)
        except Exception as exc:
            logger.warning("Cross-encoder reranking unavailable (%s); using RRF scores.", exc)
            ranked = fused[:limit]

        results: list[dict[str, Any]] = []
        for item in ranked:
            doc = Document(
                page_content=item.text,
                metadata={
                    **{k: v for k, v in item.payload.items() if k != "text"},
                    "section": item.heading,
                    "rrf_score": item.rrf_score,
                    "vector_score": item.vector_score,
                    "bm25_score": item.bm25_score,
                },
            )
            score = item.rerank_score if item.rerank_score is not None else item.rrf_score
            results.append({"document": doc, "rerank_score": score})
        return results
