"""Policy-scoped semantic + BM25 retrieval, RRF fusion and reranking."""
from __future__ import annotations
from typing import Any
from langchain_core.documents import Document
from backend.app.core.retrieval.hybrid_retriever import BM25Retriever, reciprocal_rank_fusion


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
