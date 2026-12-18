"""BM25 retrieval over records loaded from the canonical Qdrant collection."""
from __future__ import annotations

import re
from typing import Any
from langchain_core.documents import Document

try:
    from rank_bm25 import BM25Okapi
except ImportError as exc:
    raise RuntimeError("Install rank-bm25 from requirements.txt") from exc


def tokenize(text: str) -> list[str]:
    """Keep alphanumeric terms, decimals, percentages, and clause tokens."""
    return re.findall(r"[a-z]+|\d+(?:[.,/]\d+)*(?:%|\b)", text.lower())


class BM25Retriever:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self.index = BM25Okapi([tokenize(d.page_content) for d in documents]) if documents else None

    def search(self, query: str, *, k: int = 20, filters: dict[str, Any] | None = None) -> list[Document]:
        if not query.strip() or not self.documents or k <= 0:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results = []
        for i in ranked:
            meta = self.documents[i].metadata
            if scores[i] <= 0 or any(meta.get(key) != value for key, value in (filters or {}).items()):
                continue
            doc = Document(page_content=self.documents[i].page_content, metadata=dict(meta))
            doc.metadata["bm25_score"] = float(scores[i])
            results.append(doc)
            if len(results) == k:
                break
        return results


def reciprocal_rank_fusion(*ranked_lists: list[Document], rrf_constant: int = 60) -> list[Document]:
    """Fuse rankings by stable chunk ID without mixing raw score scales."""
    fused: dict[str, Document] = {}
    scores: dict[str, float] = {}
    for results in ranked_lists:
        seen: set[str] = set()
        for rank, doc in enumerate(results, 1):
            chunk_id = str(doc.metadata.get("chunk_id", ""))
            if not chunk_id or chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_constant + rank)
            fused.setdefault(chunk_id, Document(page_content=doc.page_content, metadata=dict(doc.metadata)))
    output = []
    for chunk_id in sorted(scores, key=scores.get, reverse=True):
        doc = fused[chunk_id]
        doc.metadata["rrf_score"] = scores[chunk_id]
        output.append(doc)
    return output
