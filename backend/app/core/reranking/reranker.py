"""Cross-encoder relevance reranking; scores are not coverage probabilities."""
from __future__ import annotations
from langchain_core.documents import Document


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", model=None):
        self.model_name = model_name
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def rerank(self, query: str, documents: list[Document], *, k: int = 5) -> list[Document]:
        if not query.strip() or not documents or k <= 0:
            return []
        scores = self.model.predict([(query, d.page_content) for d in documents])
        ranked = sorted(zip(documents, scores), key=lambda item: float(item[1]), reverse=True)[:k]
        output = []
        for doc, score in ranked:
            clone = Document(page_content=doc.page_content, metadata=dict(doc.metadata))
            clone.metadata["rerank_score"] = float(score)
            output.append(clone)
        return output
