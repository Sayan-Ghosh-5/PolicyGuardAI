"""Lazy cross-encoder reranker for retrieved policy chunks."""

from __future__ import annotations

from backend.app.core.retrieval.fusion import RetrievedChunk


class CrossEncoderReranker:
    """Rerank fused candidates using a local SentenceTransformers CrossEncoder."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        model=None,
    ):
        self.model_name = model_name
        self.device = device
        self._model = model

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError("sentence-transformers is required for reranking; install requirements.txt") from exc
            kwargs = {"device": self.device} if self.device else {}
            self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not candidates or top_k <= 0:
            return []
        pairs = [(query, candidate.text) for candidate in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        scored = [
            candidate.with_rerank_score(float(score))
            for candidate, score in zip(candidates, scores)
        ]
        scored.sort(key=lambda item: item.rerank_score if item.rerank_score is not None else float("-inf"), reverse=True)
        return scored[:top_k]
