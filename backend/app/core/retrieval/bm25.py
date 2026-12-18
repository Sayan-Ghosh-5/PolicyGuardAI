"""BM25 lexical retrieval over stored policy chunk payloads."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving hyphenated policy codes and numbers."""
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class RankedHit:
    chunk_id: str
    score: float
    payload: dict


class BM25Retriever:
    """In-memory BM25Okapi index built from Qdrant chunk payloads."""

    def __init__(self, payloads: list[dict]):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError("rank-bm25 is required for BM25 retrieval; install requirements.txt") from exc

        self.payloads = payloads
        self._corpus = [
            tokenize(f"{p.get('heading', '')}\n{p.get('text', '')}")
            for p in payloads
        ]
        self._bm25 = BM25Okapi(self._corpus) if any(self._corpus) else None

    def search(self, query: str, limit: int = 10) -> list[RankedHit]:
        if not query.strip():
            raise ValueError("Query cannot be empty")
        if not self.payloads or self._bm25 is None or limit <= 0:
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(
            (
                RankedHit(
                    chunk_id=str(payload["chunk_id"]),
                    score=float(score),
                    payload=payload,
                )
                for payload, score in zip(self.payloads, scores)
                if score > 0.0
            ),
            key=lambda hit: hit.score,
            reverse=True,
        )
        return ranked[:limit]
