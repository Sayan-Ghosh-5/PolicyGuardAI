"""Parse one official policy PDF, chunk it, embed it, and index it locally."""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import date
from pathlib import Path
import sys

# Running a file under scripts/ places that directory first on sys.path, not
# the project root. Add the root so `python scripts/ingest_documents.py` works.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.chunking.chunker import chunk_document
from backend.app.core.embeddings.embedder import LocalEmbedder
from backend.app.core.ingestion.parser import InsurancePDFParser
from backend.app.database.vector_store import QdrantPolicyStore
from backend.app.domains.health.schemas import PolicyMetadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", default="data/raw/health/your_policy.pdf")
    parser.add_argument("--insurer", required=True)
    parser.add_argument("--product", required=True)
    parser.add_argument("--version")
    parser.add_argument("--effective-date", type=date.fromisoformat)
    parser.add_argument("--qdrant-path", default="data/qdrant")
    parser.add_argument("--collection", default="health_policies")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--max-chars", type=int, default=1800)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pdf = Path(args.pdf).expanduser().resolve()
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    metadata = PolicyMetadata(
        insurer=args.insurer,
        product_name=args.product,
        policy_version=args.version,
        effective_date=args.effective_date,
        source_path=str(pdf),
        document_id=digest,
    )
    parsed = InsurancePDFParser().parse_pdf(pdf)
    chunks = chunk_document(parsed, metadata, max_chars=args.max_chars)
    if not chunks:
        raise RuntimeError("No indexable chunks were produced")
    embedder = LocalEmbedder(args.model)
    vectors = embedder.embed_documents([chunk.text for chunk in chunks])
    store = QdrantPolicyStore(args.qdrant_path, args.collection, embedder.dimension)
    try:
        store.upsert(chunks, vectors)
    finally:
        store.close()
    logging.info(
        "Indexed %d chunks from %s (%d PDF pages); document_id=%s",
        len(chunks), pdf, parsed.page_count, metadata.document_id,
    )


if __name__ == "__main__":
    main()
