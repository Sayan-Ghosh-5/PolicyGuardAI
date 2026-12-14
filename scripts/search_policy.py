"""Search the persistent policy index with a natural-language question."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.embeddings.embedder import LocalEmbedder
from backend.app.database.vector_store import QdrantPolicyStore


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument("--qdrant-path", default="data/qdrant")
    parser.add_argument("--collection", default="health_policies")
    parser.add_argument("--document-id", required=True, help="SHA-256 document ID shown by ingestion")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()
    embedder = LocalEmbedder(args.model)
    store = QdrantPolicyStore(args.qdrant_path, args.collection, embedder.dimension)
    try:
        results = store.search(embedder.embed_query(args.query), args.limit, document_id=args.document_id)
        for hit in results:
            payload = hit.payload or {}
            print(f"[{hit.score:.3f}] {payload.get('product_name')} | pages {payload.get('page_start')}-{payload.get('page_end')} | {payload.get('heading')}")
            print(payload.get("text", ""), "\n")
            print(f"Source: {payload.get('source_path')}\n")
    finally:
        store.close()


if __name__ == "__main__":
    main()
