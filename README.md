# PolicyGuard AI — Phase 1

Phase 1 ingests a health policy PDF, keeps page provenance, chunks policy text
without dropping Markdown table headers, creates local BGE embeddings, and
indexes the chunks in persistent local Qdrant storage.

## Setup

Use Python 3.11 or newer. Create and activate a virtual environment, then run:

```powershell
python -m pip install -r requirements.txt
```

The first BGE model use downloads `BAAI/bge-small-en-v1.5` into the local
Sentence Transformers cache. Docling may also download OCR/layout models the
first time it processes a PDF.

## Ingest a policy

```powershell
python scripts/ingest_documents.py data/raw/health/your_policy.pdf `
  --insurer "HDFC ERGO General Insurance Company Limited" `
  --product "Optima Plus"
```

The ingestion command prints the stable document ID in its logs. Supply the
policy version and effective date when they are known; the system does not
guess missing version data. Re-ingesting identical PDF bytes creates the same
document and chunk IDs, so Qdrant upserts replace the same points instead of
creating duplicates. The Qdrant database is stored under `data/qdrant/`.

## Search one policy version

```powershell
python scripts/search_policy.py "What is the waiting period for a specified disease?" `
  --document-id <sha256-from-ingestion>
```

Search requires a document ID so that clauses from different policy versions
are not mixed. Each result includes its source path and inclusive PDF page range.

## Checks

```powershell
python -m pytest -v
```

The tests are pytest functions in `tests/`. The parser tests use a fake Docling
converter, and the embedder tests use a fake model, so neither downloads models.
The vector store tests use a temporary local Qdrant directory.
