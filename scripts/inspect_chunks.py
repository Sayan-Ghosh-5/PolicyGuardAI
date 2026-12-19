
from backend.app.core.chunking.chunker import InsuranceChunker

chunker = InsuranceChunker()

chunks = chunker.create_chunks(
    "data/processed/policy.md",
    {
        "domain": "health",
        "document_type": "policy_wording",
    },
)

search_terms = [
    "ambulance",
    "cataract",
    "room rent",
    "co-payment",
    "copayment",
    "schedule of benefits",
]

for term in search_terms:
    print("\n" + "=" * 80)
    print(f"SEARCHING FOR: {term.upper()}")
    print("=" * 80)

    matches = [
        chunk for chunk in chunks
        if term.lower() in chunk.page_content.lower()
    ]

    print(f"Matching chunks: {len(matches)}")

    for chunk in matches:
        print("\n" + "-" * 60)
        print("Chunk ID:", chunk.metadata["chunk_id"])
        print("Type:", chunk.metadata["content_type"])
        print("Section:", chunk.metadata["section"])
        print("Length:", len(chunk.page_content))
        print(chunk.page_content)
