
from backend.app.core.retrieval.retrieval_pipeline import (
    InsuranceRetrievalPipeline,
)


metadata = {
    "domain": "health",
    "company_name": "REPLACE_WITH_INSURER",
    "plan_name": "REPLACE_WITH_PLAN",
    "document_type": "policy_wording",
    "document_version": "REPLACE_WITH_VERSION",
}

pipeline = InsuranceRetrievalPipeline(
    markdown_path="data/processed/policy.md",
    metadata=metadata,
)

test_questions = [
    "What is the waiting period for pre-existing diseases?",
    "What is the waiting period for cataract surgery?",
    "Is there any limit on room rent or room category?",
    "Does the insured have to pay a percentage of the claim?",
    "What is the difference between deductible and co-payment?",
    "Which medical treatments are excluded?",
    "What is the process for cashless hospitalisation?",
    "How can I submit a reimbursement claim?",
    "Are daycare procedures covered?",
    "What is the maximum ambulance reimbursement limit?",
]

for question in test_questions:

    print("\n" + "=" * 70)
    print("QUESTION:", question)
    print("=" * 70)

    results = pipeline.search(question)

    if not results:
        print("No relevant results found.")
        continue

    for index, result in enumerate(results, start=1):

        document = result["document"]

        print(f"\nResult {index}")
        print("Score:", result["rerank_score"])
        print("Text:", document.page_content[:600])
        print("Section:", document.metadata.get("section"))
