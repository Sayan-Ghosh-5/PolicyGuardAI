
from qdrant_client import QdrantClient

COLLECTION_NAME = "insurance_policies"
QDRANT_PATH = "./data/qdrant"


def reset_collection():
    client = QdrantClient(path=QDRANT_PATH)

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted old collection: {COLLECTION_NAME}")
    else:
        print("No existing collection found.")

    client.close()

    print("Qdrant reset completed.")


if __name__ == "__main__":
    reset_collection()
