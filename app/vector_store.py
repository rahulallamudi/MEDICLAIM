from pathlib import Path
import chromadb
from app.embeddings import create_embeddings

# Create persistent ChromaDB database anchored to the medirecover-ai directory
CHROMA_DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
client = chromadb.PersistentClient(
    path=str(CHROMA_DB_DIR)
)

# Create or connect to policy collection
collection = client.get_or_create_collection(
    name="insurance_policies"
)


def store_policy(chunks, policy_id, patient_id):
    """Generate embeddings and store insurance policy chunks."""

    if not chunks:
        raise ValueError("No policy text chunks found.")

    # Check whether this policy is already indexed
    existing = collection.get(
        where={"policy_id": policy_id}
    )

    if existing["ids"]:
        return {
            "status": "already_indexed",
            "chunks_stored": len(existing["ids"]),
            "message": f"Policy {policy_id} is already stored."
        }

    print(f"Generating embeddings for {len(chunks)} chunks...")

    embeddings = create_embeddings(chunks)

    ids = [
        f"{policy_id}_{i}"
        for i in range(len(chunks))
    ]

    metadata = [
        {
            "policy_id": policy_id,
            "patient_id": patient_id,
            "document_type": "policy"
        }
        for _ in chunks
    ]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadata
    )

    return {
        "status": "success",
        "chunks_stored": len(chunks),
        "policy_id": policy_id
    }