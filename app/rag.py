from app.vector_store import collection
from app.embeddings import create_embeddings


def retrieve_policy(query, policy_id):

    query_embedding = create_embeddings(
        [query],
        task_type="RETRIEVAL_QUERY"
    )[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        where={
            "policy_id": policy_id
        }
    )

    if not results["documents"]:
        return []

    return results["documents"][0]