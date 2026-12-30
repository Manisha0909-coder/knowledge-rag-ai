from app.embeddings.embedding_model import generate_embeddings


def retrieve_relevant_chunks(
    query: str,
    collection,
    model,
    top_k: int = 4,
    where: dict | None = None,
) -> list[dict]:
    """
    Retrieve relevant document chunks using ChromaDB,
    with optional metadata filtering.
    """

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    total_documents = collection.count()

    if total_documents == 0:
        return []

    query_embedding = generate_embeddings(
        [query],
        model,
    )[0]

    query_arguments = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, total_documents),
        "include": ["documents", "metadatas", "distances"],
    }

    if where is not None:
        query_arguments["where"] = where

    results = collection.query(**query_arguments)

    retrieved_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved_chunks.append({
            "chunk": document,
            "metadata": metadata,
            "similarity": 1 - distance,
        })

    return retrieved_chunks